"""Rebind Decode widths from calibrated local kernels and live ISL slots.

Accept single-token MLA with validated mathematical FP8 experts and
dense Decode within the first KV tile. A sample holds no route, allocated
rate or arrival time. Width changes need a new live program identity.
"""
from collections import OrderedDict
from dataclasses import dataclass, replace
from hashlib import blake2b

from src.kernel.kernel_spec import KernelKind
from astermind.engine.clock import ticks
from .geometry import _response
from .native import pack


def dense_key(key):
    pool, rows, routing, ids = key
    if routing or ids is not None or len(rows) < 2:
        return None
    tile = rows[0][3]
    # Past the first Fast KV tile a width change can select a different
    # split-KV launch. Never extrapolate that attention program by rows.
    if tile > 128:
        return None
    if any(phase != "decode" or q != 1 or current != tile
           for phase, _, q, current in rows):
        return None
    return pool, tuple(row[1] for row in rows), None, tile


def _per_row(op, width):
    if (op.operation not in ("all_reduce", "all_gather", "send_recv")
            or op.partition_bytes or op.traffic_matrix_bytes or op.bytes <= 0
            or op.bytes % width):
        return None
    return replace(op, bytes=op.bytes // width)


def _wire_per_row(graph, width):
    result = []
    for *fields, op in graph.wire:
        unit = _per_row(op, width)
        if unit is None:
            return None
        result.append((*fields, unit))
    return tuple(result)


def _local_price(execution, device, unit, width, remote):
    """Analytical NVLink byte counts from CommunicationPredictor.

    Match the native ns conversion and custom kernel selection. Admission
    below checks the actual calibrated value of every local occurrence.
    """
    payload = unit.bytes * width
    ranks = len(unit.participants)
    try:
        hardware = execution.hardware_by_id[device]
        sync = None
        if unit.operation == "all_reduce" and ranks > 1:
            volume = 2.0 * (ranks - 1) / ranks * payload
            sync = hardware.custom_all_reduce_service_ns(ranks, payload)
        elif unit.operation == "all_gather" and ranks > 1:
            volume = (ranks - 1) * payload
        elif unit.operation == "send_recv":
            volume = payload
        else:
            return None
        data_ns = volume / hardware.analytical_link_bandwidth_bytes_s(unit.link) * 1e9
        value = float(max(sync, data_ns) if sync is not None else data_ns) / 1e9
    except (KeyError, ValueError, NotImplementedError):
        return None
    return ticks(value) if remote else value


def _row_service(a, b, lo, hi, width):
    # Fixed launch/weights plus row-dependent activations. Stay within
    # the envelope of pure proportional cost and pure fixed cost when a
    # tile transition would otherwise project negative or growing work.
    if a is None:
        return None
    estimate = a + (b-a) * (width-lo) / (hi-lo)
    proportional = a * width / lo
    low, high = sorted((a, proportional))
    value = max(low, min(high, estimate))
    return round(value) if isinstance(a, int) else value


def _local_terms(calls, prices, predictions, width, hardware):
    """Group identical calibrated services; no dependency edge is removed."""
    groups = {}
    for i, call in enumerate(calls):
        spec = call.kernel_spec
        if spec.kind in (KernelKind.COMMUNICATION, KernelKind.FUSED_MOE):
            continue  # priced separately with the new payload and routed rows
        if spec.kind is KernelKind.GEMM:
            if spec.shape.get("m") != width:
                return None
            response = _response(spec, hardware[spec.hardware_id], width)
            if response is None:
                # A batched projection reads a separate weight matrix per
                # head. Its batch multiplier cancels from the byte ratio.
                k, n = spec.shape.get("k"), spec.shape.get("n")
                if not k or not n or spec.variant not in ("gemm", "batched_gemm"):
                    return None
                response = (0, k*n, k+n)
        elif spec.kind in (KernelKind.FLASH_ATTN, KernelKind.KV_CACHE, KernelKind.VECTOR):
            # Bound GPU launches keep their tile cost for nearby widths.
            # Unbound vector work scales with the active rows. MLA services
            # are overwritten from the actual context lengths on every bind.
            response = (0, 1, 0) if spec.launch is not None else (0, 0, 1)
        else:
            return None
        launch = min(prices[i], predictions[call.call_id].t_launch_s)
        groups.setdefault((response, launch, prices[i]-launch), []).append(i)
    return tuple(groups.items())


def _local_values(sample, width):
    values = list(sample.program[0][1])
    for ((compute, weights, activation), launch, service), indices in sample.terms:
        old = max(compute * sample.width, weights + activation * sample.width)
        new = max(compute * width, weights + activation * width)
        value = launch + service * new / old
        for i in indices:
            values[i] = value
    return values


def _resize(formula, width, count):
    # Activation/quantization/weighted-sum and non-weight matrix payloads
    # count routed rows. Expert weights are charged once per active expert.
    ratio = width / count
    return replace(formula, rows=formula.rows * width // count,
                   quant=formula.quant * ratio, activation=formula.activation * ratio,
                   reduction=formula.reduction * ratio,
                   matrices=tuple((compute * ratio, fixed * ratio, weight)
                                  for compute, fixed, weight in formula.matrices))


@dataclass(slots=True)
class Sample:
    width: int
    program: tuple
    signature: tuple
    wire: tuple
    local: tuple
    tile: int | None
    terms: tuple | None


class DecodeWidths:
    """Bounded, private to one Cell. Projections never become training samples."""
    def __init__(self, execution):
        self.execution = execution
        self.samples = OrderedDict()
        self.projected = OrderedDict()

    def observe(self, key, calls, step, program, predictions, decode_ids=None):
        pool, ranks, ids = key[:3]
        tile = key[3] if len(key) == 4 else None
        width = len(ranks)
        (graph, base, attention), experts = program
        if ids is not None or width < 2 or len(set(ranks)) != 1:
            return
        if tile is None and (not attention or not experts or any(g.formula is None for g in attention)
                or any(f is None or f.rows % width for _, _, _, f in experts)):
            return
        wire = _wire_per_row(graph, width)
        if wire is None or bool(wire) != bool(graph.remote):
            return
        local = {}
        has_attention = False
        # Validate ordered source identities, variants, placement and
        # launch families without keeping a second copy of all call IDs.
        signature = blake2b(digest_size=24)
        for i, call in enumerate(calls):
            spec = call.kernel_spec
            if tile is not None:
                if spec.kind is KernelKind.FLASH_ATTN:
                    if spec.variant not in ("decode", "combine", "split_combine"):
                        return
                    has_attention |= spec.variant == "decode"
                elif spec.kind not in (KernelKind.VECTOR, KernelKind.GEMM, KernelKind.KV_CACHE,
                                        KernelKind.COMMUNICATION):
                    return
            if spec.kind is KernelKind.COMMUNICATION and i not in graph.remote:
                op = spec.transfer
                unit = _per_row(op, width)
                if (unit is None or op.backend != "analytical_roofline_v1" or op.link != "nvlink"
                        or op.implementation is not None or spec.launch is not None
                        or op.destination_hardware_id is not None or op.participant_nic_ids):
                    return
                local.setdefault((spec.hardware_id, unit), []).append(i)
            # A representative call retains its own memory binding. Compare
            # the original full graph slot when calibrating across widths.
            suffix = call.call_id[len(step):] if decode_ids is None else decode_ids[i]
            identity = (suffix, call.rank, spec.hardware_id,
                        spec.kind.value, spec.variant, spec.dtype,
                        getattr(spec.launch, "algorithm", None))
            signature.update(repr(identity).encode())
        if tile is not None and not has_attention:
            return
        local = tuple((device, unit, tuple(indices)) for (device, unit), indices in local.items())
        for device, unit, indices in local:
            check = _local_price(self.execution, device, unit, width, graph.remote)
            if check is None or any(base[i] != check for i in indices):
                return
        shape = (signature.digest(), tuple(tuple(g.positions) for g in attention),
                 tuple((stage, positions) for stage, _, positions, _ in experts))
        terms = None if wire else _local_terms(calls, base, predictions, width, self.execution.hardware_by_id)
        self.samples[pool, ranks[0], width] = Sample(width, program, shape, wire, local, tile, terms)
        if len(self.samples) > 4:
            self.samples.popitem(last=False)
        self.projected.clear()

    def lookup(self, key):
        if key is None or key[2] is not None or not key[1]:
            return None
        pool, ranks, _ = key[:3]
        tile = key[3] if len(key) == 4 else None
        width = len(ranks)
        if width < 2 or len(set(ranks)) != 1:
            return None
        if key in self.projected:
            self.projected.move_to_end(key)
            return self.projected[key]
        # Only native observations are anchors. For a remote program use
        # the nearest one for the service bounds and a second one for its
        # slope and wire contract. They may bracket the requested width.
        candidates = [s for (p, rank, n), s in self.samples.items()
                      if p == pool and rank == ranks[0] and s.tile == tile and n != width]
        eligible = sorted((s for s in candidates if width <= 2*s.width and s.width <= 2*width
                           and (s.wire or s.width > width or s.terms is not None)),
                          key=lambda s: abs(s.width-width))
        if not eligible:
            return None
        a = eligible[0]
        (graph, left, attention), experts = a.program
        if a.terms is not None:
            updated = graph
            values = _local_values(a, width)
        else:
            # The slope reference must be close to the anchor too. Do not
            # skip an incompatible nearest neighbor to force a match.
            references = candidates if a.wire else eligible
            b = min((s for s in references if s is not a),
                    key=lambda s: abs(s.width-width), default=None)
            if b is None or a.width > 2*b.width or b.width > 2*a.width:
                return None
            (other, right, _), _ = b.program
            if (a.wire != b.wire or a.local != b.local or a.signature != b.signature or graph.edges != other.edges
                    or graph.remote != other.remote or len(left) != len(right)):
                return None
            # The relay identifies descriptors by LiveGraph identity.
            wire = tuple((*fields, replace(op, bytes=op.bytes * width)) for *fields, op in a.wire)
            updated = replace(graph, wire=wire, wire_template=graph) if wire else graph
            prices = {pair: _row_service(*pair, a.width, b.width, width) for pair in set(zip(left, right))}
            values = list(map(prices.__getitem__, zip(left, right)))
        for device, unit, indices in a.local:
            service = _local_price(self.execution, device, unit, width, graph.remote)
            if service is None:
                return None
            for i in indices:
                values[i] = service
            self.execution.fast_plans.stats["local_collective_reprices"] += 1
        groups = tuple(replace(g, formula=replace(g.formula, queries=width)) for g in attention)
        routed = tuple((stage, None, positions, _resize(f, width, a.width))
                       for stage, _, positions, f in experts)
        if a.terms is not None:
            self.execution.fast_plans.stats["local_width_builds"] += 1
        elif a.wire and width > min(a.width, b.width):
            self.execution.fast_plans.stats["isl_width_growth_builds"] += 1
        vector = pack(values) if tile is not None and graph.native is not None else tuple(values)
        result = (updated, vector, groups), routed
        self.projected[key] = result
        if len(self.projected) > 8:
            self.projected.popitem(last=False)
        return result
