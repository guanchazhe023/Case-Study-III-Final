"""One bounded calibration policy per Cell, before model-specific lowering.

Only measurements of real scheduled work (including representative traces)
are anchors. A projection cannot train another projection. The stored values
are operator services, never end-to-end times or allocated network rates.
"""
from collections import OrderedDict
from dataclasses import dataclass, replace
from hashlib import blake2b

from src.kernel.kernel_spec import KernelKind
from .decode_costs import average_decode, mean_active_experts
from .geometry import row_region
from .phase_plans import _contract


def _geometry(step, programs):
    if getattr(step, "embedding_token_source", None) != "vllm_length_only_simulation":
        return None
    rows = step.schedule.requests
    emitted = getattr(step, "generated_tokens", None)
    queries, lengths, ranks = [], [], []
    for r in rows:
        ranks.append(r.data_parallel_rank)
        if r.phase == "decode" and r.scheduled_tokens == 1:
            lengths.append(r.computed_tokens + 1)
        elif (r.phase == "prefill" and not r.computed_tokens and r.scheduled_tokens > 1
              and r.scheduled_tokens == r.input_tokens and emitted and emitted.get(r.request_id) == 1):
            queries.append(r.scheduled_tokens)
        else:
            return None
    if queries:
        if not programs.approximate_prefill:
            return None
        phase = "mixed" if lengths else "prefill"
        layout = tuple((r.phase, r.data_parallel_rank) for r in rows)
    else:
        if not programs.approximate_decode or not lengths:
            return None
        phase = "decode"
        layout = tuple(ranks) if len(set(ranks)) > 1 else (ranks[0],)
    return (step.schedule.pool_name, phase, layout), tuple(queries), tuple(lengths)


def _stable_load(model, tokens, loads):
    """Screen *each shard*, including placement imbalance under uniform top-k.

    Assigned rows are hypergeometric per token; occupancy uses the two-expert
    covariance. A low global variance alone is insufficient for sharded work.
    """
    n, k = model.num_experts, model.num_experts_per_tok
    for stage in loads:
        for histogram in stage:
            count = len(histogram)
            if not count:
                return False
            mean = mean_active_experts(tokens, n, k, count)
            rows = tokens * k * count / n
            variance = rows * (1 - count / n) * (n-k) / max(1, n-1)
            if (mean is None or variance > (.04 * rows)**2
                    or abs(sum(histogram)-rows) > .04*rows
                    or abs(count-histogram.count(0)-mean) > .04*mean):
                return False
    return True


@dataclass(slots=True)
class Sample:
    queries: tuple
    lengths: tuple
    key: tuple
    graph: object
    prices: tuple
    signature: bytes
    balanced: bool

    @property
    def tokens(self):
        return sum(self.queries) + len(self.lengths)


def _wire(graph, other, left, right, target):
    """Infer constant vs per-token payloads from two independent transfers."""
    if not graph.remote:
        return graph
    wire = []
    for a, b in zip(graph.wire, other.wire, strict=True):
        op, end = a[-1], b[-1]
        if a[:-1] != b[:-1]:
            return None
        if op != end:
            if (op.bytes % left or end.bytes * left != op.bytes * right
                    or replace(op, bytes=end.bytes) != end):
                return None
            op = replace(op, bytes=op.bytes // left * target)
        wire.append((*a[:-1], op))
    return replace(graph, wire=tuple(wire), wire_template=graph)


def _interpolate(a, b, graph, ratio):
    values = []
    for x, y in zip(a.prices, b.prices, strict=True):
        if x == y:
            values.append(x)
        elif x is None or y is None:
            return None
        else:
            value = x + (y-x)*ratio
            values.append(round(value) if graph.remote else value)
    return graph, tuple(values)


def _compatible(a, b):
    return (a.signature == b.signature and a.graph.edges == b.graph.edges
            and a.graph.remote == b.graph.remote and len(a.prices) == len(b.prices))


def _between(a, b, queries, lengths):
    # Interpolate on one varying axis only. Every prompt row, the Decode
    # flank and the current rank layout must agree with the two witnesses.
    lo, hi = a.tokens, b.tokens
    t = sum(queries) + len(lengths)
    if not (lo < t < hi and hi <= lo * 1.5):
        return None
    if not _compatible(a, b):
        return None
    if queries:
        if not row_region(lo) == row_region(hi) == row_region(t):
            return None
        for x, y, z in zip(a.queries, b.queries, queries, strict=True):
            if ((z-x)*(hi-lo) != (y-x)*(t-lo) or (x % 16 == 0) != (z % 16 == 0)
                    or (y % 16 == 0) != (z % 16 == 0)):
                return None
        for x, y, z in zip(a.lengths, b.lengths, lengths, strict=True):
            if (z-x)*(hi-lo) != (y-x)*(t-lo):
                return None
    elif not (min(a.lengths) == max(a.lengths) == min(b.lengths) == max(b.lengths)
              == min(lengths) == max(lengths)):
        return None
    graph = _wire(a.graph, b.graph, lo, hi, t)
    if graph is None:
        return None
    return _interpolate(a, b, graph, (t-lo)/(hi-lo))


def _kv_between(records, lengths):
    """Same width, same per-row offsets, witnessed on both sides of the target."""
    shifts = {}
    for a in records:
        if not a.balanced or len(a.lengths) != len(lengths):
            continue
        delta = a.lengths[0] - lengths[0]
        if (delta and abs(delta) <= min(lengths)//8
                and all(x-y == delta for x, y in zip(a.lengths, lengths))):
            shifts.setdefault(delta, a)
    lo = max((n for n in shifts if n < 0), default=None)
    hi = min((n for n in shifts if n > 0), default=None)
    if lo is None or hi is None:
        return None
    a, b = shifts[lo], shifts[hi]
    if _compatible(a, b) and a.graph.wire == b.graph.wire:
        return _interpolate(a, b, a.graph, -lo/(hi-lo))
    return None


class ServiceReuse:
    def __init__(self):
        self.samples = OrderedDict()
        self.current = None
        self.span = None

    def begin(self, step, programs):
        self.current = _geometry(step, programs)
        self.span = None

    @staticmethod
    def formula(programs, schedule, rows, ids):
        """An optional validated kernel formula can avoid even drawing the load.

        Only accept formulas covering every routed row. Other kernels and
        partitioned weights use the same measured path after drawing loads.
        """
        if not programs.approximate_decode or not programs.experts.fp8_decode:
            return False
        execution = programs.execution
        if execution.runtime_inputs.expert_routing.distribution != "maximum_entropy_uniform_topk_v1":
            return False
        shape = programs.experts._decode_shape((schedule.pool_name, rows, ids))
        if shape is None:
            return False
        program = programs.experts.fp8_decode.get(shape)
        projected = program is None
        if projected:
            program = programs.widths.lookup(shape)
        if program is None:
            return False
        anchor = average_decode(program, execution.model, schedule, programs.mean_anchor,
                                programs.active_experts)
        if anchor is None:
            return False
        stats = programs.stats
        if projected:
            stats["decode_width_projections"] += 1
        if anchor is programs.mean_anchor:
            stats["approximate_vector_reuses"] += 1
        stats["approximate_decode_steps"] += 1
        stats["service_formula_hits"] += 1
        programs.mean_anchor_used = True
        programs.mean_anchor = anchor
        return True

    @staticmethod
    def _signature(calls, prefix, names, has_experts):
        signature = blake2b(digest_size=24)
        # Check the full graph's rank and operator identities even when a
        # representative supplies prices for multiple occurrences.
        routed = False
        for i, call in enumerate(calls):
            spec = call.kernel_spec
            op = spec.transfer
            if op is not None and (op.partition_bytes or op.traffic_matrix_bytes
                                   or op.operation not in ("send_recv", "all_gather", "all_reduce", "reduce_scatter")):
                return
            if spec.kind is KernelKind.FUSED_MOE:
                if not has_experts or "local_tokens_per_expert" not in spec.attributes:
                    return
                routed = True
            name = names[i] if names else call.call_id[prefix:]
            signature.update(repr((name, _contract(call))).encode())
        return signature.digest() if has_experts == routed else None

    def observe(self, programs, sample, calls, graph, prices, names=None):
        if self.current is None or len(prices) != len(calls):
            return
        family, queries, lengths = self.current
        schedule, key, _, _ = sample
        plans = programs.phase_plans
        kind = "single_decode" if family[1] == "decode" and len(lengths) == 1 else family[1]
        template = plans.plans.get(kind)
        if names is not None and (template is None or names is not template.call_ids):
            template = next((v for v in plans.context_variants.get(kind, ())
                             if names is v.call_ids), None)
        # PhasePlan.bind has already matched every representative's contract
        # and mapped it back to its original slot. Do not hash all layers again.
        validated = template is not None and names is template.call_ids
        signature = template.service_signature if validated else None
        if signature is None:
            signature = self._signature(calls, len(schedule.step_id), names, bool(key[2]))
            if template is not None and (validated or
                    (template.graph is graph and template.service_signature is None)):
                template.service_signature = signature
        if signature is None:
            return
        execution = programs.execution
        balanced = (not key[2] or
                    execution.runtime_inputs.expert_routing.distribution == "maximum_entropy_uniform_topk_v1"
                    and _stable_load(execution.model, schedule.token_count, key[2]))
        records = self.samples.setdefault(family, [])
        records.insert(0, Sample(queries, lengths, key, graph, prices, signature, balanced))
        del records[6:]
        self.samples.move_to_end(family)
        if len(self.samples) > 8:
            self.samples.popitem(last=False)
        programs.stats["service_samples"] += 1

    def lookup(self, programs, step, key):
        if self.current is None:
            return None
        family, queries, lengths = self.current
        records = self.samples.get(family)
        if not records:
            return None
        stats = programs.stats
        if not queries:
            for a in records:
                if len(lengths) != len(a.lengths):
                    continue
                # A bounded neighborhood of the original observation. Never
                # walk the window forward using the previous cache hit.
                limits = tuple(min(row[3], n + min(64, max(1, n//32)))
                               for row, n in zip(a.key[1], a.lengths))
                if (key[1] != a.key[1] or any(abs(x-y) > min(64, max(1, x//32))
                                              for x, y in zip(a.lengths, lengths))):
                    continue
                entry = a.graph, a.prices
                if a.key[2] != key[2]:
                    # Never trade a hot expert rank for an idle one. Rebind
                    # the current ordered draw if a mean is not justified.
                    if a.balanced and _stable_load(programs.execution.model, len(lengths), key[2]):
                        stats["service_mean_load_hits"] += 1
                    else:
                        entry = programs.experts.bind((key[0], a.key[1], key[3]), key[2],
                                                      programs.current_counts, programs.execution)
                        if entry is None or entry[0] is not a.graph:
                            continue
                        stats["service_shard_rebinds"] += 1
                self.span = (min(y-x for x, y in zip(lengths, limits))
                             if a.balanced and entry[1] is a.prices else 0)
                stats["service_decode_hits"] += 1
                stats["approximate_decode_steps"] += 1
                if entry[1] is a.prices:
                    stats["approximate_vector_reuses"] += 1
                return entry
        if len(records) < 2:
            return None
        t = step.schedule.token_count
        if key[2] and (programs.execution.runtime_inputs.expert_routing.distribution
                       != "maximum_entropy_uniform_topk_v1"
                       or not _stable_load(programs.execution.model, t, key[2])):
            return None
        if not queries:
            entry = _kv_between(records, lengths)
            if entry is not None:
                stats["service_kv_hits"] += 1
                stats["approximate_decode_steps"] += 1
                return entry
        lower = sorted((a for a in records if a.tokens < t and a.balanced), key=lambda a: -a.tokens)
        upper = sorted((a for a in records if a.tokens > t and a.balanced), key=lambda a: a.tokens)
        for a in lower:
            for b in upper:
                result = _between(a, b, queries, lengths)
                if result is not None:
                    stats["service_" + (family[1] if queries else "width") + "_hits"] += 1
                    stats["prefill_projections" if queries else "decode_width_projections"] += 1
                    if key[2]:
                        stats["service_mean_load_hits"] += 1
                    return result
        return None
