"""Local operator response to small changes in the number of input rows."""
from collections import OrderedDict, defaultdict
from dataclasses import dataclass

from src.kernel.kernel_spec import KernelKind

from .native import pack


def row_region(n):
    """Large kernels may change launch geometry at an aligned row boundary."""
    if n < 128:
        return None
    return (n - 1) // 128, min(128, n & -n) if n % 16 == 0 else 0


def decode_key(key):
    """Dense single-token rows. Keep short contexts and split boundaries distinct."""
    pool, rows, routing, ids = key
    if routing or not rows or ids is not None:
        return None
    tile = []
    for phase, rank, q, length in rows:
        if phase != "decode" or q != 1 or length <= 512:
            return None
        # Coarsen only the index of an existing context tile. The actual
        # services are continuously rebound from the current KV lengths.
        width = 1 << ((length - 1).bit_length() - 2)
        tile.append((rank, (length + width - 1) // width * width))
    return pool, tuple(tile)


@dataclass(slots=True)
class DecodeProfile:
    graph: object
    vector: object
    attention: tuple

    @classmethod
    def learn(cls, schedule, graph, calls, predictions, prices):
        if graph.remote:
            return None
        groups = defaultdict(list)
        pairs = attention_pairs(schedule)
        for index, call in enumerate(calls):
            spec = call.kernel_spec
            if spec.kind is KernelKind.FLASH_ATTN:
                if spec.variant in ("combine", "split_combine"):
                    continue
                if spec.variant != "decode":
                    return None
                launch = min(prices[index], predictions[call.call_id].t_launch_s)
                groups[launch, (prices[index] - launch) / pairs].append(index)
            elif spec.kind not in (KernelKind.VECTOR, KernelKind.GEMM, KernelKind.KV_CACHE,
                                   KernelKind.COMMUNICATION):
                return None
        if not groups:
            return None
        return cls(graph, pack(prices) if graph.native else list(prices), tuple(groups.items()))

    def bind(self, schedule):
        # This scratch vector belongs to a single synchronous local Cell.
        # No network callback or recorded plan can retain the mutable vector.
        pairs = attention_pairs(schedule)
        for (launch, per_pair), indices in self.attention:
            duration = launch + per_pair * pairs
            for i in indices:
                self.vector[i] = duration
        return self.graph, self.vector if self.graph.native else tuple(self.vector)


def _query_tile(q):
    # Intervals end at aligned boundaries. Keep small matrices discrete.
    width = 1 << max(0, (q - 1).bit_length() - 5)
    return (q + width - 1) // width * width


def projection_key(step):
    """A synthetic embedding stream may vary in length, never in explicit content."""
    if getattr(step, "embedding_token_source", None) != "vllm_length_only_simulation":
        return None
    rows = step.schedule.requests
    if not any(r.phase == "prefill" and r.scheduled_tokens > 32 for r in rows):
        return None
    # Aligned matrix rows may take an entirely different physical path.
    # Guard the *combined* M dimension too, including decode rows.
    def alignment(n):
        return n % 16 == 0, row_region(n)
    return step.schedule.pool_name, alignment(step.schedule.token_count), tuple(
        (r.phase, r.data_parallel_rank, _query_tile(r.scheduled_tokens),
         alignment(r.scheduled_tokens), r.computed_tokens)
        for r in rows)


def attention_pairs(schedule):
    # Sum causal query/key pairs over the current rows, including cached KV.
    return sum(r.scheduled_tokens * (2*r.computed_tokens + r.scheduled_tokens + 1) // 2
               for r in schedule.requests)


def _response(spec, hardware, rows):
    """Return per-row compute, fixed weight bytes, per-row bytes in seconds."""
    m = spec.shape.get("m")
    if spec.kind is not KernelKind.GEMM or m != rows or spec.variant != "gemm":
        return None
    k, n = spec.shape["k"], spec.shape["n"]
    width = spec.shape.get("dtype_bytes")
    if not width or spec.dtype not in ("bf16", "fp16"):
        return None
    try:
        flops = hardware.resource_by_role("compute_tensor").capacity
        bandwidth = hardware.resource_by_role("dram").capacity
    except (KeyError, AttributeError, ValueError):
        return None
    if flops <= 0 or bandwidth <= 0:
        return None
    return 2*k*n/flops, width*k*n/bandwidth, width*(k+n)/bandwidth


@dataclass(slots=True)
class RowProfile:
    graph: object
    rows: int
    pairs: int
    prices: tuple
    groups: tuple

    def bind(self, schedule):
        rows = schedule.token_count
        ratio = rows / self.rows
        attn = attention_pairs(schedule) / self.pairs
        out = list(self.prices)
        for (kind, roofline, launch, service), positions in self.groups:
            if roofline:
                compute, weights, activation = roofline
                # Rescale the calibrated service using the operator's own
                # compute and memory slopes, preserving measured launch cost.
                scale = (max(compute*rows, weights + activation*rows) /
                         max(compute*self.rows, weights + activation*self.rows))
            elif kind is KernelKind.FLASH_ATTN:
                scale = attn
            else:
                scale = ratio
            value = launch + service * scale
            for index in positions:
                out[index] = value
        return self.graph, tuple(out)


class RowProfiles:
    """Only intra-satellite dense programs may project token dimensions.

    Variable-size live network messages require the current native transfer.
    Dynamic sparse/expert plans use the separate exact geometry path.
    """
    def __init__(self, capacity=192):
        self.capacity = capacity
        self.profiles = OrderedDict()

    def lookup(self, key, schedule):
        sample = self.profiles.get(key)
        if sample is None:
            return None
        self.profiles.move_to_end(key)
        return sample.bind(schedule)

    def learn(self, key, schedule, graph, calls, predictions, prices, hardware):
        if key is None or graph.remote:
            return
        groups = defaultdict(list)
        rows = schedule.token_count
        for i, c in enumerate(calls):
            spec = c.kernel_spec
            kind = spec.kind
            if kind not in (KernelKind.VECTOR, KernelKind.GEMM, KernelKind.KV_CACHE,
                            KernelKind.COMMUNICATION, KernelKind.FLASH_ATTN):
                return
            if kind is KernelKind.GEMM and spec.shape.get("m") != rows:
                continue  # e.g. selecting a single logit row per sequence
            if kind is KernelKind.VECTOR and (spec.shape.get("batch") == len(schedule.requests)
                                              or (spec.variant or "").startswith("vllm_")):
                continue
            if kind is KernelKind.FLASH_ATTN and spec.variant == "combine":
                continue
            ramp = _response(spec, hardware[spec.hardware_id], rows)
            launch = min(prices[i], predictions[c.call_id].t_launch_s)
            groups[kind, ramp, launch, prices[i]-launch].append(i)
        self.profiles[key] = RowProfile(graph, rows, attention_pairs(schedule), prices, tuple(groups.items()))
        if len(self.profiles) > self.capacity:
            self.profiles.popitem(last=False)
