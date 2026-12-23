"""Factor the unbound analytical operators in the native Fast decode path.

These are the mathematical programs declared by the source kernels. They
have no physical launch. Neither physical operators nor links use this path.
"""
from dataclasses import dataclass

from src.kernel.kernel_spec import KernelKind, KernelSpec
from src.kernel.predictors.common import roofline_ns


@dataclass(slots=True)
class DecodeGQA:
    """Native, unbound GQA service with one real Decode token per row."""
    hardware: object
    heads: int
    kv_heads: int
    width: int
    dtype_bytes: int
    queries: int

    def seconds(self, lengths):
        # gqa_mathematical_work reads the shared K and V cache once. For
        # q_i=1 the causal triangle term vanishes for every nonempty row.
        keys = sum(lengths)
        pairs = self.heads * keys
        rows = self.heads * self.queries
        payload = 2 * (rows + keys * self.kv_heads) * self.width * self.dtype_bytes
        demand = dict(compute_tensor=4 * self.width * pairs,
                      compute_fma=4 * pairs - rows, compute_sfu=pairs + rows,
                      compute_vector=0, compute_reduction=0, compute_alu=0,
                      l2_cache=payload, dram=payload)
        return float(roofline_ns(demand, self.hardware, payload)) / 1e9

    @classmethod
    def build(cls, spec, hardware, lengths, reference):
        if (spec.kind is not KernelKind.FLASH_ATTN or spec.variant != "decode"
                or spec.execution_support != "unsupported" or spec.launch is not None
                or spec.attributes.get("mathematical_program") != "gqa_softmax_v1"
                or tuple(spec.attributes["q_lens"]) != (1,) * len(lengths)
                or tuple(spec.attributes["kv_lens"]) != lengths or not lengths or min(lengths) < 1):
            return None
        shape = spec.shape
        formula = cls(hardware, shape["num_query_heads"], shape["num_kv_heads"],
                      shape["head_dim"], shape["dtype_bytes"], len(lengths))
        return formula if formula.seconds(lengths) == reference else None


@dataclass(slots=True)
class DecodeMLA:
    hardware: object
    heads: int
    qk: int
    width: int
    queries: int

    def seconds(self, lengths):
        # In _absorbed_mla_mathematical_work each q_i = 1 and k_i >= 1.
        # V is inside the shared latent cache. O is BF16 and LSE is FP32.
        keys = sum(lengths)
        pairs = self.heads * keys
        rows = self.heads * self.queries
        payload = 2 * (rows * (self.qk + self.width) + keys * self.qk) + 4 * rows
        demand = dict(compute_tensor=2 * (self.qk + self.width) * pairs,
                      compute_fma=4 * pairs, compute_sfu=pairs + 2 * rows,
                      compute_vector=0, compute_reduction=0, compute_alu=0)
        return float(roofline_ns(demand, self.hardware, payload)) / 1e9

    @classmethod
    def build(cls, spec, hardware, lengths, reference):
        if (spec.execution_support != "unsupported" or spec.launch is not None
                or spec.variant != "mla_decode" or spec.dtype != "bf16"
                or spec.attributes.get("mathematical_program") != "bf16_mla_decode_softmax_v1"
                or tuple(spec.attributes["q_lens"]) != (1,) * len(lengths) or min(lengths) < 1):
            return None
        shape = spec.shape
        formula = cls(hardware, shape["num_query_heads"], shape["qk_head_dim"],
                      shape["v_head_dim"], len(lengths))
        return formula if formula.seconds(lengths) == reference else None


@dataclass(slots=True)
class ExpertFP8:
    rows: int
    quant: float
    bandwidth: float
    matrices: tuple
    activation: float
    reduction: float

    @classmethod
    def build(cls, spec, hardware, reference):
        if (spec.execution_support != "unsupported" or spec.launch is not None
                or spec.attributes.get("mathematical_program") != "block_fp8_swiglu_v1"
                or spec.attributes["expert_parallel_size"] != 1):
            return None
        from src.kernel.predictors.fused_moe import block_fp8_experts_logical_work, VectorPredictor

        work = block_fp8_experts_logical_work(spec)
        quant = 0.0
        vector = VectorPredictor()
        for rows, columns in work["quantization_inputs"]:
            kernel = KernelSpec(kind=KernelKind.VECTOR, hardware_id=hardware.hardware_id,
                shape=dict(element_count=rows * columns, rows=rows, columns=columns),
                dtype="bf16", variant="fp8_group_quant",
                attributes=dict(group_size=128, source_program="vllm_0_30_group_fp8_fp32_scales"),
                launch=None, execution_support="unsupported", unsupported_reason="launch_selector_unavailable")
            quant += vector.roofline_without_launch(kernel, hardware).t_total_s

        bandwidth = float(hardware.resource_by_role("dram").capacity)
        peak = float(hardware.resource_by_role("compute_tensor_fp8").capacity)
        matrices = []
        for stage in work["matrix_stages"]:
            # _block_fp8_matmul_payloads is linear in routed rows except
            # for the weight and weight-scale tensor of each active expert.
            payload = stage["payload_bytes"]
            weights = payload["weight_payload"] + payload["weight_scales"]
            size, remainder = divmod(weights, work["active_experts"])
            if remainder:
                return None
            matrices.append((stage["mathematical_fp8_flops"] / peak,
                             stage["logical_bytes"] - weights, size))
        act = work["activation"]
        demand = dict(compute_tensor=0, compute_vector=0, compute_reduction=0,
                      compute_fma=0, compute_sfu=0, compute_alu=0)
        demand.update(act["source_arithmetic"]["baseline_demand"])
        activation = roofline_ns(demand, hardware, act["logical_bytes"]) * 1e-9
        output = work["weighted_sum"]
        demand.update(compute_fma=output["multiply_flops"] + output["addition_flops"], compute_sfu=0)
        reduction = roofline_ns(demand, hardware,
                                output["logical_bytes"] + work["routing_id_payload_read_bytes"]) * 1e-9
        formula = cls(work["routed_rows"], quant, bandwidth, tuple(matrices), activation, reduction)
        return formula if formula.seconds(spec.attributes["tokens_per_expert"]) == reference else None

    def seconds(self, counts):
        if sum(counts) != self.rows:
            raise ValueError("routed token count changed")
        active = len(counts) - counts.count(0)
        return self.for_active(active)

    def for_active(self, active):
        value = self.quant
        for compute, fixed, weight in self.matrices:
            value += max(compute, (fixed + active * weight) / self.bandwidth)
        value += self.activation
        value += self.reduction
        return float(value * 1e9) / 1e9


def mean_active_experts(tokens, experts, k, owned=None, *, relative_limit=.04):
    """Occupancy under independent uniform top-k draws without replacement.

    p and both are the chances that one specified expert, or two specified
    experts, are never selected. Decline the approximation when the relative
    standard deviation exceeds 4%. This is a screening rule, not a bound on
    an individual draw or on an end-to-end latency.
    """
    count = experts if owned is None else owned
    if not 1 <= k <= experts or tokens < 1 or not 1 <= count <= experts:
        return None
    if k == experts:
        return float(count)
    if tokens == 1 and count == experts:
        return float(k)
    p = ((experts - k) / experts) ** tokens
    both = ((experts-k) * (experts-k-1) / (experts * (experts-1))) ** tokens
    mean = count * (1 - p)
    variance = count * (1-p) * p + count * (count-1) * (both - p*p)
    return mean if mean > 0 and variance <= (relative_limit * mean) ** 2 else None


def attention_budget(graph, values, attention):
    """Absolute per-attention tolerance in native units for a fixed Decode DAG.

    Ignore ISL and attention service to obtain a lower bound L on batch
    time. Independently count maximum attention depth D on *any* path,
    including noncritical ones. Holding each service within L/(100 D) changes
    any path length by at most L/100 for fixed communication services.
    This does not bound queueing or changes in live bandwidth allocation.
    """
    dynamic = {i for group in attention for i in group.positions}
    # Index -1 denotes the origin. Preallocate the sentinel after all slots.
    ends = [0] * (len(graph.edges) + 1)
    depths = [0] * len(ends)
    for i, (op, a, b, rest, _, _) in enumerate(graph.edges):
        start = max(ends[a], ends[b])
        depth = max(depths[a], depths[b])
        for parent in rest:
            start = max(start, ends[parent])
            depth = max(depth, depths[parent])
        is_mla = op in dynamic
        depths[i] = depth + is_mla
        ends[i] = start if is_mla or op in graph.remote else start + values[op]
    depth = max(depths)
    if not depth:
        return 0
    return max(ends) // (100 * depth) if graph.remote else max(ends) / (100 * depth)


def average_decode(program, model, schedule, previous, draw=None):
    """Rebind compute services only. No network arrival time is retained."""
    from astermind.engine.clock import ticks

    profile, experts = program
    graph, base, attention = profile
    tokens = schedule.token_count
    if (tokens <= 1 or any(g.formula is None for g in attention)
            or any(f is None or f.rows != tokens * model.num_experts_per_tok
                   for _, _, _, f in experts)):
        return None
    # Layers on the same stage share a routing draw. Only independent stages
    # reduce the variance, weighted by the number of affected occurrences.
    weights = {}
    for stage, _, positions, _ in experts:
        weights[stage] = weights.get(stage, 0) + len(positions)
    if not weights:
        return None
    effective = sum(weights.values())**2 / sum(w*w for w in weights.values())
    mean = mean_active_experts(tokens, model.num_experts, model.num_experts_per_tok,
                               relative_limit=min(.04, .016 * effective**.5))
    if mean is None:
        if draw is None:
            return None
        active = draw(schedule)
        previous = None
    lengths = tuple(r.computed_tokens + 1 for r in schedule.requests)
    if min(lengths) < 1:
        return None
    clock = ticks if graph.remote else float
    prices = tuple(clock(g.formula.seconds(lengths)) for g in attention)
    # Only the validated MLA terms change within this uniform decode shape.
    # Compare to the actual retained anchor, never to the preceding sample.
    same = previous is not None and previous[0] is program
    if same and all(abs(x-y) <= previous[3] for x, y in zip(previous[1], prices)):
        return previous
    updates = [(group.positions, value) for group, value in zip(attention, prices)]
    for stage, _, positions, formula in experts:
        seconds = formula.for_active(mean if mean is not None else active[stage])
        value = ticks(seconds) if graph.remote else seconds
        updates.append((positions, value))
    if graph.remote:
        from .native import TickServices
        values = TickServices(base, updates)
    else:
        values = list(base)
        for positions, value in updates:
            for i in positions:
                values[i] = value
    # A real draw belongs only to this step. A negative budget prevents a
    # later token from being folded into it or reusing its service vector.
    budget = -1 if mean is None else previous[3] if same else attention_budget(graph, values, attention)
    if graph.native is not None:
        from .native import pack
        return program, prices, (graph, pack(values)), budget
    return program, prices, (graph, values if graph.remote else tuple(values)), budget
