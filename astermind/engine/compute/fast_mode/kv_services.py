"""Reprice the KV-dependent part of a fixed-query Cell program.

Only scalar service vectors are projected. Every live transfer still belongs
to the original execution graph. Never use a projected vector as a witness.
"""
from dataclasses import dataclass, replace
from hashlib import blake2b
from math import isclose

from src.kernel.kernel_spec import KernelKind
from src.kernel.launch_config.select_launch_config import select_dsv4_decode_split_counts, select_launch_config
from src.serving.kernel_lowering.kernel_predict import _predict_with_memory
from src.serving.workload.runtime_inputs import dsv4_c128_metadata_width


def selection_limit(model):
    # The scored selection graph first appears at floor(kv/4) > topk.
    if model.window_size and model.index_topk and 4 in model.compress_ratios:
        return 4 * (model.index_topk + 1) - 1
    return None


def selection_region(model, inputs):
    """The scored indexer adds real nodes after the short top-k region."""
    limit = selection_limit(model)
    if inputs and limit is not None:
        return max(q+k for q, k, _ in inputs) > limit
    return None


@dataclass(slots=True)
class SplitDecode:
    """Recompute the logical split-KV traffic for one query per row.

    Compile only after comparing the full resource input to the native
    memory-access program. The native launch selector, split planner,
    index accounting and performance formula still run on the current KV.
    """
    device: object
    method: str
    launch: object
    formula: object

    def resource_input(self, spec):
        from src.kernel.predictors.common import build_aggregate_gpu_input, build_forward_demand
        from src.kernel.predictors.sparse_attn import (
            dsv4_attention_mathematical_work, dsv4_decode_index_materialization_work,
        )
        # The logical payload already includes the query, sink, packed
        # records, active index reads and any index-materialization writes.
        work = dsv4_attention_mathematical_work(spec)
        payload = work["payload_bytes"]
        shape = spec.shape
        heads, width = shape["num_query_heads"], shape["v_head_dim"]
        splits = sum(spec.attributes["split_counts"])
        # Two FP32 interfaces, partial output and LSE, are charged on
        # both the producer and the combine side by the native source.
        partial = 2 * splits * heads * (width + 1) * 4
        total = float(work["logical_bytes"] + 2 * partial)
        writes = payload["output"] + partial
        if shape["compress_ratio"] == 4:
            writes += dsv4_decode_index_materialization_work(spec)["source_write_role_bytes"]
        score = float(work["score_pairs"])
        demand = build_forward_demand(total, total, True, {
            "compute_tensor": 2 * score * (shape["qk_head_dim"] + width),
            "compute_fma": 3 * score, "compute_sfu": score,
            "compute_reduction": score, "compute_alu": score,
        })
        inp = build_aggregate_gpu_input(
            spec, self.device, demand, write_l2_bytes=float(writes),
            write_dram_bytes=float(writes), limitations=("logical_split_decode_traffic",))
        return inp, total, work

    def price(self, spec):
        inp, total, work = self.resource_input(spec)
        if self.method == "midlayer":
            return self.formula.predict_kernel(inp).t_total_s
        from src.kernel.predictors.common import prediction_from_ns, roofline_ns
        return prediction_from_ns(roofline_ns(work["demand"], self.device, total), "roofline").t_total_s

    @classmethod
    def build(cls, spec, device, method, reference):
        attrs = spec.attributes
        if (spec.kind is not KernelKind.SPARSE_ATTN or spec.launch is None
                or method not in ("midlayer", "roofline") or spec.execution_support != "supported"
                or "split_counts" not in attrs or "swa_kv_lens" not in attrs
                or "compressed_selection" not in attrs or "mathematical_program" in attrs
                or spec.anonymous_l2_dirty_bytes or spec.l2_execution_context.same_program_operand_replays
                or any(q != 1 for q in attrs["q_lens"])):
            return None
        from src.kernel.formula import PerformanceFormula
        from src.kernel.predictors.sparse_attn import SparseAttentionPredictor
        try:
            estimator = cls(device, method, spec.launch, PerformanceFormula(device))
            source, nbytes = SparseAttentionPredictor().resource_input(spec, device)
            current, total, _ = estimator.resource_input(spec)
            if (total == nbytes and replace(current, limitations=source.limitations) == source
                    and estimator.price(spec) == reference):
                return estimator
        except (NotImplementedError, ValueError):
            pass
        return None


@dataclass(slots=True)
class SparseSlot:
    spec: object
    rows: tuple
    indices: list
    last: tuple = ()
    seconds: float | None = None
    split: SplitDecode | None = None
    checked: bool = False

    def price(self, execution, inputs, *, refresh=False):
        spec = self.spec
        device = execution.hardware_by_id[spec.hardware_id]
        lengths = tuple(inputs[i][0]+inputs[i][1] for i in self.rows)
        # Within a Decode tile the compressed and top-k cardinalities must
        # remain in the same panel. Never reuse a previous projection.
        if not refresh and self.last and all(0 <= n-v <= min(16, v//64) and (n-1)//64 == (v-1)//64
                             for n,v in zip(lengths,self.last,strict=True)):
            return self.seconds
        queries = tuple(inputs[i][0] for i in self.rows)
        attrs = dict(spec.attributes, q_lens=queries, kv_lens=lengths)
        if attrs.get("source_prefill_chunks"):
            if attrs.get("source_chunk_policy") != "one_request_per_chunk_analytical":
                return None
            cursor = sum(inputs[i][0] for i in self.rows if not inputs[i][2])
            prompts = ((inputs[i][0], n) for n, i in zip(lengths, self.rows) if inputs[i][2])
            chunks = []
            for chunk, (q, n) in zip(attrs["source_prefill_chunks"], prompts, strict=True):
                chunks.append(dict(chunk, token_start=cursor, token_end=cursor+q, kv_rows=n))
                cursor += q
            attrs["source_prefill_chunks"] = tuple(chunks)
        shape = dict(spec.shape, q_len=max(queries), kv_len=max(lengths))
        ratio = shape.get("compress_ratio")
        if ratio == 128:
            attrs["topk_capacity"] = dsv4_c128_metadata_width(
                max(q+k for q, k, _ in inputs), execution.runtime_inputs.v4_source_max_model_len)
        cap = attrs["topk_capacity"]
        selected = tuple(min(cap, n//(ratio or 1)) if ratio != 1 else 0 for n in lengths)
        shape["topk"] = max(selected)
        if spec.kind is KernelKind.SPARSE_ATTN:
            attrs["selected_kv_lens"] = selected
            if "swa_kv_lens" in attrs:
                attrs["swa_kv_lens"] = tuple(min(shape["window_size"], n) for n in lengths)
            if "split_counts" in attrs:
                del attrs["split_counts"]
                attrs["split_counts"] = select_dsv4_decode_split_counts(
                    spec.hardware_id, shape, None, spec.variant, attrs, device)
        launch = spec.launch
        if launch is not None:
            launch = select_launch_config(spec.hardware_id, spec.kind, shape, spec.dtype,
                                          spec.variant, attrs, hardware=device)
            if launch.algorithm != spec.launch.algorithm:
                return None
        current = replace(spec, shape=shape, attributes=attrs, launch=launch)
        decode = not any(prompt for _, _, prompt in inputs)
        method = execution.prediction_method
        if (decode and self.split is not None and launch == self.split.launch
                and device is self.split.device and method == self.split.method
                and all(q == 1 for q in queries)):
            duration = self.split.price(current)
            execution.fast_plans.stats["split_traffic_hits"] += 1
        else:
            duration = _predict_with_memory(current, device, method, None).t_total_s
            if decode and not self.checked:
                self.checked = True
                self.split = SplitDecode.build(current, device, method, duration)
                if self.split is not None:
                    execution.fast_plans.stats["split_traffic_plans"] += 1
        if decode:
            self.last, self.seconds = lengths, duration
        return duration


def sparse_slots(execution, inputs, calls, predictions, *, separate_dense=False):
    """Certify that unbound repricing reproduces each native slot at the seed."""
    groups = {}
    for i, call in enumerate(calls):
        spec = call.kernel_spec
        if spec.kind not in (KernelKind.SPARSE_ATTN, KernelKind.SPARSE_ATTN_INDEXER):
            if spec.kind is KernelKind.EAGER_ATTN or (
                    not separate_dense and spec.kind is KernelKind.FLASH_ATTN):
                return ()
            continue
        attrs = spec.attributes
        if ("topk_capacity" not in attrs or "reused_selection_kv_lens" in attrs
                or attrs.get("context_parallel_size", 1) != 1 or attrs.get("num_speculative_tokens")
                or attrs.get("source_cost_model") not in (None, "vllm_0_30_bounded_stage_roofline_v1")
                or "q_lens" not in attrs or "kv_lens" not in attrs):
            return ()
        key = (spec.hardware_id, execution.fast_plans.calibration.contract_key(spec))
        if key not in groups:
            phase = (spec.variant or "").rsplit("_", 1)[-1]
            phases = attrs.get("request_phases")
            if phases and len(phases) == len(inputs):
                rows = tuple(range(len(inputs)))
            else:
                # A split indexer may carry the phase list for just its
                # launch. Preserve the source order within that partition.
                rows = tuple(j for j, (_, _, prompt) in enumerate(inputs)
                             if phase == "mixed" or phase == ("prefill" if prompt else "decode"))
            if phases and tuple(phases) != tuple("prefill" if inputs[j][2] else "decode" for j in rows):
                return ()
            if (not rows or tuple(inputs[j][0] for j in rows) != tuple(attrs["q_lens"]) or
                    tuple(inputs[j][0]+inputs[j][1] for j in rows) != tuple(attrs["kv_lens"])):
                return ()
            slot = SparseSlot(spec, rows, [])
            try:
                value = slot.price(execution, inputs)
            except (ValueError, NotImplementedError):
                return ()
            if value is None:
                return ()
            groups[key] = slot, value
        slot, value = groups[key]
        if not isclose(value, predictions[call.call_id].t_total_s, rel_tol=1e-9, abs_tol=1e-12):
            return ()
        slot.indices.append(i)
    return tuple(s for s, _ in groups.values())


def same_queries(left, right):
    return all(q == u and p == r for (q, _, p), (u, _, r) in zip(left, right, strict=True))


def context_contracts(calls, step_id):
    """Keep the ordered kernel roles; never infer a new layer or wire."""
    identities, axes = blake2b(digest_size=24), []
    for c in calls:
        spec = c.kernel_spec
        role = (c.call_id[len(step_id):], c.rank, spec.hardware_id, spec.kind, spec.variant,
                spec.dtype, getattr(spec.launch, "algorithm", None), type(c.memory_bindings))
        identities.update(repr(role).encode())
        if spec.kind is KernelKind.FUSED_MOE:
            axes.append("expert")
        elif spec.kind is KernelKind.FLASH_ATTN:
            if spec.variant == "mla_decode":
                axes.append(max(spec.attributes.get("q_lens", (1,))) > 1)
            elif spec.variant == "mla_prefill":
                axes.append(True)
            else:
                axes.append("pairs")
        elif spec.kind in (KernelKind.VECTOR, KernelKind.GEMM, KernelKind.KV_CACHE):
            axes.append(True)
        else:
            axes.append(None)
    return identities.digest(), tuple(axes)


def fit_context(anchor, other, inputs):
    """Fit per-slot response to prefix reads and decode work independently.

    Require identical query rows, device dependencies and transfer payloads.
    Exclude expert slots, whose prices follow the current routing draw.
    """
    if (not same_queries(anchor.inputs, other.inputs) or anchor.graph.edges != other.graph.edges
            or anchor.graph.wire != other.graph.wire or anchor.graph.remote != other.graph.remote
            or len(anchor.vector) != len(other.vector) or anchor.axes != other.axes
            or anchor.contracts != other.contracts):
        return None
    factors = {}
    for prompt in (True, False):
        rows = [(a, b, k) for (_, a, p), (_, b, _), (_, k, _) in
                zip(anchor.inputs, other.inputs, inputs, strict=True) if p == prompt]
        if not rows:
            continue
        a, b, k = map(sum, zip(*rows))
        if a == b:
            if any(x != z for x, _, z in rows):
                return None
            factors[prompt] = 0.
            continue
        if abs(a-b)*4 < min(a,b) or k > 6*max(a,b) or k*4 < min(a,b):
            return None
        factor = (k-a)/(b-a)
        if any(abs(x + factor*(y-x) - z) > max(1, z/32) for x,y,z in rows):
            return None
        factors[prompt] = factor
    values = list(anchor.vector)
    for i, (a, b, axis) in enumerate(zip(anchor.vector, other.vector, anchor.axes, strict=True)):
        if a == b or axis == "expert":
            continue
        if a is None or b is None or axis is None:
            return None
        if axis == "pairs":
            pairs = sum(q*k+q*(q+1)//2 for q,k,_ in inputs)
            x, y = anchor.work["pairs"], other.work["pairs"]
            if x == y:
                return None
            factor = (pairs-x)/(y-x)
        else:
            factor = factors.get(axis)
            if factor is None:
                return None
        v = a + factor*(b-a)
        if v < 0 or v > 7*max(a,b):
            return None
        values[i] = round(v) if anchor.graph.remote else v
    return values
