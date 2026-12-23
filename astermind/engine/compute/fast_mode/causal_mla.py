"""Analytical causal split-KV prefill for the Fast MLA execution graph.

The pinned model tracer exposes the Q/K/V, cumulative lengths and O/LSE
ports of a causal prefill, but cannot trace its split workspace. Preserve
that external interface as a two-node graph (prepare, attention). Inside
the attention node price the dependent main and combine launches separately.
The scratch traffic is analytical, not an allocation-level memory trace.
"""
from dataclasses import replace

from src.kernel.hardware_spec import HWSpec
from src.kernel.kernel_spec import KernelKind, KernelSpec
from src.kernel.launch_config.nvidia_h200 import flash_attn_launch as launch


def causal_splits(shape, dtype, variant, attributes, hardware):
    if (variant != "mla_prefill" or dtype != "bf16" or hardware.hardware_id != "nvidia_h200"
            or attributes.get("causal") is not True or attributes.get("kv_layout") != "mla"
            or "attention_backend" in attributes
            or (shape.get("qk_head_dim"), shape.get("v_head_dim"), shape.get("kv_lora_rank"))
            != (192, 128, 512)):
        return 1
    q, kv = launch._request_lengths(shape, attributes)
    if q != kv:  # Context chunks and their merge belong to the model wrapper.
        return 1
    heads = shape["num_query_heads"]
    return launch._varlen_num_splits(
        batch=len(q), max_seqlen_q=max(q), max_seqlen_k=max(kv),
        num_heads=heads, num_heads_k=heads, head_dim=192, head_dim_v=128,
        block_m=128, block_n=128, causal=True, num_sms=int(hardware.num_compute_units))


class FastMLAHardware(HWSpec):
    """Only extend the missing eager causal split selection in Fast workers."""

    def fa3_gqa_observed_source_splits(self, kernel, *, block_m, block_n):
        if (kernel.launch.algorithm != launch.FA3_PREFILL_COMBINE_ALGORITHM
                or not kernel.attributes["causal"]):
            return super().fa3_gqa_observed_source_splits(kernel, block_m=block_m, block_n=block_n)
        # The native combine validator only admits context calls. Rebuild
        # the causal launch from its source dimensions and check every field
        # before deriving the per-request (possibly one) dynamic counts.
        shape = {k: kernel.shape[k] for k in ("batch", "q_len", "kv_len", "num_query_heads")}
        shape.update(qk_head_dim=192, v_head_dim=128, kv_lora_rank=512)
        attrs = {k: kernel.attributes[k] for k in ("q_lens", "kv_lens", "causal", "kv_dist")}
        attrs.update(kv_layout="mla", full_cuda_graphs=False, max_cudagraph_capture_size=0)
        cap = causal_splits(shape, kernel.dtype, "mla_prefill", attrs, self)
        if ((block_m, block_n) != (128, 128) or cap <= 1 or kernel !=
                launch._select_fa3_split_prefill_specs(
                    shape, kernel.dtype, attrs, self, splits=cap, scheduler_metadata_precomputed=False)[-1]):
            raise ValueError("Causal MLA combine differs from the selected Fast launch")
        return launch.v030_gqa_dynamic_splits(
            attrs["q_lens"], attrs["kv_lens"], ratio=1, kv_heads=shape["num_query_heads"],
            block_m=block_m, block_n=block_n, split_cap=cap, num_sms=int(self.num_compute_units),
            allow_source_padding=False)

    def fa3_mla_forward_specs(self, shape, dtype, variant, attributes, *, scheduler_metadata_precomputed):
        try:
            return super().fa3_mla_forward_specs(
                shape, dtype, variant, attributes,
                scheduler_metadata_precomputed=scheduler_metadata_precomputed)
        except NotImplementedError as error:
            if (str(error) != "FA3 MLA call is outside the pinned source/mechanism domain"
                    or scheduler_metadata_precomputed):
                raise
            splits = causal_splits(shape, dtype, variant, attributes, self)
            if splits <= 1:
                raise
        # This is the tracer's *external* memory ABI. Its internal launch
        # prices are replaced together, retaining the actual split count.
        prepare = KernelSpec(kind=KernelKind.VECTOR, hardware_id=self.hardware_id,
            shape={"batch": shape["batch"]}, dtype="int32", variant="fa3_prepare_varlen",
            launch=launch.select_fa3_prepare_varlen_launch(shape["batch"]),
            attributes={"num_splits_static": splits})
        boundary = launch.LaunchConfig(
            algorithm=launch.FA3_PREFILL_ALGORITHM, grid=(int(self.num_compute_units), 1, 1),
            block=(384, 1, 1), cluster=(1, 1, 1), execution_variant=variant,
            tiling=launch.TilingSpec(tile_shape={"q": 128, "kv": 128, "qk_head": 192, "value_head": 128},
                                     pipeline_depth=2, num_kv_splits=1),
            parameters=launch._source_parameters(1, False))
        return prepare, KernelSpec(kind=KernelKind.FLASH_ATTN, hardware_id=self.hardware_id,
                                   shape=shape, dtype=dtype, variant=variant, launch=boundary,
                                   attributes=attributes)


def split_main(main, hardware):
    """Use Uni3Sim's CTA geometry, causal panel limits and partial O/LSE stores."""
    from src.kernel.predictors import flash_attn as fa
    q, kv = fa._fa3_lengths(main)
    heads = main.shape["num_query_heads"]
    tiles = dict(block_m=128, block_n=128, kv_heads=heads)
    splits = fa._fa3_request_tile_splits(
        q, kv, main.launch.tiling.num_kv_splits, int(hardware.num_compute_units), ratio=1, **tiles)
    geometry = dict(heads=heads, splits=splits, causal=main.attributes["causal"], **tiles)
    work = fa._fa3_gqa_partial_source_work(q, kv, **geometry)
    tasks = fa._fa3_gqa_source_tasks(q, kv, head_dim=192, value_head_dim=128, **geometry)
    reads = sum((t.packed_q_rows * 192 + t.read_kv_rows * (192 + 128)) * 2
                for t in tasks if t.panel_count)
    partial_rows = heads * sum(n * s for n, s in zip(q, splits) if s > 1)
    direct_rows = heads * sum(n for n, s in zip(q, splits) if s == 1)
    writes = (work["materialized_partial_output_rows"] * 128 * 4 + partial_rows * 4
              + direct_rows * (128 * 2 + 4))
    cold_reads = heads * (sum(q) * 192 + sum(kv) * (192 + 128)) * 2
    costs = fa._fa3_mla_prefill_capacity_costs(main, hardware, splits)
    active = min(main.launch.grid[0], len(costs))

    def capacity(role):
        return hardware.resource_by_role(role).effective_capacity(
            active, sm_freq_hz=hardware.nominal_sm_freq_hz, dram_freq_hz=hardware.nominal_dram_freq_hz)

    critical = max(time for time, _ in fa._fa3_list_schedule(costs, main.launch.grid[0]))
    groups = {"fa3_split_prefill_critical_cta": critical,
              "fa3_split_prefill_l2": (reads + writes) / capacity("l2_cache"),
              "fa3_split_prefill_cold_dram": (cold_reads + writes) / capacity("dram")}
    cold = (hardware.dram_latency_ns - hardware.l2_latency_ns) * 1e-9
    if cold < 0:
        raise ValueError("FA3 cold DRAM latency must include its L2-ready prefix")
    duration = max(cold + critical, hardware.dram_latency_ns * 1e-9
                   + max(groups["fa3_split_prefill_l2"], groups["fa3_split_prefill_cold_dram"]))
    result = fa._fa3_mla_prefill_capacity_diagnostics(
        fa._fa3_kernel_prediction(main, hardware, duration, groups, max(groups, key=groups.get)))
    return replace(result, diagnostics=replace(result.diagnostics,
        limitations=result.diagnostics.limitations + (
            "fa3_split_prefill_scratch_aggregate_without_shared_native_bindings",
            "fa3_split_prefill_cta_memory_and_barrier_overlap_unbound")))


def split_evaluator(stages, hardware, evaluate, stats):
    """Keep all native public operand and dependency validations in the caller."""
    if len(stages) != 2 or not isinstance(hardware, FastMLAHardware):
        return evaluate
    spec = stages[-1].kernel_spec
    splits = causal_splits(spec.shape, spec.dtype, spec.variant, spec.attributes, hardware)
    if splits <= 1:
        return evaluate
    # The model wrapper owns the optional public return. The internal
    # combine always writes both O and LSE, including a causal call.
    internal = {k: v for k, v in spec.attributes.items() if k != "return_softmax_lse"}
    prepare, main, combine = launch._select_fa3_split_prefill_specs(
        spec.shape, spec.dtype, internal, hardware, splits=splits,
        scheduler_metadata_precomputed=False)

    def price(kernel, device, method, *, memory_bindings):
        if kernel is stages[0].kernel_spec:
            return evaluate(prepare, device, method, memory_bindings=None)
        if kernel is not spec or memory_bindings is None or method != "midlayer":
            raise ValueError("Fast causal split requires a bound MLA prefill")
        from src.kernel.predictors import flash_attn as fa
        first = split_main(main, device)
        last = fa._fa3_gqa_observed_prediction(combine, device)
        stats["causal_split_prefills"] += 1
        groups = {**first.t_per_group, "fa3_split_combine": last.t_total_s}
        diagnostics = replace(first.diagnostics, limitations=first.diagnostics.limitations + (
            "fast_causal_split_main_and_combine_with_aggregate_scratch_traffic",))
        return replace(first, t_total_s=first.t_total_s + last.t_total_s,
                       t_launch_s=first.t_launch_s + last.t_launch_s,
                       t_per_group=groups, t_per_resource=groups, diagnostics=diagnostics)
    return price
