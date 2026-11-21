"""Research vLLM 0.30 CPU Scheduler bridge for UC3. No inference model is loaded."""
from types import SimpleNamespace

from src.serving.kv_cache.kv_cache_events import KVCacheEvent
from src.serving.workload.model_config import load_model_config


def construct_scheduler(config, requested, storage_options=None):
    import torch
    from vllm.config import CacheConfig, ParallelConfig, SchedulerConfig, StructuredOutputsConfig
    from vllm.config.ec_manager_config import EncoderCacheManagerConfig
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, KVCacheTensor
    from vllm.v1.structured_output import StructuredOutputManager

    model = load_model_config(requested.model)
    tp, pp = requested.tensor_parallel_size, requested.pipeline_parallel_size
    if (tp, pp, model.attention_layout) not in ((8,4,"mla"),(8,4,"dsa_mla")):
        raise ValueError("expected validated UC3 MLA geometry")
    from src.serving.parallelism.pp import pipeline_layer_ranges_for_model
    ranges = pipeline_layer_ranges_for_model(model, pp)
    layer_start, layer_end = max(ranges, key=lambda p: model.kv_bytes_per_token_for_layer_range(tp,*p))
    scheduler_config = SchedulerConfig(
        max_model_len=requested.max_model_len, is_encoder_decoder=False,
        max_num_batched_tokens=config.max_batched_tokens, max_num_seqs=config.max_requests,
        enable_chunked_prefill=True, async_scheduling=False, policy="fcfs",
        long_prefill_token_threshold=0, watermark=(storage_options or {}).get("watermark", 0.0),
        # Keep the new version's native default; record this difference.
        scheduler_reserve_full_isl=True,
    )
    cache = CacheConfig(block_size=config.kv_block_size_tokens,
                        enable_prefix_caching=requested.enable_prefix_caching)
    # Explicit layer/token/head layout for the CPU allocator; no GPU backend
    # is loaded to resolve it. This does not inject addresses into M-L.
    cache.kv_cache_layout = "LBNHC"
    cache.num_gpu_blocks = config.num_kv_blocks
    cache.num_gpu_blocks_override = config.num_kv_blocks
    view = SimpleNamespace(
        max_model_len=requested.max_model_len, original_max_model_len=requested.max_model_len,
        vocab_size=model.vocab_size, dtype=torch.bfloat16,
        is_encoder_decoder=False, is_diffusion=False, uses_mrope=False,
        enable_return_routed_experts=False, is_multimodal_model=False, supports_multimodal_inputs=False, skip_tokenizer_init=True, return_sampling_mask=False,
    )
    parallel = ParallelConfig(tensor_parallel_size=tp, pipeline_parallel_size=pp,
                              enable_expert_parallel=requested.enable_expert_parallel)
    bundle = SimpleNamespace(
        model_config=view, cache_config=cache, scheduler_config=scheduler_config,
        parallel_config=parallel,
        structured_outputs_config=StructuredOutputsConfig(), ec_manager_config=EncoderCacheManagerConfig(),
        attention_config=SimpleNamespace(hisparse_config=None),
        observability_config=SimpleNamespace(per_request_spec_decode_metrics=None,
                                             kv_cache_metrics=False, enable_mfu_metrics=False),
        lora_config=None, kv_events_config=None, kv_transfer_config=None, ec_transfer_config=None,
        speculative_config=None, is_mm_encoder_only=False, num_speculative_tokens=0,
        num_lookahead_tokens=0, num_prefill_lookahead_tokens=0, max_in_flight_tokens=0,
        max_concurrent_batches=1, use_v2_model_runner=False,
        aux_output_config=SimpleNamespace(enabled=False),
    )
    from vllm.v1.kv_cache_interface import MLAAttentionSpec
    spec = MLAAttentionSpec(block_size=config.kv_block_size_tokens,
        num_kv_heads=1, head_size=int(config.kv_bytes_per_token), dtype=torch.uint8)
    names = ["logical.aggregate.attention_kv"]
    kv = KVCacheConfig(config.num_kv_blocks,
                       [KVCacheTensor(size=config.num_kv_blocks * spec.page_size_bytes, layers=[name],
                                      layer_stride=config.num_kv_blocks * spec.page_size_bytes,
                                      block_stride=spec.page_size_bytes) for name in names],
                       [KVCacheGroupSpec(names, spec)])
    capacity = dict((storage_options or {}).get("capacity", {}))
    if capacity.get("source_mode") == "analytical_current_vllm_allocator":
        from vllm.v1.core.kv_cache_utils import get_kv_cache_configs
        cache.num_gpu_blocks_override = None
        kv = get_kv_cache_configs(bundle, [{name: spec for name in names}],
                                  [capacity["available_kv_bytes"]])[0]
        cache.num_gpu_blocks = kv.num_blocks
    capacity.update(num_kv_blocks=kv.num_blocks,
                    logical_kv_block_tokens=config.kv_block_size_tokens,
                    tensor_parallel_size=tp, pipeline_parallel_size=pp,
                    data_parallel_size=1, data_parallel_rank=0,
                    kv_geometry_layer_range=[layer_start, layer_end],
                    kv_cache_layout=cache.kv_cache_layout,
                    allocated_kv_tensor_bytes=sum(t.size for t in kv.kv_cache_tensors),
                    native_allocator="vllm.v1.core.kv_cache_utils.get_kv_cache_configs"
                    if capacity.get("source_mode") == "analytical_current_vllm_allocator" else "explicit_debug_geometry")
    if sum(t.size for t in kv.kv_cache_tensors) != (kv.num_blocks
            * config.kv_block_size_tokens * config.kv_bytes_per_token):
        raise ValueError("latest Scheduler KV geometry differs from native M-L model")
    scheduler = Scheduler(bundle, kv, StructuredOutputManager(bundle), config.kv_block_size_tokens)
    scheduler.orbitserve_capacity = capacity
    return scheduler


def normalize_sampled_feedback(step, sampled_token_ids, vocab_size):
    """Validate explicit worker feedback; retain original dummy replay by default."""
    if sampled_token_ids is None:
        return {rid:[0]*count for rid,count in step.generated_tokens.items()}
    if type(vocab_size) is not int or vocab_size<1:
        raise ValueError("positive feedback vocabulary required")
    if type(sampled_token_ids) is not dict or set(sampled_token_ids)!=set(step.generated_tokens):
        raise ValueError("sampled feedback must identify every scheduled request exactly once")
    for rid,values in sampled_token_ids.items():
        if type(values) is not list or len(values)!=step.generated_tokens[rid]:
            raise ValueError("sampled feedback count disagrees with normalized Scheduler step")
        if any(type(token) is not int or not 0<=token<vocab_size for token in values):
            raise ValueError("sampled feedback token outside model vocabulary")
    return {rid:list(sampled_token_ids[rid]) for rid in step.generated_tokens}


class LatestControlPlane:
    def has_work(self):
        return bool(self.scheduler.requests)

    def add_requests(self, requests):
        for request in requests:
            self.add_request(request)

    def blocks(self, request_id):
        groups = self.scheduler.kv_cache_manager.get_block_ids(request_id)
        if len(groups) != 1:
            raise RuntimeError("adapter requires exactly one KV group")
        return tuple(groups[0])

    def kv_event(self, request_id, action, start_block, end_block):
        start = start_block * self.config.kv_block_size_tokens
        end = end_block * self.config.kv_block_size_tokens
        return KVCacheEvent(request_id, action, "hbm", start, end,
                            (end-start) * self.config.kv_bytes_per_token)

    def complete_step(self, step, now, *, sampled_token_ids=None, **flags):
        from vllm.v1.outputs import ModelRunnerOutput
        if any(flags.values()) or self.pending is None or self.pending[0] != step:
            raise RuntimeError("invalid feedback or real model execution requested")
        ids = list(step.generated_tokens)
        feedback=normalize_sampled_feedback(step,sampled_token_ids,self.scheduler.vllm_config.model_config.vocab_size)
        output = ModelRunnerOutput(req_ids=ids, req_id_to_index={rid:i for i,rid in enumerate(ids)},
                                   sampled_token_ids=[feedback[rid] for rid in ids])
        result = self.scheduler.update_from_output(self.pending[1], output)
        emitted = {rid: 0 for rid in ids}
        actual_finished = set()
        for batch in result.values():
            for row in batch.outputs:
                emitted[row.request_id] += len(row.new_token_ids)
                if row.finish_reason is not None:
                    actual_finished.add(row.request_id)
        if emitted != dict(step.generated_tokens) or actual_finished != set(step.finished_request_ids):
            raise RuntimeError("native Scheduler feedback disagrees with normalized M-L step")
        for rid in actual_finished:
            self.validate_finished_storage(rid)
        self.pending = None
        return 0.0

    def validate_finished_storage(self, rid):
        if rid in self.scheduler.requests or self.blocks(rid):
            raise RuntimeError("finished request was not released")





