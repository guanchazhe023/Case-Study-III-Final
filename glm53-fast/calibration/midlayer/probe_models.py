import sys,os
from pathlib import Path
m=sys.argv.pop(1)
from src.serving.kv_cache.kv_cache_config import KVCacheTierConfig,KVCacheConfig
source=Path('../../native_check.py').read_text()
source=source.replace('kimi-k3.json',m+'.json').replace("num_experts=model.num_experts)","num_experts=model.num_experts,pipeline_layer_partition="+("(38,40)" if m.startswith('glm') else 'None')+")")
source=source.replace('opt=os.getenv', 'opt="'+m+'"+os.getenv')
if m.startswith(('qwen','llama')):
 source=source.replace('collectives=tuple','kv_cache=KVCacheConfig((KVCacheTierConfig("hbm",8*1024**3,16),),model.kv_bytes_per_token_per_parallel_rank(8,2)),collectives=tuple')
source=source[:source.index('  src=trace_kimi')]+"""
  from src.serving.workload.traced_models import trace_glm_dsa_forward,trace_deepseek_v4_forward
  route=ExpertRoutingInput.seeded_assumption('explicit_case',42)
  kwargs=dict(input_ids=(1,)*n,positions=tuple(positions),slot_mapping=tuple(offsets),cache_capacity_tokens=pos,
    source_max_model_len=8192,max_batched_tokens=8192,workspace_initial_capacity_bytes=(0,)*16,
    source_prompt_lengths=tuple(r[3] for r in rows))
  if m.startswith(('qwen','llama')):
   from src.serving.workload.traced_models import trace_dense_pipeline_forward
   from src.serving.workload.traced_models import dense_hbm_kv_slots
   from dataclasses import replace
   pages=[];off=768
   for p,q,h,prompt,hit in rows:
    pages.append(tuple(range(off//16,(off+q+h+15)//16)));off+=(q+h+767)//768*768
   req=tuple(replace(r,kv_block_ids=(ids,),kv_block_size_tokens=16,kv_block_count=pos//16) for r,ids in zip(req,pages))
   step=ScheduleStep('gqa-audit','main',req)
   read,_=dense_hbm_kv_slots(step)
   src=trace_dense_pipeline_forward(model,step,pool,input_ids=(1,)*n,positions=tuple(positions),slot_mapping=tuple(offsets),cache_capacity_tokens=pos,source_profile='cuda_eager_inplace',read_slots=read)
   from src.serving.workload.traced_models import _bind_ordinary_fa3_gqa_source
   src=_bind_ordinary_fa3_gqa_source(src,pool,hw,'vllm_0_30_0')
  elif m.startswith('glm'):
   from src.serving.workload.traced_glm_pipeline import trace_glm_pipeline_forward
   src=trace_glm_pipeline_forward(model,step,pool,route,target_sampling_source='vllm_0_30_plain_greedy_bf16',
    selection_source='declared_causal_topk',source_profile=f'vllm_0_30_v32_{model.weight_dtype}_sync_explicit_allreduce',**kwargs)
  else:
   src=trace_deepseek_v4_forward(model,step,pool,hw,route,source_use_deep_gemm=False,
    linear_source_profile='vllm_0_30_row_major_group128_fp32',indexer_selection_source='declared_causal_topk',**kwargs)
"""+source[source.index("  out['nodes']"):]
exec(source)
