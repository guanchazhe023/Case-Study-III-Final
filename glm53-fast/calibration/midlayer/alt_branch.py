import os,sys
from pathlib import Path
from src.serving.kernel_lowering.memory_bindings import snapshot_trace_memory
m=sys.argv[1]
v=os.environ['VARIANT']
s=Path('../../native_check.py').read_text()
if m=='glm-5.3':
 p=Path('../../probe_models.py').read_text()
 exec(p[:p.rindex('exec(source)')])
 s=source
 if 'sparse' in v:
  s=s.replace("selection_source='declared_causal_topk',source_profile=", "prefill_attention_source='force_sparse_mqa',selection_source='declared_causal_topk',source_profile=")
 if 'packed' in v:
  from src.serving.workload.traced_models import _fp8_expert_node,_glm_packed_index_capacity
  from src.serving.workload.runtime_inputs import GLM_TRITON_EXPERTS
  if 'fused' in v:
   from src.serving.workload.traced_models import _bind_glm_cuda_provider
   s=s.replace("selection_source='declared_causal_topk',","selection_source='declared_causal_topk',mnnvl_fused_allreduce=True,")
   s=s.replace('  g=src.graph','  g=_bind_glm_cuda_provider(src.graph,observed_decode=False,cutlass=False,native_target=True,version="vllm_0_30_0")')
  s=s.replace('route,target_sampling_source=',"route,cache_dtype='fp8_ds_mla',packed_index_capacity=_glm_packed_index_capacity(8192,64,0),target_sampling_source=")
  s=s.replace('  plan=lower_workload',"""  g=g.with_nodes(_fp8_expert_node(node,GLM_TRITON_EXPERTS) for node in g.nodes)
  plan=lower_workload""")
  s=s.replace("  step=ScheduleStep", """  from dataclasses import replace
  ids=[];base=768
  for p,q,h,prompt,hit in rows:
   ids.append(tuple(range(base//64,(base+q+h+63)//64)));base+=(q+h+767)//768*768
  req=tuple(replace(r,kv_block_ids=(pages,),kv_block_size_tokens=64,kv_block_count=base//64) for r,pages in zip(req,ids))
  step=ScheduleStep""",1)
else:
 sys.argv.pop(1)
 s=s.replace("opt=os.getenv","opt='k3'+os.getenv")
 if 'ref' in v:
  s=s.replace('tp,pp=8,2','tp,pp=1,16').replace('latent_tail_tier=tier','latent_tail_tier=None').replace("pipeline_p2p=(PipelineP2PConfig(0,1,'send_recv','nvlink','point_to_point','k3-pp-test','analytical_roofline_v1'),)","pipeline_p2p=tuple(PipelineP2PConfig(i,i+1,'send_recv','nvlink','point_to_point','k3-pp-test','analytical_roofline_v1') for i in range(15))")
s=s.replace("def check(idx):","""data['long-980-P']=[['prefill',512,0,512,0]]
data['long-981-D']=[['decode',1,512,512,0]]
data['long-982-M']=[['decode',1,127,127,0],['prefill',512,0,512,0]]
def check(idx):""")
s=s.replace("plan=lower_workload(g,dep,hwmap)","plan=lower_workload(g,dep,hwmap,source_memory_context=snapshot_trace_memory(src,g))")
s=s.replace("  if opt:", "  if Path.cwd().name=='dev':")
s=s.replace("out[mode]['totals_us']=dict(counts)","""out[mode]['totals_us']=dict(counts)
    if mode=='midlayer':
     from src.serving.kernel_lowering.execution_timeline import build_execution_timeline
     out['time_ms']=float(build_execution_timeline(plan,pred,materialize_timeline_details=False).duration_s)*1000""")
if 'full' in v:
 s=s.replace('source_max_model_len=8192','source_max_model_len=262144')
 s=s.replace('def check(idx):',"""for b in (1,2,4,8,16,32,64):data[f'long-{900+b}-D']=[['decode',1,4096,4096,0] for _ in range(b)]
data['long-970-M']=[['decode',1,4096,4096,0] for _ in range(63)]+[['prefill',512,0,512,0]]
def check(idx):""")
 if 'ref' in v: s=s.replace('_fp8_expert_node(node,GLM_TRITON_EXPERTS)',"_fp8_expert_node(node,'triton_reference')")
exec(s)
