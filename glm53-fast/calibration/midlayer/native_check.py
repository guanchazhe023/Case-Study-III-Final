"""Run from upstream repository root with PYTHONPATH=$PWD. No AsterMind imports."""
import sys,os,json,traceback,time,collections,inspect
from pathlib import Path
from src.kernel.hardware_spec import HWSpec
from src.serving.deployment.deployment_config import DeploymentConfig,WorkerPoolConfig,CollectiveConfig,PipelineP2PConfig
from src.serving.deployment.deployment_plan import build_deployment_plan
from src.serving.kernel_lowering.kernel_predict import KernelPredictionMemo,predict_kernel_plan
from src.serving.kernel_lowering.lower_workload import lower_workload
from src.serving.schedule.schedule_step import ScheduleStep,ScheduledRequest
from src.serving.workload.model_config import load_model_config
from src.serving.parallelism.parallel_config import ParallelConfig
from src.serving.workload.runtime_inputs import ExpertRoutingInput
from src.serving.workload.traced_models import trace_kimi_k3_forward
for f in (trace_kimi_k3_forward, lower_workload,predict_kernel_plan):
 assert Path(inspect.getfile(inspect.unwrap(f))).resolve().is_relative_to(Path.cwd()/'src')
assert not any('astermind' in m for m in sys.modules)
model=load_model_config('configs/model/kimi-k3.json')
hw=HWSpec('configs/hardware/nvidia_h200.yaml')
tp,pp=8,2
dep=build_deployment_plan(DeploymentConfig('colocated',(
 WorkerPoolConfig('main','colocated','nvidia_h200',ParallelConfig(tensor_parallel_size=tp,pipeline_parallel_size=pp,enable_expert_parallel=False), tuple(range(16)),
 collectives=tuple(CollectiveConfig(op,'ring','nvlink','ring','k3-test-fabric','analytical_roofline_v1') for op in ('all_reduce','all_gather')),
 pipeline_p2p=(PipelineP2PConfig(0,1,'send_recv','nvlink','point_to_point','k3-pp-test','analytical_roofline_v1'),)),)),num_layers=model.num_hidden_layers,num_experts=model.num_experts)
pool=dep.worker_pools['main']
data=json.load(open('../../longreal.json'))
data['long-900-synthetic-D64']=[['decode',1,4096,4096,0] for _ in range(64)]
opt=os.getenv('VARIANT','')
def check(idx):
 key=next(k for k in data if k.startswith(f'long-{idx:03}-'))
 rows=data[key]
 out=dict(src=str(Path.cwd()),key=key,rows=rows)
 def write(stage):
  out['stage']=stage
  Path('../'+Path.cwd().name+opt+'-'+str(idx)+'.json').write_text(json.dumps(out,indent=1))
  print(key,stage,flush=True)
 try:
  write('input')
  req=tuple(ScheduledRequest(f'r{i}',p,q if p=='prefill' else 0,q if p=='decode' else 0,computed_tokens=h,raw_model_output_tokens=int(p=='decode' or q+h==prompt)) for i,(p,q,h,prompt,hit) in enumerate(rows))
  step=ScheduleStep('k3-audit','main',req)
  offsets=[];positions=[];pos=768
  for p,q,h,prompt,hit in rows:
   offsets.extend(range(pos+h,pos+h+q));positions.extend(range(h,h+q));pos+=(q+h+767)//768*768
  n=len(offsets)
  tier='ALLREDUCE_OVERLAP' if n<=256 else 'COLUMN_PARALLEL'
  out['tier']=tier
  src=trace_kimi_k3_forward(model,step,pool,ExpertRoutingInput.seeded_assumption('k3-tp-explicit-routing',42),
   input_ids=(1,)*n,positions=tuple(positions),slot_mapping=tuple(offsets),cache_capacity_tokens=pos,
   state_indices_by_layer=tuple(tuple(range(1,len(req)+1)) if kind=='kda' else () for kind in model.kimi_k3_semantics.layer_attention_types),
   state_pool_slots=len(req)+1,source_max_model_len=262144,max_batched_tokens=8192,
   prefill_output_source='supports_out' if any(x.phase=='prefill' for x in req) else None,latent_tail_tier=tier,
   fa3_hardware=hw if 'fa' in opt else None)
  out['nodes']=len(src.graph.nodes)
  write('graph')
  hwmap={'nvidia_h200':hw}
  g=src.graph
  if 'tile' in opt:
   g.bind_model_execution_version("vllm_0_30_0")
   g=g.with_bf16_tiled_reference().with_cuda_norm_source()
  plan=lower_workload(g,dep,hwmap)
  out['calls']=len(plan.calls)
  out['resources']=dict(collections.Counter(str(x.resource) for x in plan.calls))
  write('plan')
  if opt:
   from src.serving.kernel_lowering.kernel_predict import preflight_kernel_plan
   cover=preflight_kernel_plan(plan,hwmap)
   gaps=[b for a in cover.calls for b in a.failures()]
   out['gaps']=dict(collections.Counter(str((v.variant,v.condition)) for v in gaps))
   out['gap_count']=len(gaps)
   write('preflight')
  for mode in ['midlayer','roofline']:
   try:
    pred=predict_kernel_plan(plan,hwmap,mode,KernelPredictionMemo())
    out[mode]=dict(n=len(pred),one=str(next(iter(pred.values())))[:440])
    counts=collections.Counter()
    for x in plan.calls:
     p=pred[x.call_id]
     counts[str((x.resource,x.kernel_spec.kind.name,p.bottleneck_group))]+=p.t_total_s*1e6
    out[mode]['totals_us']=dict(counts)
   except Exception:
    out[mode]=dict(error=traceback.format_exc()[-1350:])
    print(out[mode]['error'][-525:])
   write(mode)
  if 'pair' in opt and 'n' in out['roofline']:
   from dataclasses import replace
   from src.serving.kernel_lowering.kernel_plan import KernelPlan
   assert not plan.block_repeats
   drop={a.location for a in cover.calls if a.failures()}
   assert drop.issubset({x.call_id for x in plan.calls})
   kept=[x for x in plan.calls if x.call_id not in drop and x.resource in ('compute','dram')]
   assert all(len(x.source_node_ids)>=1 for x in kept)
   # Sum standalone kernel service on the same ranks. No scheduling or E2E claims.
   part=KernelPlan([replace(x,dependencies=()) for x in kept])
   mid=predict_kernel_plan(part,hwmap,'midlayer',KernelPredictionMemo())
   rr=predict_kernel_plan(part,hwmap,'roofline',KernelPredictionMemo())
   assert all(abs(rr[x.call_id].t_total_s-pred[x.call_id].t_total_s)<1e-15 for x in kept)
   totals=collections.defaultdict(lambda:[0,0.,0.])
   out['excluded_mla_us']=sum(pred[x.call_id].t_total_s*1e6 for x in plan.calls if x.kernel_spec.variant=='mla_decode' and x.rank in (0,8))
   out['excluded_roof_us']=sum(pred[x.call_id].t_total_s*1e6 for x in plan.calls if x.call_id in drop and x.rank in (0,8))
   for x in kept:
    if x.rank not in (0,8):continue
    a,b=rr[x.call_id],mid[x.call_id]
    for k in ('ALL',x.kernel_spec.variant):
     t=totals[k];t[0]+=1;t[1]+=a.t_total_s*1e6;t[2]+=b.t_total_s*1e6
    if 'attention:packed' in x.call_id and 'example' not in out:
     out['example']=[x.call_id,dict(x.kernel_spec.shape),a.t_total_s*1e6,b.t_total_s*1e6,str(b)[:500]]
   out['pairs']=dict(totals)
   write('pairs')
 except Exception:
  out['error']=traceback.format_exc()[-1500:]
  print(out['error'][-600:])
  write('failed-'+out['stage'])
for i in sys.argv[1:]:check(int(i))
