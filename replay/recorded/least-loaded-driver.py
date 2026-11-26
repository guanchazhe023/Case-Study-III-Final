"""Replay a complete arrival window with the ten-Cell Roofline candidate."""
import gzip
import sys,json,time,dataclasses,subprocess,argparse,traceback,hashlib,os
from pathlib import Path
p=RPC_ROOT/'workspace/outputs/wildchat-fast-20261114/fast';w=ROOT
p.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(OUT),str(SOURCE.parent),str(w/'outputs/uc3-online-stage-20261114/native'),str(w/'outputs/astermind-v1-compute-repair-20261113')]
a=argparse.ArgumentParser();a.add_argument('--max-templates',type=int,default=2);a.add_argument('--grouped-moe',action='store_true');a.add_argument('--gateway-map',type=Path,required=True);a.add_argument('--policy',choices=['nearest','min_load','round_robin'],default='nearest');a.add_argument('--horizon',type=float,default=900);a.add_argument('--arrival-cutoff',type=float,required=True);a.add_argument('--trace',type=Path,required=True);a.add_argument('--network-offset',type=float,required=True);a.add_argument('--label',required=True);args=a.parse_args()
result_dir=Path(os.environ['DAY_DIR'])/args.policy;result_dir.mkdir(parents=True,exist_ok=True)
out=result_dir/f'ten-roofline-day-{args.label}.json';tic=time.perf_counter();result=dict(policy=args.policy,status='initializing',mode='legacy grouped Roofline with force_sparse_mqa; original Scheduler/KV; legacy Comm; no aggregate link capacity sharing',network_absolute_offset_s=args.network_offset,arrival_cutoff_s=args.arrival_cutoff,horizon_s=args.horizon,errors=[])
progress_path=out.with_suffix('.progress.jsonl')
if out.exists() or progress_path.exists():raise FileExistsError('Use a fresh experiment label')
progress_path.write_text('')
def progress(event,**fields):
 with progress_path.open('a') as fp:fp.write(json.dumps(dict(event=event,policy=args.policy,wall_s=time.perf_counter()-tic,**fields),default=str)+'\n')
def save():
 tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,default=str));tmp.replace(out)
class Journal:
 def __init__(self,name,write_rows=True):
  self.path=out.with_suffix(f'.{name}.jsonl.gz')
  self.count=0
  self.file=gzip.open(self.path,'xt',encoding='utf-8',compresslevel=1) if write_rows else None
  journals[name]=self
 def append(self,row):
  self.count+=1
  if self.file:self.file.write(json.dumps(row,default=str)+'\n')
 def __len__(self):return self.count
 def descriptor(self):return dict(count=self.count,path=str(self.path) if self.file else None)
journals={}
def journal(name):return journals[name] if name in journals else Journal(name)
result['compute_contract']=dict(source='vllm_0_30_v32_bf16_sync_explicit_allreduce',
    prediction='native-derived compact Roofline',prefill_attention_source='force_sparse_mqa',
    approximate_efficiency_multiplier=False,history_duration_cache=False,
    source_activation_memory='timing-only; native report omitted on warm template hits')
result['source_transform_manifest']=TRANSFORM_MANIFEST
result['compute_contract'].update(prediction='legacy',moe_timing='legacy',history_duration_cache=True,approximate_efficiency_multiplier=True)
result['scheduler_host_s']={'plan':0.,'complete':0.}
result['phase_host_s']={}
result['compute_contract'].update(hbm_efficiency=1.0, tensor_efficiency=0.70)
result['kv_audit_storage']='counts only; live KV unchanged'
result['response_contract']='first token immediately, remaining tokens after decode'
result['structure_cache']=dict(max_templates=args.max_templates,grouped_moe=args.grouped_moe)
save();rpc=None
try:
 if args.network_offset!=0 or args.horizon not in (300.,7200.,86400.) or not 0<args.arrival_cutoff<=args.horizon:raise ValueError('explicit validated observation window required')
 if args.max_templates<1:raise ValueError('positive cache bound required')
 manifest=json.loads((RPC_ROOT/'manifest.json').read_text())
 if float(manifest['horizon_s'])!=args.horizon or not manifest.get('horizon_guard'):raise ValueError('RPC manifest differs from observation request')
 trace_path=args.trace
 source_rows=[json.loads(x) for x in trace_path.read_text().splitlines()]
 if not source_rows or any(not 0<=r['arrival_time_s']<args.arrival_cutoff or abs(r.get('original_arrival_time_s',r['arrival_time_s'])-r['arrival_time_s']-args.network_offset)>1e-8 for r in source_rows):raise ValueError('Expected the original or rebased window, with matching absolute arrivals')
 rpc_env=dict(os.environ,ASTER_ROUTING_POLICY='min_propagation',ASTER_NETWORK_HORIZON_S=str(args.network_offset+args.horizon),ASTER_ROOFLINE_NETWORK_OFFSET=str(args.network_offset))
 rpc_env.pop('ASTER_ALLOW_MISSING_TIMELINE',None)
 rpc_env['PYTHONPATH']='/root/pr20-network-eval-1794847439/tmp/offline-bounded-memory-20261114:' + rpc_env.get('PYTHONPATH','')
 rpc_script='exact1_rpc.py'
 if args.network_offset==0:
  earliest=min(row['arrival_time_s'] for row in source_rows)
  rpc_env['ASTER_DAY_FIRST_ARRIVAL_S']=str(earliest)
  result['first_request_arrival_s']=earliest
  rpc_script='frame24_day_rpc.py'
 rpc=subprocess.Popen([sys.executable,str(p.parent/rpc_script)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,env=rpc_env)
 ready_line=rpc.stdout.readline()
 if not ready_line:raise RuntimeError(f'Network RPC exited before the ready handshake (status {rpc.wait()}); see the child traceback')
 ready=json.loads(ready_line);assert ready.get('ready');
 if float(ready.get('validated_horizon_s',-1))<args.network_offset+args.horizon:raise ValueError('Network did not validate requested drain horizon')
 assert len(ready['cells'])==10 and all(len(v)==4 for v in ready['cells'].values());result['network']=ready
 def network(q):
  started=time.perf_counter()
  if q['time_s']>args.horizon:raise ValueError('External Network queried after the observation horizon')
  absolute_time=q['time_s']+args.network_offset
  if absolute_time>=args.network_offset+args.horizon:
   return dict(status='no_route',retry_at_s=None,reason='external topology ends at the observation horizon')
  q=dict(q,time_s=absolute_time)
  rpc.stdin.write(json.dumps(q)+'\n');rpc.stdin.flush();x=json.loads(rpc.stdout.readline())
  result['network_online_wall_s']=result.get('network_online_wall_s',0.)+time.perf_counter()-started
  if not x['ok'] and x['error']!='No route before validated horizon':raise RuntimeError(x['error'])
  response=x['result'] if x['ok'] else dict(status='no_route',retry_at_s=None,reason=x['reason'])
  if response.get('status')=='observation_horizon_reached':
   result['horizon_censored_rpc_calls']=result.get('horizon_censored_rpc_calls',0)+1
   response=dict(response,status='no_route',censor_reason='observation_horizon_reached')
  for key in ('start_s','end_s','relay_end_s','retry_at_s'):
   if response.get(key) is not None:
    response['absolute_'+key]=response[key];response[key]-=args.network_offset
  return response
 from control_new import make,ml,root
 from astermind.engine.compute.serving import ServingScheduler
 from astermind.engine.cell_events import CellRequest
 from astermind.engine.compute.runtime import create_midlayer_runtime,MidlayerCellConfig
 from astermind.engine.compute.batch_executor import RuntimeBatchExecutor
 from astermind.engine.network_host import DeviceRuntimeHost,DeviceCommunicationRuntime
 from astermind.builder.config import SimulationConfig
 from astermind.engine.compute.placement import RankPlacement
 from astermind.engine.clock import Time
 import batch_roofline
 from batch_roofline import Communication, Parameters, install
 from fast_cell_comm import install as install_fast_comm
 install_fast_comm(Communication, verify=False)
 result['fast_cell_comm']=True
 assert batch_roofline.H200_HBM_BPS == 4.8e12
 batch_roofline.H200_HBM_BPS = 4620000000000.0
 result['compute_contract']['h200_hbm_Bps'] = 4620000000000.0
 from day1_kv import install as install_kv
 from incremental_hash import install as install_hash
 import importlib,inspect
 loaded_dependencies={}
 for dependency in ('control_new','day1_kv','incremental_hash','batch_roofline'):
  module=importlib.import_module(dependency);path=Path(inspect.getfile(module)).resolve()
  loaded_dependencies[dependency]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
 result['loaded_dependencies']=loaded_dependencies
 save()
 import importlib.metadata
 assert importlib.metadata.version('vllm')=='0.30.0'
 result['scheduler_version']='0.30.0'
 basepath=w/'outputs/astermind-v1-compute-repair-20261113/uc3-ring-profile-glm-5.2/scenario-auto.json'
 if hashlib.sha256(basepath.read_bytes()).hexdigest()!='4be014d3342bed026d0d5220c325b3599e99df149619de6e3c361545a4b1ccf6':raise ValueError('Fixed Cell scenario hash mismatch')
 base=json.loads(basepath.read_text(encoding='utf-8-sig'))
 rows=source_rows
 gateway_configuration={};gateway_mapping={}
 if args.gateway_map:
  gateway_configuration=json.loads(args.gateway_map.read_text(encoding='utf-8-sig'))
  gateway_mapping=gateway_configuration['mapping']
  if not isinstance(gateway_mapping,dict) or not all(isinstance(k,str) and isinstance(v,str) for k,v in gateway_mapping.items()):raise ValueError('gateway mapping must contain string pairs')
  unknown=sorted(set(gateway_mapping.values())-set(ready.get('gateways',[])))
  if unknown:raise ValueError(f'Mapped gateway destinations absent from original Network: {unknown}')
 result['gateway_mapping']=dict(enabled=bool(args.gateway_map),path=str(args.gateway_map) if args.gateway_map else None,sha256=hashlib.sha256(args.gateway_map.read_bytes()).hexdigest() if args.gateway_map else None,configuration=gateway_configuration)
 rows=sorted([dict(r,original_gateway=r['gateway_id'],effective_gateway=gateway_mapping.get(r['gateway_id'],r['gateway_id'])) for r in rows],key=lambda r:(r['arrival_time_s'],r['request_id']))
 if not rows:raise ValueError('No arrivals in requested window')
 missing=sorted({r['effective_gateway'] for r in rows}-set(ready.get('gateways',[])))
 if missing:raise ValueError(f'Effective gateways missing from Network: {missing}')
 result['sampling']=dict(scope='all requests in declared arrival window, original arrivals and lengths, no length/gateway/turn filtering',selected_count=len(rows),trace_sha256=hashlib.sha256(trace_path.read_bytes()).hexdigest(),trace_path=str(trace_path),source_count=len(source_rows))
 result['horizon_s']=args.horizon
 progress('selection',selected_count=len(rows))
 print('ONLINE_READY',len(rows),flush=True)
 byid={r['request_id']:r for r in rows}
 if len(byid)!=len(rows):raise ValueError('Duplicate request identities in trace')
 selected=journal('selected_requests')
 for row in rows:selected.append(row)
 from uc3_session_support import RequestLifecycle
 lifecycle=RequestLifecycle()
 cells={};contexts={};planes={};hosts={};executors={};last_batch_progress=[None]
 basecfg=SimulationConfig.model_validate(base);primary=DeviceRuntimeHost(basecfg.topology(),basecfg);timeline=primary.timeline
 loads={cid:0 for cid in ready['cells']}
 result['network_pending']={}
 def retry_transfer(kind,rid,response,callback):
  if response.get('status')!='no_route':return False
  import math
  now=float(timeline.now_s);next_time=response.get('retry_at_s')
  pending=result['network_pending'].setdefault(kind+':'+rid,dict(since_s=now,attempts=0))
  pending.update(response=response,last_attempt_s=now,attempts=pending['attempts']+1)
  progress('network_wait',direction=kind,request_id=rid,sim_time_s=now,retry_at_s=next_time)
  if next_time is not None:
   next_time=float(next_time)
   if not math.isfinite(next_time) or next_time<=now:raise ValueError('Network retry must advance to a finite future boundary')
   if next_time<args.horizon:timeline.schedule(Time(next_time),0,'network:retry:'+kind,callback)
  return True
 def replace(value,cid):
  if isinstance(value,dict):return {k:replace(v,cid) for k,v in value.items()}
  if isinstance(value,list):return [replace(v,cid) for v in value]
  return cid if value=='cell' else value

 deliveries={}

 def finish_gateway(rid, state):
  if not all(key in state for key in ('completion','first','tail')):
   return
  c=state['completion']
  row=byid[rid]
  first=state['first']
  tail=state['tail']
  complete=max(first['end_s'],tail['end_s']) if tail is not None else first['end_s']
  first_s=first['end_s']
  gap=complete-first_s if tail is not None else None
  event=dict(request_id=rid,cell_id=c.cell_id,time_s=complete,arrival_time_s=row['arrival_time_s'],
             e2e_latency_s=complete-row['arrival_time_s'],gateway_first_token_s=first_s,
             gateway_ttft_s=first_s-row['arrival_time_s'],gateway_post_first_s=gap,
             gateway_tpot_s=gap/(row['output_tokens']-1) if gap is not None else None,
             compute=dataclasses.asdict(c),first_token_path=first,return_path=tail or first)
  journal('gateway_completed').append(event)
  lifecycle.mark(event['request_id'],4)
  progress('gateway_complete',request_id=rid,cell_id=c.cell_id,sim_time_s=complete,e2e_latency_s=event['e2e_latency_s'])
  del deliveries[rid]

 def first_token(output):
  if output.token_start!=0:return
  rid=output.request_id
  row=byid[rid]
  token_bytes,remainder=divmod(row['output_bytes'],row['output_tokens'])
  if token_bytes<=0 or remainder:
   raise ValueError(f'Expected fixed positive bytes per output token: {rid}')
  state=deliveries[rid]=dict(token_bytes=token_bytes)
  send_response(rid,output.cell_id,row,'first',token_bytes,state,{})

 def done(c):
  rid=c.request_id
  loads[c.cell_id]-=1
  if loads[c.cell_id]<0:raise AssertionError('Negative queued+active+inflight load')
  journal('cell_completions').append(dataclasses.asdict(c))
  lifecycle.mark(c.request_id,3)
  progress('request_compute_complete',cell_id=c.cell_id,request_id=rid,sim_time_s=float(c.completion_time_s))
  row=byid[rid]
  state=deliveries[rid]
  state['completion']=c
  remaining=row['output_bytes']-state['token_bytes']
  if remaining:
   send_response(rid,c.cell_id,row,'tail',remaining,state,{})
  else:
   state['tail']=None
   finish_gateway(rid,state)

 def send_response(rid,cid,row,part,byte_count,delivery,route):
  kind='return_'+part
  route.setdefault('requested_at_s',float(timeline.now_s))
  action='return_from_exit' if 'relay' in route else 'return'
  ret=network(dict(action=action,cell_id=cid,gateway=row['effective_gateway'],time_s=float(timeline.now_s),bytes=byte_count))
  def resume():send_response(rid,cid,row,part,byte_count,delivery,route)
  if ret.get('status')=='relay_done' and 'relay' not in route:
   relay_end=float(ret['relay_end_s'])
   if relay_end<float(timeline.now_s):raise ValueError('Relay completion precedes its start')
   route.update(relay=ret['relay'],relay_end_s=relay_end)
   result['network_pending'][kind+':'+rid]=dict(since_s=float(timeline.now_s),attempts=0,relay_state=dict(route))
   if relay_end<=args.horizon:timeline.schedule(Time(relay_end),0,kind+':at_cell_exit',resume)
   return
  if retry_transfer(kind,rid,ret,resume):return
  ret=dict(ret,**route)
  result['network_pending'].pop(kind+':'+rid,None)
  journal('returns').append(dict(request_id=rid,part=part,payload_bytes=byte_count,
                                 original_gateway=row['original_gateway'],effective_gateway=row['effective_gateway'],**ret))
  def delivered():
   delivery[part]=ret
   if part=='first':
    journal('gateway_first_tokens').append(dict(request_id=rid,cell_id=cid,time_s=float(timeline.now_s),
          gateway_ttft_s=float(timeline.now_s)-row['arrival_time_s']))
   finish_gateway(rid,delivery)
  timeline.schedule(Time(ret['end_s']),0,'gateway:'+kind,delivered)
 class Limit(Exception):pass
 def create_cell(cid):
  if cid in cells:return
  cell_started=time.perf_counter()
  members=ready['cells'][cid]
  cfg=SimulationConfig.model_validate(replace(base,cid));topo=cfg.topology();host=DeviceRuntimeHost(topo,cfg)
  host.timeline=timeline
  net=DeviceCommunicationRuntime(host,topo);c=cfg.cells[0]
  placements=tuple(RankPlacement(c.id,x.pool,x.rank,topo.devices[x.device].satellite,x.device) for x in c.placements)
  ex=RuntimeBatchExecutor(c.id,timeline,net.communication_policy,placements)
  cc=MidlayerCellConfig(root=ml,model_file=c.model,hardware_file=c.hardware,hardware_id=c.hardware_id,tensor_parallel_size=8,pipeline_parallel_size=4,expert_routing_seed=c.expert_routing_seed,compute_mode='roofline',execution_mode='accelerated',scheduler_adapter='auto',max_requests=32,max_model_len=131072,max_batched_tokens=16384)
  _,ctx,_=create_midlayer_runtime(cc,with_scheduler=False)
  ctx.runtime_inputs=dataclasses.replace(ctx.runtime_inputs,glm_prefill_attention_source='force_sparse_mqa')
  source=ctx.runtime_inputs.symbolic_forward_source
  if source!='vllm_0_30_v32_bf16_sync_explicit_allreduce':raise ValueError(f'Unexpected source {source}')
  plane=make('glm-5.2',max_batched_tokens=16384,num_kv_blocks=193904)
  from hbm_replay import verify_pool
  sizing={'hbm_capacity_bytes_per_gpu': 141000000000, 'activation_and_runtime_reserve_bytes_per_gpu': 17179869184, 'tokens_per_block': 16, 'num_kv_blocks': 193904, 'usable_kv_token_slots': 3102448, 'stages': [{'layers': [0, 18], 'ranks': 8, 'min_weight': 38198737920, 'max_weight': 38198737920, 'kv': 6888960000, 'kv_block_bytes': 344448, 'kv_budget_bytes': 85621392896, 'max_blocks': 248575}, {'layers': [18, 38], 'ranks': 8, 'min_weight': 50053739520, 'max_weight': 50053739520, 'kv': 7584000000, 'kv_block_bytes': 379200, 'kv_budget_bytes': 73766391296, 'max_blocks': 194531}, {'layers': [38, 58], 'ranks': 8, 'min_weight': 50053739520, 'max_weight': 50053739520, 'kv': 7584000000, 'kv_block_bytes': 379200, 'kv_budget_bytes': 73766391296, 'max_blocks': 194531}, {'layers': [58, 78], 'ranks': 8, 'min_weight': 50291647488, 'max_weight': 50291647488, 'kv': 7584000000, 'kv_block_bytes': 379200, 'kv_budget_bytes': 73528483328, 'max_blocks': 193904}]}
  verify_pool(plane,sizing)
  result['hbm_kv_pool']=sizing
  result.setdefault('hbm_kv_verified_cells',[]).append(cid)
  print('KV_POOL_READY',cid,sizing['num_kv_blocks'],flush=True)
  install_kv(plane);install_hash(plane)
  cell=ServingScheduler(cid,timeline,plane,ctx,done,max_model_len=131072,on_output=first_token,storage_enabled=True,batch_executor=ex)
  install(cell,net.communication_policy,ml/c.model,residual_layer_s=0.,
          parameters=Parameters(.70,1.00,force_sparse_mqa=True),reuse_intra=True)
  cell.batch_roofline_stats['batches']=Journal(cid+'.batch_predictions',write_rows=False)
  cell.template_timing_stats=cell.batch_roofline_stats
  cell.native_static_stats={}
  cell.compact_communication_stats=cell.batch_roofline_stats['intra_reuse']
  from bounded_history_replay import attach_bounded_history
  attach_bounded_history(cell,plane,out.with_suffix('.'+cid+'.contexts.sqlite'))
  import day1_history
  from uc3_session_support import CountedAudit as CompressedArchive
  day1_history.Archive=CompressedArchive
  from day1_history import attach
  history_path=Path(inspect.getfile(sys.modules['day1_history'])).resolve()
  result['loaded_dependencies']['day1_history']=dict(path=str(history_path),sha256=hashlib.sha256(history_path.read_bytes()).hexdigest())
  attach(cell,plane,out.with_suffix('.'+cid+'.kv.zlib'))
  cell.steps=Journal(cid+'.steps',write_rows=False)
  cell.load_history=Journal(cid+'.load_history',write_rows=False)

  raw=plane.plan_step
  if hasattr(plane,'complete_step'):
   complete=plane.complete_step
   def profile_complete(*a, complete=complete, **kw):
    started=time.perf_counter()
    try:return complete(*a,**kw)
    finally:result['scheduler_host_s']['complete']+=time.perf_counter()-started
   plane.complete_step=profile_complete
  def plan(now,raw=raw,cid=cid,ex=ex,host=host,cell=cell):
   host.now=now
   total_batches=sum(len(v.steps) for v in cells.values())
   if total_batches%250==0 and last_batch_progress[0]!=total_batches:
    last_batch_progress[0]=total_batches
    keys=('cold_workload_compiles','family_misses','template_evictions','resident_templates',
          'parametric_hits','native_prepare_s','warm_prepare_s','formula_s','communication_s','warm_timing_s')
    import resource
    rss_kib=None
    with open('/proc/self/status') as status:
     for line in status:
      if line.startswith('VmRSS:'):rss_kib=int(line.split()[1]);break
    progress('batch_boundary',cell_id=cid,sim_time_s=float(now),completed_batches=total_batches,
        compute_cumulative={c:{k:v.template_timing_stats.get(k,0) for k in keys} for c,v in cells.items()},
        process_rss_mib=None if rss_kib is None else rss_kib/1024,
        process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        memory_scope='online parent process; excludes separate Network RPC process')
   ex.records.clear()
   began_plan=time.perf_counter()
   step=raw(now)
   result['scheduler_host_s']['plan']+=time.perf_counter()-began_plan
   if step:journal('batches').append(dict(cell_id=cid,time_s=float(now),requests=[dict(id=r.request_id,phase=r.phase,q=r.scheduled_tokens,computed=r.computed_tokens,hit=r.scheduler_prefix_hit_tokens) for r in step.schedule.requests]))
   return step
  plane.plan_step=plan
  cells[cid]=cell;contexts[cid]=ctx;planes[cid]=plane;hosts[cid]=host;executors[cid]=ex
  result['phase_host_s'].setdefault('lazy_cell_startup',0.)
  result['phase_host_s']['lazy_cell_startup']+=time.perf_counter()-cell_started
 result['cell_mapping']=ready['cells'];result['scheduler_contract']='vllm_0_30_v32_bf16_sync_explicit_allreduce';result['initialization_wall_s']=time.perf_counter()-tic
 fixed=os.environ.get('UC3_SESSION_PINNED')=='1'
 first_turn={}
 if fixed:
  for row in rows:
   sid=row['session_id']
   if sid not in first_turn or row['turn_index']<first_turn[sid]['turn_index']:
    first_turn[sid]=row
 session_cells={}
 pending_turns={}
 selection_stats=result['session_selection']=dict(enabled=fixed,bound_sessions=0,
     candidate_rpc_attempts=0,pinned_rpc_attempts=0,pinned_route_retries=0,
     deferred_turns=0,candidate_rpc_wall_s=0.,pinned_rpc_wall_s=0.)
 def arrived(row):
  journal('arrivals').append(dict(id=row['request_id'],time_s=float(timeline.now_s)))
  sid=row['session_id']
  if fixed and sid not in session_cells and row is not first_turn[sid]:
   pending_turns.setdefault(sid,[]).append(row)
   selection_stats['deferred_turns']+=1
   return
  attempt_upload(row)
 def attempt_upload(row):
  sid=row['session_id']
  pinned=session_cells.get(sid)
  query=dict(action='upload',gateway=row['effective_gateway'],time_s=float(timeline.now_s),bytes=row['input_bytes'],policy=args.policy,loads=dict(loads))
  if pinned is not None:query['fixed_cell_id']=pinned
  kind='pinned' if pinned is not None else 'candidate'
  selection_stats[kind+'_rpc_attempts']+=1
  started=time.perf_counter()
  up=network(query)
  selection_stats[kind+'_rpc_wall_s']+=time.perf_counter()-started
  if retry_transfer('upload',row['request_id'],up,lambda:attempt_upload(row)):
   if pinned is not None:selection_stats['pinned_route_retries']+=1
   return
  if fixed and pinned is None:
   if row is not first_turn[sid]:raise AssertionError('Only the first turn may bind a Cell')
   session_cells[sid]=up['cell_id']
   selection_stats['bound_sessions']+=1
   journal('session_bindings').append(dict(session_id=sid,request_id=row['request_id'],cell_id=up['cell_id'],time_s=float(timeline.now_s)))
   for later in pending_turns.pop(sid,()):
    timeline.schedule(Time(timeline.now_s),0,'session:binding_ready',lambda later=later:attempt_upload(later))
  elif pinned is not None and up['cell_id']!=pinned:
   raise AssertionError('Pinned upload changed Cell')
  result['network_pending'].pop('upload:'+row['request_id'],None)
  loads[up['cell_id']]+=1
  journal('uploads').append(dict(request_id=row['request_id'],original_gateway=row['original_gateway'],effective_gateway=row['effective_gateway'],**up))
  lifecycle.mark(row['request_id'],1)
  def submit():
   create_cell(up['cell_id']);cell=cells[up['cell_id']]
   rid=row['request_id'];sid=row['session_id'];reason=None
   parent=cell.history_store.tips.get(sid)
   if parent is not None:
    prev=byid[parent]
    if prev['turn_index']+1!=row['turn_index'] or prev['prompt_tokens']+prev['output_tokens']!=row['context_tokens_before_turn']:
     reason='context_mismatch';sid+='|cold:'+rid;parent=None
   elif row['context_tokens_before_turn']:
    reason='history_not_resident_in_selected_cell'
   if any(k[0]==sid for k in cell.history_store.pending):
    reason='overlapping_turn';sid+='|cold-overlap:'+rid;parent=None
   journal('history_bindings').append(dict(request_id=rid,cell_id=up['cell_id'],parent=parent,session_namespace=sid,cold_reason=reason))
   cell.submit_ready_request(CellRequest(rid,timeline.now_s,row['prompt_tokens'],row['output_tokens'],0,sid,rid,parent))
   journal('submits').append(dict(request_id=row['request_id'],cell_id=up['cell_id'],time_s=float(timeline.now_s)))
   lifecycle.mark(row['request_id'],2)
  timeline.schedule(Time(up['end_s']),0,'request:upload_complete',submit)
 for row in rows:timeline.schedule(Time(row['arrival_time_s']),0,'gateway:request',lambda row=row:arrived(row))
 primary.log=Journal('timeline',write_rows=False)
 timeline.events=Journal('timeline_callbacks',write_rows=False)
 primary.end=Time(args.horizon);online_start=time.perf_counter()
 try:primary.run();result['status']='complete' if len(journal('gateway_completed'))==len(rows) else 'observation_complete_with_censoring'
 except Limit:raise AssertionError('Wall-clock truncation is forbidden')
 result['online_wall_s']=time.perf_counter()-online_start
 from bounded_history_replay import retained
 result['retained_histories']=retained(cells,planes)
 result['session_selection']['turns_pending_binding']=sum(map(len,pending_turns.values()))
 result['cells']={cid:dict(completed_steps=len(cell.steps),template_stats=dict(cell.template_timing_stats),native_stats=dict(cell.native_static_stats),communication_stats=dict(cell.compact_communication_stats),kv_records=len(planes[cid].records)) for cid,cell in cells.items()}
 for name in ('gateway_completed','uploads','submits','cell_completions'):journal(name)
 for row in lifecycle.censored(byid):
  journal('right_censored').append(row)
 result['sim_end_s']=float(timeline.now_s);result['active_cell_count']=len(cells);result['final_loads']=loads
except Exception as e:result.update(status='failed',error=repr(e),traceback=traceback.format_exc());raise
finally:
 result['wall_s']=time.perf_counter()-tic
 result['journals']={name:entry.descriptor() for name,entry in journals.items()}
 for entry in journals.values():
  if entry.file:entry.file.close()
 save();progress('run_finished',status=result['status'],error=result.get('error'))
 if rpc is not None:rpc.terminate();rpc.wait()



