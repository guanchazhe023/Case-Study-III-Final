"""Run Final's H200 TP8 × PP2 K3 replay with recorded or ASPLOS routing."""

import argparse
from contextlib import nullcontext
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

from run_session_fixed import RequestLifecycle, RPC_SELECTION, replace

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "snapshot"
ORBIT = SNAPSHOT / "data/orbitserve"
OLD_NET = SNAPSHOT / "root/pr20-network-eval-1794847439/tmp/offline-bounded-memory-20261114"
RPC = SNAPSHOT / "mnt/orbitserve-2sec/dual-uplink-2sec-20261120/rpc"
RPC_SCRIPTS = RPC / "workspace/outputs/wildchat-fast-20261114"
RECORDED = ROOT / "replay/recorded/session-fixed-driver.py"


def prepare_asp_network(run, offline, offset, horizon):
    directory = run / "rpc"
    directory.mkdir()
    if not offline.is_dir():
        raise FileNotFoundError(offline)
    (directory / "manifest.json").write_text(json.dumps(dict(
        horizon_s=horizon, horizon_guard=True, offline=str(offline), network_offset_s=offset,
        backend="asplos_128")), encoding="utf-8")
    gateway_map = directory / "gateway_identity.json"
    gateway_map.write_text('{"mapping":{}}\n', encoding="utf-8")
    return (Path(__file__).with_name("k3_asp128_routes.py"), "serve"), gateway_map


def source_rows(path, offset, cutoff, absolute):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if absolute:
                stamp = row["arrival_time_s"]
                if not offset <= stamp < offset + cutoff:
                    continue
                row.update(original_arrival_time_s=stamp, arrival_time_s=stamp - offset)
            yield row


def close_replay_cells(cells, result):
    censored = result["status"] in ("observation_complete_with_censoring", "wall_budget_reached")
    pending = [cell_id for cell_id, cell in cells.items() if censored and cell._inflight is not None]
    if pending:
        result["cells_censored_during_batch"] = sorted(pending)
    try:
        for cell_id, cell in reversed(tuple(cells.items())):
            try:
                cell.close()
            except RuntimeError as error:
                if cell_id not in pending or "cannot close vLLM Scheduler with pending steps" not in str(error):
                    raise
    except RuntimeError as error:
        result["scheduler_cleanup_error"] = str(error)
        raise


def prepare_network(run, offline, offset, horizon):
    scripts = run / "rpc/workspace/outputs/wildchat-fast-20261114"
    scripts.mkdir(parents=True)
    for name in ("bounded_roofline_network.py", "gateway-map-existing-five.json",
                 "horizon_guard.py", "install_routing_policy.py"):
        shutil.copyfile(RPC_SCRIPTS / name, scripts / name)
    vendor = scripts / "routing_vendor"
    vendor.mkdir()
    archived_solver = ORBIT / "dual-jt-day18/workspace/outputs/wildchat-fast-20261114/routing_vendor/routing.py"
    # Normalize Windows archive line endings before checking the Git blob pin.
    (vendor / "routing.py").write_bytes(archived_solver.read_bytes().replace(b"\r\n", b"\n"))
    required = ("state/index.json", "graphs/index-24h.json", "physical_state.sqlite",
                "materialized_input.json")
    if not all((offline / name).is_file() for name in required):
        raise FileNotFoundError(f"Final historical offline layout required at {offline}")
    loader = (RPC / "loader.py").read_text()
    loader = replace(loader, "'/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/state/graphs'",
                     repr(str(offline / "graphs")))
    loader = loader.replace("/data/orbitserve/", f"{ORBIT}/")
    loader_path = scripts / "frame_loader.py"
    loader_path.write_text(loader, encoding="utf-8")

    source = (RPC_SCRIPTS / "frame24_rpc.py").read_text()
    source = source.replace("/data/orbitserve/", f"{ORBIT}/")
    source = replace(source, "'/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/rpc/loader.py'",
                     repr(str(loader_path)))
    # The selected mount is already provisioned. Runtime reads the selected
    # index, graph frames and SQLite records as needed.
    source = "\n".join(line for line in source.split("\n") if not line.startswith("if (base/"))
    begin = source.index("expected=json.loads")
    end = source.index("tic=time.perf_counter()", begin)
    source = source[:begin] + source[end:]
    source = replace(source, "verified_files=required", "indexed_offline_files=required")
    begin = source.index("   gp=net.position(q['gateway'],t)")
    end = source.index("\n   errors=[]", begin)
    source = source[:begin] + RPC_SELECTION + source[end:]
    source = replace(source, "  if q['action']=='upload':", """  if q['action']=='preview_upload':
   previews=[]
   for cid,members in sorted(cells.items()):
    try:
     end,hops=transfer(q['gateway'],members[0],t,size)
    except (NetworkUnavailable,ObservationHorizonReached):
     continue
    previews.append(dict(cell_id=cid,members=members,start_s=t,end_s=end,hops=hops,
                         selection_policy='state_aware'))
   if not previews:raise NetworkUnavailable('No reachable Cell')
   out=dict(candidates=previews)
  elif q['action']=='upload':""")
    source = replace(source, "cells[c][3],cells[c][0]", "cells[c][1],cells[c][0]")
    source = replace(source, "route_index_end=idx['end']", "route_index_end=min(horizon,idx['end'])")
    source = replace(source, "for t in (offset,offset+60,horizon):",
                     "for t in (max(offset, float(net.link_at(e['link_id'], offset)['ready_s'])),\n"
                     "            __import__('math').nextafter(horizon, offset)):")
    script = scripts / "frame24_rpc.py"
    script.write_text(source, encoding="utf-8")
    (run / "rpc/manifest.json").write_text(json.dumps(dict(
        horizon_s=horizon, horizon_guard=True, offline=str(offline), network_offset_s=offset,
    )), encoding="utf-8")
    return (script,), scripts / "gateway-map-existing-five.json"


CELL_SETUP = """  prebuilt=prepared_cells.pop(cid,None)
  if prebuilt is None:
   cell,host,net,ex=build_cell(cid)
  else:
   cell,host,net,ex=prebuilt
  ctx=cell.execution
  plane=cell.backend
  cell.steps=Journal(cid+'.steps',write_rows=False)
  cell.load_history=Journal(cid+'.load_history',write_rows=False)
  if count_only_observation is not None:count_only_observation(cell)
  ex.records=Journal(cid+'.batch_timing')
  cell.template_timing_stats={}
"""

FINAL_STATS = """ result['cells']={cid:dict(completed_steps=len(cell.steps),
     batch_cache=executors[cid].cached_batch.cache_info()._asdict(),
     decode_quote_hits=executors[cid].decode_quote_hits,
     communication_cache_hits=executors[cid].communication_hits,
     estimator_wall_s=executors[cid].estimator_wall_s,
     native_capacity=planes[cid].runtime_info) for cid,cell in cells.items()}
"""


def execute(args, network_command, gateway_map):
    # Reuse Final's arrival, session binding, request lifecycle, timeline,
    # journal and return code from the pinned archived driver.
    from astermind.common.bootstrap import activate
    upstream = activate(args.upstream)
    from astermind.builder.config import SimulationConfig
    from astermind.engine.cell_events import CellRequest
    from astermind.engine.clock import Time
    from astermind.engine.network_host import DeviceRuntimeHost
    from k3_cell import final_cell
    from k3_startup import make_serving_cell, warm_cells
    from k3_policy import Candidate, PredictedSoc, has_pending_session, local_prefix, select_cell
    policy = None
    if args.cached_selection and args.strategy == "state_aware":
        from k3_policy import SelectionPolicy

        policy = SelectionPolicy(args.score_weights, args.min_soc)

    def score_candidates(candidates, prompt_tokens):
        if policy is not None:
            return policy.select(candidates, prompt_tokens, audit=not args.light_output)
        selected, scores = select_cell(candidates, prompt_tokens, args.score_weights, args.min_soc)
        return selected, len(scores) if args.light_output else scores
    count_only_observation = None
    if args.count_only_observation:
        from k3_serving_observation import install_count_only_observation

        count_only_observation = install_count_only_observation
    schedule_paged = trace_index = None
    if args.paged_arrivals or args.indexed_arrivals:
        from k3_day_arrivals import IndexedArrivalTrace, schedule_arrivals

        schedule_paged = schedule_arrivals
        trace_index = IndexedArrivalTrace if args.indexed_arrivals else None
    history_factory = None
    if args.compact_history:
        from k3_symbolic_history import CompactSessionHistory

        history_factory = CompactSessionHistory
    forecast = PredictedSoc(args.soc_forecast) if args.soc_forecast else None
    energy_runtime = None
    if args.energy_profile:
        from k3_energy import EnergyLedger
        from k3_energy_runtime import K3EnergyRuntime

        ledger = EnergyLedger.from_file(args.energy_profile, coverage_start_s=args.offset,
                                        coverage_end_s=args.offset + args.horizon)
        energy_runtime = K3EnergyRuntime(ledger, args.offset)
    members = options = pp_links = None
    if args.asp_deployment:
        from k3_asp128_deployment import load_deployment

        members, options, pp_links = load_deployment(args.asp_deployment, args.compute_physical,
                                                       args.pp_distance_km)
        if energy_runtime is not None and energy_runtime.ledger.cells != members:
            raise ValueError("energy profile and ASPLOS Cell membership differ")

    base = final_cell()[0].model_dump(mode="json")
    source = RECORDED.read_text(encoding="utf-8")
    source = replace(source, "out=result_dir/f'ten-roofline-day-{args.label}.json'",
                     "out=result_dir/((('asplos128-' if expected_members is not None else 'ten-roofline-day-')+args.label)+'.json')")
    source = replace(source, "args.network_offset!=0 or args.horizon not in (300.,7200.,86400.)",
                     "not 0 <= args.network_offset < 86400 or (expected_members is None and args.network_offset + args.horizon > 86400)")
    begin = source.index(" rpc_env['PYTHONPATH']")
    end = source.index(" ready_line=rpc.stdout.readline()", begin)
    source = source[:begin] + """ if expected_members is None:rpc_env['PYTHONPATH']=str(old_net)
 rpc_env['ASTER_OFFLINE']=str(offline)
 rpc=subprocess.Popen([sys.executable,*network_command],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,env=rpc_env)
""" + source[end:]
    source = replace(source, " source_rows=[json.loads(x) for x in trace_path.read_text().splitlines()]",
                     """ if trace_index is not None:
  mapping=json.loads(args.gateway_map.read_text(encoding='utf-8-sig'))['mapping']
  indexed_trace=trace_index(trace_path,offset=args.network_offset,cutoff=args.arrival_cutoff,
                           absolute=absolute_trace,gateway_mapping=mapping)
  source_rows=indexed_trace
 else:
  source_rows=list(read_source_rows(trace_path,args.network_offset,args.arrival_cutoff,absolute_trace))""")
    source = replace(source, " if not source_rows or any(not 0<=r['arrival_time_s']",
                     " if indexed_trace is None and (not source_rows or any(not 0<=r['arrival_time_s']")
    source = replace(source, " for r in source_rows):raise ValueError('Expected the original or rebased window, with matching absolute arrivals')",
                     " for r in source_rows)):raise ValueError('Expected the original or rebased window, with matching absolute arrivals')")
    source = replace(source,
        " rows=sorted([dict(r,original_gateway=r['gateway_id'],effective_gateway=gateway_mapping.get(r['gateway_id'],r['gateway_id'])) for r in rows],key=lambda r:(r['arrival_time_s'],r['request_id']))",
        """ if indexed_trace is None:
  for request in rows:
   gateway=request['gateway_id']
   request.update(original_gateway=gateway,effective_gateway=gateway_mapping.get(gateway,gateway))
  rows.sort(key=lambda r:(r['arrival_time_s'],r['request_id']))""")
    source = replace(source, " missing=sorted({r['effective_gateway'] for r in rows}-set(ready.get('gateways',[])))",
                     """ gateways=indexed_trace.effective_gateways if indexed_trace is not None else {r['effective_gateway'] for r in rows}
 missing=sorted(gateways-set(ready.get('gateways',[])))""")
    source = replace(source, " byid={r['request_id']:r for r in rows}",
                     " byid=indexed_trace.byid if indexed_trace is not None else {r['request_id']:r for r in rows}")
    source = replace(source, " for row in rows:selected.append(row)",
                     """ if selected.file is None:selected.count=len(rows)
 else:
  for row in rows:selected.append(row)""")
    source = replace(source, " for row in rows:timeline.schedule(Time(row['arrival_time_s']),0,'gateway:request',lambda row=row:arrived(row))",
                     """ if schedule_paged is None:
  for row in rows:timeline.schedule(Time(row['arrival_time_s']),0,'gateway:request',lambda row=row:arrived(row))
 else:schedule_paged(timeline,rows,arrived)""")
    source = replace(source, " def arrived(row):\n  journal('arrivals').append(dict(id=row['request_id'],time_s=float(timeline.now_s)))",
                     """ def arrived(row):
  journal('arrivals').append(dict(id=row['request_id'],time_s=float(timeline.now_s)))
  if reject_oversize and row['prompt_tokens']+row['output_tokens']>scheduler_options['max_model_len']:
   rejected_input.add(row['request_id'])
   journal('input_rejected').append(dict(request_id=row['request_id'],reason='context_over_limit',
       input_tokens=row['prompt_tokens'], output_tokens=row['output_tokens']))
   return""")
    source = replace(source, "  journal('right_censored').append(row)",
                     "  if row['request_id'] not in rejected_input:journal('right_censored').append(row)")
    if args.host_time_budget_s is not None:
        source = replace(source, " def arrived(row):\n  journal('arrivals')",
                         " def arrived(row):\n  observed_arrivals.add(row['request_id'])\n  journal('arrivals')")
        source = replace(source, " def network(q):\n  started=time.perf_counter()",
                         " def network(q):\n  started=time.perf_counter()\n  if started>=host_deadline:raise Limit()")
        source = replace(source, "   began_plan=time.perf_counter()",
                         "   began_plan=time.perf_counter()\n   if began_plan>=host_deadline:raise Limit()")
        source = replace(source, " except Limit:raise AssertionError('Wall-clock truncation is forbidden')",
                         " except Limit:result['status']='wall_budget_reached'")
        source = replace(source, " for row in lifecycle.censored(byid):", """ result['unobserved_arrivals']=len(rows)-len(observed_arrivals)
 for row in lifecycle.censored(observed_arrivals):""")
    source = replace(source, "trace_sha256=hashlib.sha256(trace_path.read_bytes()).hexdigest()",
                     "trace_sha256=indexed_trace.trace_sha256 if indexed_trace is not None else trace_hash(trace_path)")
    source = replace(source, " assert len(ready['cells'])==10 and all(len(v)==4 for v in ready['cells'].values());result['network']=ready",
                     """ if expected_members is None:
  if len(ready['cells'])!=10 or any(len(v)!=4 for v in ready['cells'].values()):
   raise ValueError('archived Final route deployment differs')
 elif {cid:tuple(sats) for cid,sats in ready['cells'].items()} != expected_members:
  raise ValueError('ASPLOS offline route cells or ordered TP/PP members differ from the deployment')
 if energy_runtime is not None and parse_utc(ready['epoch_utc']) != parse_utc(energy_runtime.ledger.epoch_utc):
  raise ValueError('energy profile and ASPLOS routing epoch differ')
 result['network']=ready""")
    begin = source.index(" from control_new import")
    end = source.index(" rows=source_rows", begin)
    source = source[:begin] + source[end:]
    begin = source.index("  members=ready['cells'][cid]")
    end = source.index("  raw=plane.plan_step", begin)
    source = source[:begin] + CELL_SETUP + source[end:]
    source = replace(source, " def create_cell(cid):", """ def build_cell(cid,owner=None):
  serving=make_serving_cell(upstream,reuse,cid,timeline,quote_registry,done,
                           on_output=first_token,owner=owner,scheduler_options=scheduler_options,
                           pp_link=pp_links[cid] if pp_links is not None else None)
  serving[3].energy_runtime=energy_runtime
  if history_factory is not None:serving[0].history_store=history_factory()
  return serving
 def create_cell(cid):""")
    source = replace(source, "   ex.records.clear()\n", "")
    source = replace(source, "choices=['nearest','min_load','round_robin']",
                     "choices=['nearest','min_load','round_robin','state_aware']")
    source = replace(source, """  for key in ('start_s','end_s','relay_end_s','retry_at_s'):
   if response.get(key) is not None:
    response['absolute_'+key]=response[key];response[key]-=args.network_offset""",
                     """  for route in response.get('candidates',[response]):
   for key in ('start_s','end_s','relay_end_s','retry_at_s'):
    if route.get(key) is not None:
     route['absolute_'+key]=route[key];route[key]-=args.network_offset""")
    source = replace(source, "  up=network(query)", """  reservations={}
  if args.policy=='state_aware':
   query['action']='preview_upload'
   if expected_members is not None and energy_runtime is None:query['summary_only']=True
   up=network(query)
   if 'candidates' in up:
    candidates={}
    for route in up['candidates']:
     cid=route['cell_id']
     prefix=local_prefix(cells[cid],row,byid)
     concurrency=cells[cid].backend.config.max_requests
     soc=None
     if energy_runtime is not None:
      soc,reservations[cid]=energy_runtime.preview(cid,row,route,now_s=query['time_s'],
        prefix_tokens=prefix,concurrency=concurrency,batch_tokens=scheduler_options['max_batched_tokens'],
        executor=executors[cid])
     elif forecast is not None:
      soc=forecast.lookup(row['request_id'],cid,args.network_offset+query['time_s'])
     candidates[cid]=Candidate(
       cid, route['absolute_end_s']-route['absolute_start_s'], loads[cid],concurrency,soc,prefix,
     )
    winner,scores=score_candidates(candidates.values(),row['prompt_tokens'])
    journal('selection_scores').append(dict(request_id=row['request_id'],time_s=query['time_s'],
                                             candidates=scores,selected_cell=winner,
                                             rejected_soc=[c.cell_id for c in candidates.values() if soc_limit is not None and c.min_soc<=soc_limit]))
    if winner is None:
     journal('selection_rejected').append(dict(request_id=row['request_id'],reason='predicted_soc_below_threshold'))
     return
    up=next(route for route in up['candidates'] if route['cell_id']==winner)
    if 'hops' not in up:
     up=network(dict(query,action='upload',fixed_cell_id=winner))
  else:
   up=network(query)""")
    source = replace(source, "  loads[up['cell_id']]+=1", """  if energy_runtime is not None:
   if args.policy=='state_aware':
    energy_runtime.accept(up['cell_id'],row['request_id'],reservations[up['cell_id']],query['time_s'],up)
   else:
    energy_runtime.transmit(query['time_s'],up)
  loads[up['cell_id']]+=1""")
    source = replace(source, "  loads[c.cell_id]-=1", """  if energy_runtime is not None:energy_runtime.complete(c.cell_id,rid)
  loads[c.cell_id]-=1""")
    source = replace(source, "  ret=dict(ret,**route)", """  ret=dict(ret,**route)
  if energy_runtime is not None:energy_runtime.transmit(float(timeline.now_s),ret)""")
    source = replace(source, "result['active_cell_count']=len(cells);result['final_loads']=loads",
                     "result['active_cell_count']=len(cells);result['final_loads']=loads\n if energy_runtime is not None:result['energy']=energy_runtime.result(result['sim_end_s'])")
    source = replace(source, "hit=r.scheduler_prefix_hit_tokens)",
                     "hit=r.scheduler_prefix_hit_tokens+r.content_prefix_hit_tokens)")
    if args.light_output:
        source = replace(source, "  self.file=gzip.open(self.path,'xt',encoding='utf-8',compresslevel=1) if write_rows else None",
                         "  self.file=gzip.open(self.path,'xt',encoding='utf-8',compresslevel=1) if write_rows and name in row_journals else None")
        source = replace(source, "  if self.file:self.file.write(json.dumps(row,default=str)+'\\n')",
                         "  if self.file:self.file.write(json.dumps({k:v for k,v in row.items() if k not in ('first_token_path','return_path','compute')},default=str)+'\\n')")
        source = replace(source, " with progress_path.open('a') as fp:",
                         " if event in ('gateway_complete','request_compute_complete','network_wait'):return\n with progress_path.open('a') as fp:")
        source = replace(source, "   total_batches=sum(len(v.steps) for v in cells.values())",
                         "   total_batches=journal('batches').count")
        source = replace(source, "  journal('cell_completions').append(dataclasses.asdict(c))",
                         "  journal('cell_completions').count+=1")
        source = replace(source, "total_batches%250==0", "total_batches%2000==0")
        source = replace(source, "    keys=('cold_workload_compiles','family_misses','template_evictions','resident_templates',\n"
                                 "          'parametric_hits','native_prepare_s','warm_prepare_s','formula_s','communication_s','warm_timing_s')\n", "")
        source = replace(source, "        compute_cumulative={c:{k:v.template_timing_stats.get(k,0) for k in keys} for c,v in cells.items()},",
                         "        token_cumulative=dict(metrics),")
        source = replace(source, "    progress('batch_boundary',cell_id=cid,sim_time_s=float(now),completed_batches=total_batches,",
                         "    progress('batch_boundary',cell_id=cid,sim_time_s=float(now),completed_batches=total_batches,\n        completed_requests=journal('gateway_completed').count,")
        source = replace(source,
            "   if step:journal('batches').append(dict(cell_id=cid,time_s=float(now),requests=[dict(id=r.request_id,phase=r.phase,q=r.scheduled_tokens,computed=r.computed_tokens,hit=r.scheduler_prefix_hit_tokens+r.content_prefix_hit_tokens) for r in step.schedule.requests]))",
            """   if step:
    rows=step.schedule.requests
    journal('batches').count+=1
    prefill=decode=prefix_hits=rows_with_hit=0
    for row in rows:
     if row.phase=='prefill':
      hit=row.scheduler_prefix_hit_tokens+row.content_prefix_hit_tokens
      prefill+=row.scheduled_tokens
      prefix_hits+=hit
      rows_with_hit+=hit>0
     elif row.phase=='decode':
      decode+=row.scheduled_tokens
    metrics['prefill_tokens']+=prefill
    metrics['decode_tokens']+=decode
    metrics['prefix_hit_tokens']+=prefix_hits
    metrics['prefill_rows_with_hit']+=rows_with_hit""")
    source = replace(source, " from uc3_session_support import RequestLifecycle\n", "")
    begin = source.index(" result['cell_mapping']=ready['cells']")
    end = source.index(" fixed=os.environ", begin)
    source = source[:begin] + """ result['cell_mapping']={cid:members[:2] for cid,members in ready['cells'].items()}
 result['scheduler_contract']='vllm_0_30_k3_native_kda_mla'
 prepared_cells={}
 used_cells=set()
 if startup_workers:
  prepared_cells,result['cell_startup']=warm_cells(Path(os.environ['DAY_DIR']),ready['cells'],build_cell,workers=startup_workers,shared=shared_scheduler)
  for cid in sorted(prepared_cells):
   create_cell(cid)
  result['phase_host_s']['lazy_cell_startup']=0.
 result['initialization_wall_s']=time.perf_counter()-tic
""" + source[end:]
    source = replace(source, "cell.submit_ready_request(CellRequest(rid,timeline.now_s,", "cell.submit_ready_request(CellRequest(rid,float(timeline.now_s),")
    source = replace(source, "if any(k[0]==sid for k in cell.history_store.pending):",
                     "if has_pending_session(cell.history_store,sid):")
    source = replace(source, "   create_cell(up['cell_id']);cell=cells[up['cell_id']]",
                     "   create_cell(up['cell_id']);cell=cells[up['cell_id']];used_cells.add(up['cell_id'])")
    source = replace(source, "result['active_cell_count']=len(cells)",
                     "result['active_cell_count']=len(used_cells)")
    begin = source.index(" from bounded_history_replay import retained")
    end = source.index(" for name in ('gateway_completed'", begin)
    source = source[:begin] + FINAL_STATS + source[end:]
    source = replace(source, " save();progress('run_finished',status=result['status'],error=result.get('error'))\n if rpc is not None:rpc.terminate();rpc.wait()",
                     " try:\n  close_cells(globals().get('cells',{}),result)\n finally:\n"
                     "  if indexed_trace is not None:indexed_trace.close()\n"
                     "  save();progress('run_finished',status=result['status'],error=result.get('error'))\n"
                     "  if rpc is not None:rpc.terminate();rpc.wait()")
    begin = source.index("result['compute_contract']=dict(")
    end = source.index("save();rpc=None", begin)
    source = source[:begin] + """result['mode']='Final K3 H200 TP8 x PP2'
result['compute_contract']=dict(source='vllm_0_30_k3_mxfp4_sync', prediction='K3 grouped Roofline + AttnRes',
                                estimator_reuse=reuse, link_contention=False)
result['source_transform_manifest']=TRANSFORM_MANIFEST
result['scheduler_host_s']={'plan':0.,'complete':0.}
result['phase_host_s']={}
result['response_contract']='first token immediately, remaining tokens after decode'
if score_weights is not None:result['score_contract']=dict(weights=score_weights,min_soc=soc_limit,forecast=energy_runtime.ledger.provenance if energy_runtime else forecast.provenance if forecast else None,tie_break='forwarding_then_cell_id')
if expected_members is not None:result['asp_deployment']=dict(cell_count=len(expected_members),scheduler=scheduler_options,pp_links=pp_links)
result['journal_mode']='metrics' if light_output else 'full'
result['history_storage']='symbolic_token_spans' if history_factory else 'original_token_tuples'
result['serving_observation']='counts' if count_only_observation else 'stock'
result['arrival_storage']='indexed' if trace_index else 'paged_queue' if schedule_paged else 'eager'
indexed_trace=None
rejected_input=set()
if host_deadline is not None:
 observed_arrivals=set()
 result['host_time_budget_s']=budget_s
if light_output:metrics=result['batch_metrics']=dict(prefill_tokens=0,decode_tokens=0,prefix_hit_tokens=0,prefill_rows_with_hit=0)
""" + source[end:]
    generated = args.output / "k3-driver.py"
    generated.write_text(source, encoding="utf-8")
    os.environ.update(DAY_DIR=str(args.output), UC3_SESSION_PINNED=str(int(args.strategy == "session")))
    sys.argv = [str(generated), "--network-offset", str(args.offset), "--horizon", str(args.horizon),
                "--arrival-cutoff", str(args.cutoff), "--trace", str(args.trace.resolve()),
                "--gateway-map", str(gateway_map), "--label", f"k3-{args.strategy}",
                "--policy", "nearest" if args.strategy == "session" else args.strategy]
    driver_globals = dict(
        __file__=str(generated), OUT=args.output, RPC_ROOT=args.output / "rpc", ROOT=ROOT,
        SOURCE=RECORDED, TRANSFORM_MANIFEST=dict(
            archived_driver_sha256=hashlib.sha256(RECORDED.read_bytes()).hexdigest(),
            generated_driver_sha256=hashlib.sha256(generated.read_bytes()).hexdigest(),
        ),
        base=base, upstream=upstream, reuse=args.reuse, network_command=tuple(map(str,network_command)), quote_registry={},
        offline=args.offline, old_net=OLD_NET, RequestLifecycle=RequestLifecycle,
        read_source_rows=source_rows, absolute_trace=args.absolute_trace,
        trace_hash=file_hash, expected_members=members, scheduler_options=options, pp_links=pp_links,
        make_serving_cell=make_serving_cell, CellRequest=CellRequest, Time=Time,
        startup_workers=args.startup_workers, shared_scheduler=args.shared_scheduler, warm_cells=warm_cells,
        forecast=forecast, score_weights=args.score_weights, soc_limit=args.min_soc,
        energy_runtime=energy_runtime,
        parse_utc=datetime.fromisoformat,
        close_cells=close_replay_cells,
        history_factory=history_factory,
        count_only_observation=count_only_observation,
        schedule_paged=schedule_paged, trace_index=trace_index,
        reject_oversize=args.reject_oversize, budget_s=args.host_time_budget_s,
        host_deadline=(perf_counter()+args.host_time_budget_s if args.host_time_budget_s else None),
        light_output=args.light_output, row_journals={'gateway_completed','right_censored','history_bindings','input_rejected'},
        Candidate=Candidate, local_prefix=local_prefix, has_pending_session=has_pending_session,
        score_candidates=score_candidates,
        SimulationConfig=SimulationConfig, DeviceRuntimeHost=DeviceRuntimeHost,
    )
    profile_cache = nullcontext()
    if args.cached_hardware_profile:
        from k3_hardware_profile import cached_h200_profile

        profile_cache = cached_h200_profile(upstream)
    with profile_cache:
        exec(compile(source, str(generated), "exec"), driver_globals)


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--offline", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True, help="Final JSONL arrival trace")
    parser.add_argument("--absolute-trace", action="store_true", help="slice absolute arrivals and rebase to the window")
    parser.add_argument("--reject-oversize", action="store_true", help="record and reject requests beyond the declared 128-Cell context at arrival")
    parser.add_argument("--host-time-budget-s", type=float, help="write a censored final observation when this wall-clock budget is exhausted")
    parser.add_argument("--asp-deployment", type=Path, help="128-Cell ASPLOS scenario")
    parser.add_argument("--compute-physical", type=Path, help="physical membership and PP link declaration")
    parser.add_argument("--pp-distance-km", type=float, default=5., help="nominal in-formation distance for the fixed PP model")
    parser.add_argument("--light-output", action="store_true", help="retain request latency and aggregate counts without full network and batch journals")
    parser.add_argument("--count-only-observation", action="store_true", help="skip materializing discarded step and load observations")
    parser.add_argument("--cached-selection", action="store_true", help="reuse validated policy inputs and avoid discarded candidate audit rows")
    parser.add_argument("--cached-hardware-profile", action="store_true", help="read the fixed H200 profile once for all K3 Cells")
    parser.add_argument("--paged-arrivals", action="store_true", help="keep one pending arrival event in the hosted heap")
    parser.add_argument("--indexed-arrivals", action="store_true", help="decode request bodies on demand using a compact arrival index")
    parser.add_argument("--offset", type=float, required=True, help="Absolute offline observation start")
    parser.add_argument("--horizon", type=float, required=True, help="Relative observation end including drain")
    parser.add_argument("--cutoff", type=float, required=True, help="Relative arrival cutoff")
    parser.add_argument("--reuse", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--startup-workers", type=int, default=4,
                        help="prewarm before replay, or 0 for the archived lazy startup")
    parser.add_argument("--shared-scheduler", action="store_true",
                        help="reuse a single CPU worker with independent native Scheduler state per Cell")
    parser.add_argument("--compact-history", action="store_true",
                        help="store the exact session identities as compact symbolic spans")
    parser.add_argument("--strategy", choices=("session", "nearest", "state_aware"), default="session")
    parser.add_argument("--soc-forecast", type=Path, help="prospective minimum SOC per decision/candidate")
    parser.add_argument("--energy-profile", type=Path, help="causal solar, battery and energy-demand inputs")
    parser.add_argument("--score-weights", type=json.loads)
    parser.add_argument("--min-soc", type=float)
    args = parser.parse_args()
    if args.strategy == "state_aware" and (not args.startup_workers or not isinstance(args.score_weights, dict)):
        parser.error("state_aware requires prewarmed Cells and --score-weights")
    if args.energy_profile and (not args.asp_deployment or args.soc_forecast):
        parser.error("--energy-profile requires the ASPLOS deployment and replaces --soc-forecast")
    if args.strategy == "state_aware" and bool(args.soc_forecast or args.energy_profile) != (args.min_soc is not None):
        parser.error("supply --min-soc together with --soc-forecast or --energy-profile")
    if args.score_weights and args.score_weights.get("energy") and not (args.soc_forecast or args.energy_profile):
        parser.error("positive energy weight requires an energy profile or SOC forecast")
    if bool(args.asp_deployment) != bool(args.compute_physical):
        parser.error("supply --asp-deployment and --compute-physical together")
    if args.indexed_arrivals and args.strategy == "session":
        parser.error("the session-fixed policy uses eager row identity")
    if args.reject_oversize and not args.asp_deployment:
        parser.error("--reject-oversize requires the ASPLOS context declaration")
    if args.host_time_budget_s is not None and not args.host_time_budget_s > 0:
        parser.error("--host-time-budget-s must be positive")
    if args.shared_scheduler and not args.startup_workers:
        parser.error("--shared-scheduler requires prewarming")
    if args.compact_history and (not args.shared_scheduler or os.environ.get("ORBITServe_K3_INCREMENTAL_HASH") != "1"):
        parser.error("--compact-history requires the shared worker with incremental K3 hashing")
    if args.startup_workers < 0:
        parser.error("--startup-workers must be nonnegative")
    args.output = args.output.resolve()
    args.offline = args.offline.resolve()
    if not (0 < args.cutoff <= args.horizon and 0 <= args.offset < 86400
            and args.offset + args.cutoff <= 86400
            and (args.asp_deployment or args.offset + args.horizon <= 86400)):
        parser.error("require a valid arrival window and an observation covered by the selected network")
    args.output.mkdir(parents=True)
    prepare = prepare_asp_network if args.asp_deployment else prepare_network
    command, gateway_map = prepare(args.output, args.offline, args.offset, args.horizon)
    execute(args, command, gateway_map)


if __name__ == "__main__":
    main()
