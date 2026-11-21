"""Overlay for the server's frozen User Case III runner."""

import ast
import os
import sys
from pathlib import Path


BASE = Path("/data/orbitserve/glm-jt-e2e-PwepEZ/legacy-sparse-2x-r1/reference")
TRIAL = BASE / "mean-expert-trial"
sys.path.insert(0, str(TRIAL))
import run_glm_jt_e2e as runner


original_transform = runner.transform
SMOKE = os.environ.get("ASTER_STAGED_SMOKE") == "1"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected unique runner section: {old}")
    return source.replace(old, new, 1)


def transform(source, variant, window, static_comm=False):
    if variant != "legacy":
        raise ValueError("The staged return experiment uses the legacy predictor")
    source = original_transform(source, variant, window, static_comm)
    source = replace_once(
        source, "Parameters(.70,.75,force_sparse_mqa=True)",
        "Parameters(.70,1.00,force_sparse_mqa=True)",
    )
    source = replace_once(
        source, "result['structure_cache']=",
        "result['compute_contract'].update(hbm_efficiency=1.0, tensor_efficiency=0.70)\n"
        "result['response_contract']='first token immediately, remaining tokens after decode'\n"
        "result['structure_cache']=",
    )
    if SMOKE:
        source = replace_once(source, " rows=source_rows\n", """
 rows=source_rows[:12]
 sample=dict(rows[0])
 assert sample['turn_index']==0
 sample.update(request_id=sample['request_id']+'-smoke-single',
               session_id=sample['session_id']+'-smoke-single', output_tokens=1,
               output_bytes=sample['output_bytes']//sample['output_tokens'])
 rows.append(sample)
""")
        source = replace_once(source, "primary.end=Time(args.horizon)", "primary.end=Time(300)")
    start = source.index(" def done(c):\n")
    end = source.index(" class Limit(Exception):", start)
    source = source[:start] + STAGED_RETURN + source[end:]
    source = replace_once(
        source, "storage_enabled=True,batch_executor=ex)",
        "on_output=first_token,storage_enabled=True,batch_executor=ex)",
    )
    ast.parse(source)
    return source


STAGED_RETURN = """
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
"""


if __name__ == "__main__":
    runner.transform = transform
    runner.main()
