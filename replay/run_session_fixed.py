"""Run the archived 4.62 TB/s replay with a choice of Cell policies."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OLD = Path('/mnt/orbitserve-2sec/dual-uplink-2sec-20261120')
HISTORICAL_OUTPUT = OLD / 'hbm462-2x/nearest/nearest'
HISTORICAL_DRIVER = OLD / 'hbm462-2x/nearest/legacy-busy-generated.py'
RECEIPT = HISTORICAL_OUTPUT / 'ten-roofline-day-jt-busy-legacy.json'
SOURCE_ROOT = Path('/data/orbitserve')
REFERENCE = SOURCE_ROOT / 'glm-jt-e2e-PwepEZ/legacy-sparse-2x-r1/reference'
FAST = SOURCE_ROOT / 'dual-jt-day18/workspace/outputs/wildchat-fast-20261114/fast'
WORKSPACE = Path('/root/astermind-roofline70-20261114')


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Expected exactly one instance of {old}')
    return source.replace(old, new, 1)


RPC_SELECTION = """   pinned=q.get('fixed_cell_id')
   if q.get('policy')=='round_robin':
    distance={}
    targets=rr_cells[rr_cursor:]+rr_cells[:rr_cursor]
   elif pinned is not None:
    distance={}
    if pinned not in cells:raise ValueError('Unknown session-bound Cell '+pinned)
    targets=[pinned]
   else:
    gp=net.position(q['gateway'],t)
    distance={c:sum((a-b)**2 for a,b in zip(gp,net.position(cells[c][0],t))) for c in cells}
    if q.get('policy','nearest')=='nearest':targets=sorted(cells,key=lambda c:(distance[c],c))
    elif q['policy']=='min_load':targets=sorted(cells,key=lambda c:(q['loads'][c],distance[c],c))
    else:raise ValueError('Unknown Cell selection policy')"""

ARRIVAL = """ fixed=os.environ.get('UC3_SESSION_PINNED')=='1'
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
  result['network_pending'].pop('upload:'+row['request_id'],None)"""


class CountedAudit:
    """Count archived audit rows without keeping their payloads on this disk."""

    def __init__(self, path):
        self.count = 0

    def append(self, row):
        self.count += 1

    def __len__(self):
        return self.count

    def __iter__(self):
        raise RuntimeError('Detailed KV audit is unavailable with counted audit')


class RequestLifecycle:
    """Record the furthest completed phase used by end-of-window censoring."""

    stages = ('upload', 'upload_inflight', 'compute', 'return')
    delivered = len(stages)

    def __init__(self):
        self.phase = {}

    def mark(self, request_id, phase):
        self.phase[request_id] = max(phase, self.phase.get(request_id, 0))

    def censored(self, request_ids):
        pending = (request_id for request_id in request_ids
                   if self.phase.get(request_id, 0) < self.delivered)
        for request_id in sorted(pending):
            yield dict(request_id=request_id, phase=self.stages[self.phase.get(request_id, 0)])


def incremental_censoring(source):
    source = replace(source, ' cells={};contexts={};',
                     ' from uc3_session_support import RequestLifecycle\n'
                     ' lifecycle=RequestLifecycle()\n'
                     ' cells={};contexts={};')
    for journal, request_id, phase in (
        ('uploads', "row['request_id']", 1),
        ('submits', "row['request_id']", 2),
        ('cell_completions', 'c.request_id', 3),
        ('gateway_completed', "event['request_id']", RequestLifecycle.delivered),
    ):
        original = next(line for line in source.splitlines()
                        if line.lstrip().startswith(f"journal('{journal}').append("))
        prefix = original[:len(original) - len(original.lstrip())]
        source = replace(source, original, original + f'\n{prefix}lifecycle.mark({request_id},{phase})')

    start = source.index(' def ids(name,key):')
    end = source.index(" result['sim_end_s']", start)
    return source[:start] + (
        " for name in ('gateway_completed','uploads','submits','cell_completions'):journal(name)\n"
        ' for row in lifecycle.censored(byid):\n'
        "  journal('right_censored').append(row)\n"
    ) + source[end:]


def prepare(output, horizon, cutoff, trace_override=None):
    output.mkdir(parents=True)
    receipt = json.loads(RECEIPT.read_text())
    for item in receipt['loaded_dependencies'].values():
        path = Path(item['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f'Archived runtime dependency mismatch: {path}')
    generated = HISTORICAL_DRIVER.read_text()
    digest = hashlib.sha256(generated.encode()).hexdigest()
    if digest != receipt['source_transform_manifest']['transformed_sha256']:
        raise ValueError('Historical generated driver differs from the completed run')

    rpc = output / 'rpc'
    scripts = rpc / 'workspace/outputs/wildchat-fast-20261114'
    scripts.mkdir(parents=True)
    original_rpc = OLD / 'rpc/workspace/outputs/wildchat-fast-20261114'
    for item in original_rpc.iterdir():
        if item.name not in {'fast', 'frame24_rpc.py'}:
            (scripts / item.name).symlink_to(item)
    source = (original_rpc / 'frame24_rpc.py').read_text()
    begin = source.index("   gp=net.position(q['gateway'],t)")
    end = source.index('\n   errors=[]', begin)
    source = source[:begin] + RPC_SELECTION + source[end:]
    source = replace(source, 'for line in sys.stdin:',
                     'rr_cells=tuple(sorted(cells))\nrr_cursor=0\n'
                     'retry_boundaries=tuple(sorted(set(net.frame_times)|set(net.environment_times)))\n'
                     'for line in sys.stdin:')
    source = replace(source,
                     '  ticks=sorted({v for v in net.frame_times if after<v<horizon}|{v for v in net.environment_times if after<v<horizon})',
                     '  next_boundary=bisect.bisect_right(retry_boundaries,after)\n'
                     '  ticks=retry_boundaries[next_boundary:next_boundary+1]\n'
                     '  if ticks and ticks[0]>=horizon:ticks=()')
    source = replace(source, "distance_squared_km=distance);break",
                     "distance_squared_km=distance)\n"
                     "     if q.get('policy')=='round_robin':\n"
                     "      selected=rr_cells.index(c)\n"
                     "      next_cursor=(selected+1)%len(rr_cells)\n"
                     "      out.update(round_robin_cursor_before=rr_cursor,round_robin_cursor_after=next_cursor,\n"
                     "                 round_robin_selected_index=selected,round_robin_skipped_count=len(errors))\n"
                     "      rr_cursor=next_cursor\n"
                     "     break")
    if horizon < 86400:
        source = replace(source, "route_index_end=idx['end']", "route_index_end=min(horizon,idx['end'])")
    (scripts / 'frame24_rpc.py').write_text(source)
    # The wrapper resolves its peer from __file__, so it must be copied here.
    (scripts / 'frame24_day_rpc.py').unlink()
    shutil.copyfile(original_rpc / 'frame24_day_rpc.py', scripts / 'frame24_day_rpc.py')
    manifest = json.loads((OLD / 'rpc/manifest.json').read_text())
    manifest['horizon_s'] = horizon
    (rpc / 'manifest.json').write_text(json.dumps(manifest))

    trace = output / 'requests.jsonl'
    baseline = HISTORICAL_OUTPUT / 'ten-roofline-day-jt-busy-legacy.selected_requests.jsonl.gz'
    count = 0
    source_trace = (trace_override.open(encoding='utf-8') if trace_override is not None
                    else gzip.open(baseline, 'rt', encoding='utf-8'))
    with source_trace as incoming, trace.open('w', encoding='utf-8') as saved:
        for line in incoming:
            row = json.loads(line)
            if row['arrival_time_s'] < cutoff:
                saved.write(line)
                count += 1
    if trace_override is None and cutoff == 86400 and count != receipt['sampling']['selected_count']:
        raise ValueError('Effective trace row count differs from completed baseline')
    return generated, receipt, manifest, rpc, scripts, trace


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('mode', choices=('per-turn', 'session', 'round-robin', 'min-load'))
    cli.add_argument('output', type=Path)
    cli.add_argument('--horizon', type=int, default=86400)
    cli.add_argument('--cutoff', type=int, default=86400)
    cli.add_argument('--trace', type=Path)
    cli.add_argument('--fast-cell-comm', action='store_true')
    cli.add_argument('--verify-cell-comm', action='store_true')
    args = cli.parse_args()
    started = time.perf_counter()
    if not 0 < args.cutoff <= args.horizon <= 86400:
        cli.error('Require 0 < cutoff <= horizon <= 86400')
    source, receipt, manifest, rpc, scripts, trace = prepare(args.output, args.horizon, args.cutoff, args.trace)
    if args.trace is not None:
        source = replace(source, "args.horizon not in (300.,7200.,86400.)",
                         "not 0 < args.horizon <= 86400")
    source = replace(source, "choices=['nearest','min_load']", "choices=['nearest','min_load','round_robin']")
    source = incremental_censoring(source)
    if args.fast_cell_comm:
        source = replace(source, ' from batch_roofline import Parameters, install',
                         ' from batch_roofline import Communication, Parameters, install\n'
                         ' from fast_cell_comm import install as install_fast_comm\n'
                         f' install_fast_comm(Communication, verify={args.verify_cell_comm!r})\n'
                         " result['fast_cell_comm']=True")
    begin = source.index(' def arrived(row):')
    end = source.index("\n  loads[up['cell_id']]+=1", begin)
    source = source[:begin] + ARRIVAL + source[end:]
    source = replace(source, " rpc_env.pop('ASTER_ALLOW_MISSING_TIMELINE',None)",
                     " rpc_env.pop('ASTER_ALLOW_MISSING_TIMELINE',None)\n"
                     " rpc_env['PYTHONPATH']='/root/pr20-network-eval-1794847439/tmp/offline-bounded-memory-20261114:' + rpc_env.get('PYTHONPATH','')")
    source = replace(source, '  from hbm462_replay import CompressedArchive',
                     '  from uc3_session_support import CountedAudit as CompressedArchive')
    source = replace(source, "result['response_contract']=", "result['kv_audit_storage']='counts only; live KV unchanged'\nresult['response_contract']=")
    source = replace(source, "progress('selection',selected_count=len(rows))",
                     "progress('selection',selected_count=len(rows))\n print('ONLINE_READY',len(rows),flush=True)")
    source = replace(source, " result['retained_histories']=retained(cells,planes)",
                     " result['retained_histories']=retained(cells,planes)\n result['session_selection']['turns_pending_binding']=sum(map(len,pending_turns.values()))")
    sys.modules['uc3_session_support'] = sys.modules[__name__]
    sys.path[:0] = list(map(str, (REFERENCE, FAST, OLD / 'hbm462-2x')))
    os.environ.update(manifest['environment'])
    os.environ['DAY_DIR'] = str(args.output)
    os.environ['UC3_SESSION_PINNED'] = '1' if args.mode == 'session' else '0'
    policy = {'round-robin': 'round_robin', 'min-load': 'min_load'}.get(args.mode, 'nearest')
    sys.argv = [__file__, '--max-templates', '8', '--network-offset', '0', '--policy', policy,
                '--horizon', str(args.horizon), '--arrival-cutoff', str(args.cutoff), '--trace', str(trace),
                '--gateway-map', str(scripts / 'gateway-map-existing-five.json'), '--label', args.mode]
    generated = args.output / 'legacy-driver.py'
    generated.write_text(source)
    print('REPLAY_PREPARED', args.mode, args.horizon, round(time.perf_counter()-started, 3), flush=True)
    exec(compile(source, str(generated), 'exec'), dict(
        __file__=str(generated), OUT=REFERENCE / 'mean-expert-trial', RPC_ROOT=rpc,
        ROOT=WORKSPACE, SOURCE=FAST / 'frame24_day.py',
        TRANSFORM_MANIFEST=receipt['source_transform_manifest'],
    ))


if __name__ == '__main__':
    main()
