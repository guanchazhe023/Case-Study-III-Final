"""Prepare isolated RPC for validated 2h or 24h final offline; no launch.

Reuses original loader/hour-produced frames. Does not generate topology, read
builder temporary files, run pipeline.py, or start an online experiment.
"""
from pathlib import Path
import ast
OUT=Path(__file__).resolve().parent
script=(OUT/'prepare_dual_rpc.py').read_text(encoding='utf-8-sig')
def one(old,new):
 global script
 if script.count(old)!=1:raise ValueError('RPC preparation seam changed: '+old[:80])
 script=script.replace(old,new)
one("    parser.add_argument('--probe',action='store_true')", "    parser.add_argument('--horizon',type=int,required=True)\n    parser.add_argument('--arrival-cutoff',type=int,required=True)\n    parser.add_argument('--probe',action='store_true')")
a=script.index("    if frame_index['end']!=300");b=script.index("    original=source/'workspace'",a)
script=script[:a]+'''    if args.horizon not in (7200,86400) or not 0<args.arrival_cutoff<=args.horizon:
        raise ValueError('explicit completed 2h or 24h observation required')
    if args.probe:raise ValueError('extended preparation does not launch probes; use dedicated boundary probes')
    if frame_index['end']!=args.horizon or min(frame_index['times'])!=0:
        raise ValueError('frames must match exact observation boundary')
    frame_times=frame_index['times']
    if any(not 0<=t<args.horizon for t in frame_times) or any(x>=y for x,y in zip(frame_times,frame_times[1:])):
        raise ValueError('invalid ordered frame boundaries')
    for t in frame_times:
        if not (offline/'graphs'/f'h{int(t//3600):02d}'/(str(t)+'.gz')).is_file():
            raise FileNotFoundError('missing final frame '+str(t))
    state=json.loads((offline/'state/index.json').read_text())
    if state['environment_times'][0]!=0 or state['environment_times'][-1]<args.horizon:
        raise ValueError('final physical snapshots do not cover window')
    ingress=[n for n in state['network']['nodes'] if n['role']=='compute' and n['cell_ingress']]
    if len(ingress)!=10 or any(n['isl_terminals']!=4 for n in ingress):
        raise ValueError('expected ten dual-uplink-capable exits')
    if not (offline/'offline-expected-hashes.json').is_file():
        raise ValueError('verified final offline hash manifest required')
''' +script[b:]
one("    loader=(source/'loader.py').read_text()",'''    loader=(source/'loader.py').read_text()
    # Pin exact loader source before allowing its specific horizon ValueError.
    expected_loader=(Path(__file__).resolve().parent/'network-rpc/loader_dual_source.py').read_text()
    if loader!=expected_loader:raise ValueError('loader changed; re-audit exact horizon exception')''')
one("    (p/'frame24_rpc.py').write_text(rpc)",'''    sentinel=Path(__file__).resolve().parent/'horizon_guard.py'
    shutil.copy2(sentinel,p/'horizon_guard.py')
    rpc=replace_once(rpc,'rf_overlay=dict',
        "from horizon_guard import ObservationHorizonReached,wrap_transfer,response as horizon_response\\n"
        "transfer=wrap_transfer(transfer,horizon=horizon,route_index_end=idx['end'],network_unavailable=NetworkUnavailable)\\n"
        "rf_overlay=dict")
    rpc=replace_once(rpc,"  q=json.loads(line);t=float(q['time_s']);size=q['bytes']",
        "  q=json.loads(line);t=float(q['time_s']);size=q['bytes']\\n"
        "  if t>=horizon:raise ObservationHorizonReached('request at observation boundary')")
    rpc=replace_once(rpc,'\\n except NetworkUnavailable as e:',
        '\\n except ObservationHorizonReached as e:print(json.dumps(horizon_response(e,horizon)),flush=True)\\n except NetworkUnavailable as e:')
    ast.parse(rpc)
    (p/'frame24_rpc.py').write_text(rpc)
    wrapper=(p/'frame24_day_rpc.py').read_text()
    if wrapper.count('horizon == 86400')!=2 or wrapper.count('horizon==86400')!=1:
        raise ValueError('terminal preflight wrapper changed')
    wrapper=wrapper.replace('horizon == 86400',"horizon == float(index['environment_times'][-1])")
    wrapper=wrapper.replace('horizon==86400',"horizon==float(index['environment_times'][-1])")
    ast.parse(wrapper);(p/'frame24_day_rpc.py').write_text(wrapper)''')
one('import argparse','import argparse,ast')
one('horizon_s=300,arrival_cutoff_s=60,network_offset_s=0,','horizon_s=args.horizon,arrival_cutoff_s=args.arrival_cutoff,network_offset_s=0,horizon_guard=True,')
one("changes=['loader graph folder','RPC loader filename','offline manifest']", "changes=['loader graph folder','RPC loader filename','offline manifest','typed observation boundary RPC adapter','terminal preflight for final trace end']")
one("('rpc_wrapper',p/'frame24_day_rpc.py')", "('rpc_wrapper',p/'frame24_day_rpc.py'),('horizon_guard',p/'horizon_guard.py')")
one("if 0<=r['arrival_time_s']<60:rows.append(r)","if 0<=r['arrival_time_s']<args.arrival_cutoff:rows.append(r)")
script=script.replace('first60s.jsonl','requests-window.jsonl')
one("ASTER_NETWORK_HORIZON_S='300'","ASTER_NETWORK_HORIZON_S=str(args.horizon)")
ast.parse(script)
exec(compile(script,str(OUT/'prepare_dual_rpc.py'),'exec'),dict(__file__=str(OUT/'prepare_dual_rpc.py'),__name__='__main__'))



