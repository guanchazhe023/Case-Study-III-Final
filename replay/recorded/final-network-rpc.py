"""Local Roofline candidate RPC; original routing and link timing."""
import os,sys,json,time
from pathlib import Path
p=Path(__file__).resolve().parent;w=p.parents[1]
sys.path.insert(0,str(w/'tmp/offline-bounded-memory-20261114'))
from bounded_roofline_network import load
from install_routing_policy import install
_,routing_source=install()
routing_policy=os.environ.get('ASTER_ROUTING_POLICY','min_propagation')
if routing_policy not in {'min_propagation','min_hops','earliest_arrival'}:raise ValueError('Unsupported routing policy')
base=Path(os.environ.get('ASTER_OFFLINE',w/'outputs/uc3-offline-20261114/offline60s-reuse-86400'))
if (base/'physical_state.sqlite').stat().st_size !=json.loads((p/'offline-expected-hashes.json').read_text())['sqlite_bytes']:raise RuntimeError('Offline SQLite size mismatch')
import hashlib,bisect
horizon=float(os.environ.get('ASTER_NETWORK_HORIZON_S','180'))
offset=float(os.environ['ASTER_ROOFLINE_NETWORK_OFFSET'])
if horizon<=offset:raise ValueError('Horizon must be after trace offset')
index_raw=(base/'state/index.json').read_bytes()
index=json.loads(index_raw)
if horizon>index['environment_times'][-1]:raise ValueError('Horizon exceeds snapshot')
first=bisect.bisect_right(index['environment_times'],offset)-1
last=bisect.bisect_right(index['environment_times'],horizon)-1
required=['state/index.json','physical_state.sqlite','materialized_input.json']+['state/'+v['path'] for v in index['position_shards'] if v['offset']<=last and v['offset']+v['count']>first]
expected=json.loads((p/'offline-expected-hashes.json').read_text(encoding='utf-8-sig'))['files']
for f in required:
 with (base/f).open('rb') as fp:
  if hashlib.file_digest(fp,'sha256').hexdigest()!=expected[f]:raise ValueError('Source SHA mismatch '+f)
tic=time.perf_counter();net=load(base,offset,horizon)
from astermind.engine.state.network import NetworkUnavailable
# Optional PR #20 snapshot selector for the no-contention global experiment.
# Price each chosen hop at its actual simulated arrival time.
def transfer(source, target, at, size):
    def original():
        return net.transfer(source, target, at, size, policy=routing_policy,
                            commit=False, allow_wait=False, recompute=True)
    if os.environ.get("ASTER_PR20_SNAPSHOT_ROUTE") != "1":
        return original()
    from astermind.engine.policies.routing import select_route
    route = select_route(net, source, target, at, policy=routing_policy)
    arrival = at
    legs = []
    for link, first, second in route.hops:
        leg = net._edge_transfer(link, first, second, arrival, size, False)
        if leg is None:
            return original()
        legs.append(leg)
        arrival = leg["arrival_s"]
    return arrival, tuple(legs)

import bisect,inspect
import astermind.engine.policies.routing as route_mod
def eligible(node,t,adj,n):
 cache=n._eligible_nodes; row=cache.get(node)
 if row and row[0]<=t<row[1]:return row[2]
 lo=-math.inf;hi=math.inf; peers=[]
 for peer,lid in adj.get(node,()):
  times=n.link_times[lid];i=max(0,bisect.bisect_right(times,t)-1)
  if i>0:lo=max(lo,times[i])
  if i+1<len(times):hi=min(hi,times[i+1])
  if n.link_frames[lid][i]['state']=='UP':peers.append((peer,lid))
 cache[node]=(lo,hi,peers)
 return peers
import math
net._eligible_nodes={}
fn=route_mod.route_transfer
src=inspect.getsource(fn)
needle='for neighbor, link_id in adjacency.get(node, ()):'
assert src.count(needle)==1
g=dict(fn.__globals__,eligible=eligible)
exec(src.replace(needle,'for neighbor, link_id in (adjacency.get(node, ()) if allow_wait or kinds is not None else eligible(node,arrival,adjacency,self)):'),g)
route_mod.route_transfer=g['route_transfer']

import importlib.util
for name,file in [('astermind.engine.state.route_cache','route_cache'),('astermind.engine.policies.routing','routing')]:
 spec=importlib.util.spec_from_file_location(name,'/data/orbitserve/io-watch-20261117/v1_'+file+'.py')
 module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
def transfer(source,target,at,size):
 selected=module.select_route(net,source,target,at,policy=routing_policy)
 arrival=at;legs=[]
 for link,a,b in selected.hops:
  leg=net._edge_transfer(link,a,b,arrival,size,False)
  if leg is None:raise NetworkUnavailable('selected path unavailable at hop arrival')
  legs.append(leg);arrival=leg['arrival_s']
 return arrival,tuple(legs)
exec(Path('/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/rpc/loader.py').read_text())
from horizon_guard import ObservationHorizonReached,wrap_transfer,response as horizon_response
transfer=wrap_transfer(transfer,horizon=horizon,route_index_end=idx['end'],network_unavailable=NetworkUnavailable)
rf_overlay=dict(enabled=False,reason='Original offline gateways retained; explicit request-side gateway mapping')
cells={}
for node in net.spec.nodes:
 if node.role=='compute':cells.setdefault(node.cell_id,[]).append(node.node_id)
for c in cells:cells[c].sort()
assert len(cells)==10 and all(len(v)==4 for v in cells.values())
for c,members in cells.items():
 assert net.nodes[members[0]].cell_ingress
 expected={frozenset((members[i],members[(i+1)%4])) for i in range(4)}
 edges=[e for e in net.edges if e['endpoint_a'] in members and e['endpoint_b'] in members]
 assert {frozenset((e['endpoint_a'],e['endpoint_b'])) for e in edges}==expected
 for e in edges:
  for t in (offset,offset+60,horizon):
   link=net.link_at(e['link_id'],t)
   assert link['state']=='UP' and abs(link['distance_km']-1.)<1e-5
   for a,b in ((e['endpoint_a'],e['endpoint_b']),(e['endpoint_b'],e['endpoint_a'])):
    assert net.directional_attributes(e,a,b,t)['bandwidth_bps']==1e12
print(json.dumps(dict(ready=True,routing_policy=routing_policy,routing_source=routing_source,horizon_s=horizon,validated_horizon_s=horizon,network_absolute_start_s=offset,rf_overlay=rf_overlay,cells=cells,gateways=sorted(n.node_id for n in net.spec.nodes if n.role=="ground"),network_init_s=time.perf_counter()-tic,network_timeline_scope="original absolute-time physical allocation; each flow has exclusive capacity, no aggregate utilization claim",verified_files=required,cell_ring_validated_times=[offset,offset+60,horizon])),flush=True)
rr_cells=tuple(sorted(cells))
rr_cursor=0
retry_boundaries=tuple(sorted(set(net.frame_times)|set(net.environment_times)))
for line in sys.stdin:
 try:
  q=json.loads(line);t=float(q['time_s']);size=q['bytes']
  if t>=horizon:raise ObservationHorizonReached('request at observation boundary')
  if q['gateway'] not in net.nodes:raise ValueError('Unknown original gateway '+q['gateway'])
  if q['action']=='upload':
   pinned=q.get('fixed_cell_id')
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
    else:raise ValueError('Unknown Cell selection policy')
   errors=[]
   for c in targets:
    try:
     end,hops=transfer(q['gateway'],cells[c][0],t,size)
     out=dict(cell_id=c,members=cells[c],start_s=t,end_s=end,hops=hops,rejected=errors,selection_policy=q.get('policy','nearest'),loads=q.get('loads'),distance_squared_km=distance)
     if q.get('policy')=='round_robin':
      selected=rr_cells.index(c)
      next_cursor=(selected+1)%len(rr_cells)
      out.update(round_robin_cursor_before=rr_cursor,round_robin_cursor_after=next_cursor,
                 round_robin_selected_index=selected,round_robin_skipped_count=len(errors))
      rr_cursor=next_cursor
     break
    except NetworkUnavailable as e:errors.append(dict(cell_id=c,error=str(e)))
   else:raise NetworkUnavailable(str(errors))
  elif q['action'] in ('return','return_from_exit'):
   c=q['cell_id']
   if q['action']=='return':
    relay_end,relay=transfer(cells[c][3],cells[c][0],t,size)
    out=dict(status='relay_done',cell_id=c,start_s=t,relay_end_s=relay_end,relay=relay)
   else:
    end,hops=transfer(cells[c][0],q['gateway'],t,size)
    out=dict(cell_id=c,start_s=t,end_s=end,hops=hops)
  else:raise ValueError('Unknown network action')
  print(json.dumps(dict(ok=True,result=out),default=str),flush=True)
 except ObservationHorizonReached as e:print(json.dumps(horizon_response(e,horizon)),flush=True)
 except NetworkUnavailable as e:
  after=t
  next_boundary=bisect.bisect_right(retry_boundaries,after)
  ticks=retry_boundaries[next_boundary:next_boundary+1]
  if ticks and ticks[0]>=horizon:ticks=()
  if ticks:print(json.dumps(dict(ok=True,result=dict(status='no_route',retry_at_s=ticks[0],reason=str(e)))),flush=True)
  else:print(json.dumps(dict(ok=False,error='No route before validated horizon',reason=str(e))),flush=True)
 except Exception as e:print(json.dumps(dict(ok=False,error=repr(e))),flush=True)





