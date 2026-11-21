from pathlib import Path
import sys,os,json,time,gzip,bisect,math
from collections import defaultdict
from contextlib import ExitStack
p=Path('/data/orbitserve/dual-jt-day18/workspace/outputs/wildchat-fast-20261114')
sys.path.insert(0,str(p));ctx={'__file__':str(p/'v1port_rpc.py')}
start=time.monotonic();exec((p/'v1port_rpc.py').read_text().split('rf_overlay=dict')[0],ctx)
net=ctx['net'];a=float(os.environ['ASTER_ROOFLINE_NETWORK_OFFSET']);b=float(os.environ['ASTER_NETWORK_HORIZON_S']);out=Path(os.environ['GRAPH_OUT'])
common=set(t for t in net.environment_times if a<=t<b)|{a}
bounds=common|{t for ts in net.link_times.values() for t in ts if a<t<b}|{t for ts in net.attribute_boundaries.values() for t in ts if a<t<b}
ordered=sorted(bounds)
print('init',round(time.monotonic()-start,2),'boundaries',len(ordered),'edges',len(net.edges),flush=True)
changes=defaultdict(list); prepared=time.monotonic()
for edge in net.edges:
 lid=edge['link_id'];hist=net.link_frames[lid]
 if not any(v['state']=='UP' for v in hist):continue
 s,d=edge['endpoint_a'],edge['endpoint_b'];last=None
 ts=common|{t for t in net.link_times[lid] if a<t<b}|{t for t in net.attribute_boundaries.get(lid,()) if a<t<b}
 for t in sorted(ts):
  row=net.link_at(lid,t);val=None
  if row['state']=='UP' and row.get('ready_s',net.start_s)<=t:
   dist=net.distance(edge,t)
   if math.isfinite(dist) and dist>=0:
    bits=0
    for i,(u,v) in enumerate(((s,d),(d,s))):
     if getattr(net,'allows_hop',lambda x,y:True)(u,v):
      attrs=net.directional_attributes(edge,u,v,t)
      if attrs['bandwidth_bps']>0 and not attrs.get('direction_blocked'):bits|=1<<i
    if bits:val=(s,d,dist,bits)
  if val!=last:changes[t].append((lid,val));last=val
active={};n=0
for t in ordered:
 for lid,val in changes.pop(t,()):
  if val is None:active.pop(lid,None)
  else:active[lid]=val
 path=out/(str(t)+'.gz')
 with gzip.open(path,'wt',compresslevel=1) as f:json.dump(active,f,separators=(',',':'),allow_nan=False)
 n+=path.stat().st_size
json.dump(dict(times=ordered,end=b,bytes=n,build_s=time.monotonic()-prepared,total_s=time.monotonic()-start),open(out/'index.json','w'))
print('done',n,time.monotonic()-start,flush=True)
