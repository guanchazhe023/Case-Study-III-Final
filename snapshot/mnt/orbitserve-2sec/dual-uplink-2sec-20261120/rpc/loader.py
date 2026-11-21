import gzip,bisect
from types import MappingProxyType
from astermind.engine.state.route_cache import PathRouteCache
folder=Path('/mnt/orbitserve-2sec/dual-uplink-2sec-20261120/state/graphs')
idx=json.loads((folder/'index-24h.json').read_text())
old_source=(Path('/data/orbitserve/io-watch-20261117/v1_route_cache.py')).read_text()
tail=old_source.split('        rewind = ',1)[1].split('    def get(',1)[0]
def offline_sync(self,net,time_s):
 i=bisect.bisect_right(idx['times'],time_s)-1
 if i<0 or time_s>=idx['end']:raise ValueError('outside offline hour')
 start=idx['times'][i];deadline=idx['times'][i+1] if i+1<len(idx['times']) else idx['end']
 marker=(net.revision,id(net.edges),id(net.link_frames))
 if marker==self.marker and self.start<=time_s<self.deadline:return
 if self.marker is None:
  physical=getattr(net,'physical',None) or net
  self.geometry_times=tuple(sorted({t for rows in getattr(physical,'sample_times',{}).values() for t in rows}))
 period=bisect.bisect_right(self.geometry_times,time_s)-1
 t0=time.perf_counter();adjacency={};edges={}
 with gzip.open(folder/f'h{int(start//3600):02d}'/(str(start)+'.gz'),'rt') as fp:data=json.load(fp)
 for lid,(s,d,dist,bits) in data.items():
  for i,(u,v) in enumerate(((s,d),(d,s))):
   if bits & (1<<i):
    e=module.RoutingEdge(lid,u,v,dist);edges[e.key]=e;adjacency.setdefault(u,[]).append(e)
 finish(self,marker,time_s,deadline,period,adjacency,edges)
 print('offline_graph',start,len(edges),round(time.perf_counter()-t0,5),file=sys.stderr,flush=True)
exec('def finish(self,marker,time_s,deadline,period,adjacency,edges):\n        rewind = '+tail)
PathRouteCache.synchronize=offline_sync
