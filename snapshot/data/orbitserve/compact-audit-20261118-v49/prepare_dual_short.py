"""Prepare isolated short snapshots from existing dual-uplink physics, no rebuild.

Writes only a fresh --out directory. Never launches an E2E or all-day run.
Run with the frozen new-Comm repo/dependencies on PYTHONPATH.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time

sys.dont_write_bytecode=True


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--offline',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--horizon',type=float,default=300)
    a=p.parse_args(); started=time.perf_counter()
    root=a.offline.resolve(); out=a.out.resolve()
    if out.exists() or root==out or root in out.parents:
        raise ValueError('use a fresh isolated output outside source offline')
    if not 0<a.horizon<=300:raise ValueError('audited short preparation is at most 300 seconds')
    dbpath=root/'physical_state.sqlite'
    before=(dbpath.stat().st_size,dbpath.stat().st_mtime_ns)
    with sqlite3.connect(dbpath.as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        if db.execute('PRAGMA quick_check').fetchone()[0]!='ok':raise ValueError('offline SQLite failed quick_check')
    from astermind.builder.orbit import load_orbit_trace
    from astermind.engine import NetworkSpec, NetworkState
    from astermind.builder.physical.snapshot_store import write_store
    concrete=json.loads((root/'materialized_input.json').read_text())
    spec=NetworkSpec.from_value(concrete['network'])
    if spec.faults:raise ValueError('preflight only supports explicit fault-free offline')
    trace=load_orbit_trace(root/'orbit_trace/trace_manifest.json')
    if float(trace.time['end_s'])<a.horizon:raise ValueError('orbit trace shorter than drain horizon')
    # This constructor reads stored link states and verifies trace/spec/ground
    # identity. Passing physical_state is essential: no connection replanning.
    net=NetworkState(trace,spec,concrete['ground_ingresses'],physical_state=dbpath)
    cells={}
    for n in spec.nodes:
        if n.role=='compute':cells.setdefault(n.cell_id,[]).append(n)
    if len(cells)!=10 or any(len(v)!=4 for v in cells.values()):raise ValueError('expected ten four-satellite Cells')
    exits={cid:tuple(n.node_id for n in ns if n.cell_ingress) for cid,ns in cells.items()}
    if any(len(v)!=1 for v in exits.values()):raise ValueError('expected one exit satellite per Cell')
    for ns in cells.values():
        if next(n for n in ns if n.cell_ingress).isl_terminals!=4:raise ValueError('expected two internal plus two external terminals')
    if 0 not in net.environment_times or a.horizon not in net.environment_times:
        raise ValueError('requested horizon must be an original physics sample boundary')
    out.mkdir(parents=True)
    # Immutable source aliases avoid duplicating the completed physical DB.
    os.symlink(root/'physical_state.sqlite',out/'physical_state.sqlite')
    os.symlink(root/'materialized_input.json',out/'materialized_input.json')
    os.symlink(root/'orbit_trace',out/'orbit_trace',target_is_directory=True)
    original_times=net.environment_times
    net.environment_times=tuple(t for t in original_times if 0<=t<=a.horizon)
    net.end_s=a.horizon
    write_store(net,out,net.environment_times,chunk_samples=32)
    frames=out/'graphs'/'h00';frames.mkdir(parents=True)
    times=sorted(set(t for t in net.environment_times if t<a.horizon)
                 |{t for ts in net.link_times.values() for t in ts if 0<=t<a.horizon}
                 |{t for ts in net.attribute_boundaries.values() for t in ts if 0<=t<a.horizon})
    exit_ids={v[0] for v in exits.values()};peaks={n:0 for n in exit_ids};availability=[]
    for t in times:
        graph={};counts={n:0 for n in exit_ids}
        for edge in net.edges:
            lid=edge['link_id'];row=net.link_at(lid,t)
            if row['state']!='UP' or row.get('ready_s',net.start_s)>t:continue
            x,y=edge['endpoint_a'],edge['endpoint_b'];dist=net.distance(edge,t)
            if not math.isfinite(dist) or dist<0:continue
            bits=0
            for i,(u,v) in enumerate(((x,y),(y,x))):
                # Native NetworkState has no DeviceNetwork.allows_hop method.
                # As in hour.py, physical directions come from these attrs;
                # do not invent a device-layer transit policy here.
                attrs=net.directional_attributes(edge,u,v,t)
                if attrs['bandwidth_bps']>0 and not attrs.get('direction_blocked'):bits|=1<<i
            if not bits:continue
            graph[lid]=(x,y,dist,bits)
            if edge['kind']=='cross_layer':
                for n in (x,y):
                    if n in counts:counts[n]+=1
        if any(v>2 for v in counts.values()):raise AssertionError(('external terminal over-allocation',t,counts))
        for n,v in counts.items():peaks[n]=max(peaks[n],v)
        availability.append(dict(time_s=t,active_uplinks=counts))
        with gzip.open(frames/(str(t)+'.gz'),'wt',compresslevel=1) as f:json.dump(graph,f,separators=(',',':'))
    index=dict(times=times,end=a.horizon)
    (frames/'index.json').write_text(json.dumps(index))
    (out/'graphs'/'index-24h.json').write_text(json.dumps(index))
    snapshot=json.loads((out/'state/index.json').read_text())
    paths=['physical_state.sqlite','materialized_input.json','state/index.json']+['state/'+r['path'] for r in snapshot['position_shards']]
    hashes={}
    for name in paths:
        with (out/name).open('rb') as f:hashes[name]=hashlib.file_digest(f,'sha256').hexdigest()
    (out/'offline-expected-hashes.json').write_text(json.dumps(dict(files=hashes,sqlite_bytes=before[0])))
    if before!=(dbpath.stat().st_size,dbpath.stat().st_mtime_ns):raise RuntimeError('source DB changed during preparation')
    result=dict(horizon_s=a.horizon,cells=exits,peak_active_external_links=peaks,
                dual_seen={n:v==2 for n,v in peaks.items()},boundaries=availability,
                build_wall_s=time.perf_counter()-started,physical_recomputed=False,
                request_path_validation='pending network RPC/E2E',e2e_started=False)
    (out/'preflight.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
