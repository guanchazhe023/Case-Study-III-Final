"""Derive compatible state snapshots from completed physical DB + orbit trace.

No physical replanning, no frames, no online run. Writes a fresh independent
output directory only. Caller must first verify the physical builder finished.
"""
import argparse,hashlib,json,os,sqlite3,time,sys
from pathlib import Path
sys.dont_write_bytecode=True


def main():
    p=argparse.ArgumentParser();p.add_argument('--physical',type=Path,required=True)
    p.add_argument('--code-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--horizon',type=int,choices=(7200,86400),required=True)
    a=p.parse_args();root=a.physical.resolve();out=a.out.resolve();began=time.perf_counter()
    if out.exists() or out==root or root in out.parents:raise ValueError('fresh isolated output outside physical source required')
    if any(part.endswith('.tmp') for part in root.parts):raise ValueError('builder temporary directories forbidden')
    db=root/'physical_state.sqlite';before=(db.stat().st_size,db.stat().st_mtime_ns)
    if Path(str(db)+'-wal').exists():raise ValueError('WAL present; require finalized builder database')
    with sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True) as conn:
        if conn.execute('PRAGMA quick_check').fetchone()[0]!='ok':raise ValueError('final physical SQLite failed integrity check')
    sys.path.insert(0,str(a.code_root.resolve()))
    from astermind.builder.orbit import load_orbit_trace
    from astermind.engine import NetworkSpec,NetworkState
    from astermind.builder.physical.snapshot_store import write_store
    import inspect
    files={}
    for name,obj in (('NetworkState',NetworkState),('write_store',write_store),('load_orbit_trace',load_orbit_trace)):
        path=Path(inspect.getfile(obj)).resolve()
        if a.code_root.resolve() not in path.parents:raise ValueError('unexpected native source path: '+str(path))
        files[name]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    from snapshot_write_store_compat import compatible_write_store
    write_store,write_store_compat=compatible_write_store(write_store)
    concrete=json.loads((root/'materialized_input.json').read_text())
    spec=NetworkSpec.from_value(concrete['network'])
    if spec.faults:raise ValueError('audited baseline excludes injected faults')
    trace=load_orbit_trace(root/'orbit_trace/trace_manifest.json')
    if float(trace.time['end_s'])<a.horizon:raise ValueError('orbit trace is shorter than observation')
    net=NetworkState(trace,spec,concrete['ground_ingresses'],physical_state=db)
    if 0 not in net.environment_times or a.horizon not in net.environment_times:
        raise ValueError('observation must end at a recorded environment boundary')
    exits=[n for n in spec.nodes if n.role=='compute' and n.cell_ingress]
    if len(exits)!=10 or any(n.isl_terminals!=4 for n in exits):raise ValueError('ten dual-terminal-capable exits required')
    out.mkdir(parents=True)
    for name in ('physical_state.sqlite','materialized_input.json','orbit_trace'):
        os.symlink(root/name,out/name,target_is_directory=(root/name).is_dir())
    net.environment_times=tuple(t for t in net.environment_times if 0<=t<=a.horizon)
    net.end_s=a.horizon
    write_store(net,out,net.environment_times,chunk_samples=32)
    idx=json.loads((out/'state/index.json').read_text())
    if idx['environment_times'][-1]!=a.horizon:raise ValueError('generated snapshot coverage mismatch')
    names=['physical_state.sqlite','materialized_input.json','state/index.json']+['state/'+x['path'] for x in idx['position_shards']]
    hashes={}
    for name in names:
        with (out/name).open('rb') as stream:hashes[name]=hashlib.file_digest(stream,'sha256').hexdigest()
    if before!=(db.stat().st_size,db.stat().st_mtime_ns):raise RuntimeError('physical DB changed during snapshot derivation')
    (out/'offline-expected-hashes.json').write_text(json.dumps(dict(files=hashes,sqlite_bytes=before[0])))
    result=dict(physical_source=str(root),horizon_s=a.horizon,physical_recomputed=False,
                state_complete=True,frames_complete=False,online_started=False,native_sources=files,write_store_compat=write_store_compat,
                cells={n.cell_id:n.node_id for n in exits},wall_s=time.perf_counter()-began,
                scope='native snapshot derivation from completed physics; actual dual availability requires frame audit')
    (out/'state-derivation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()

