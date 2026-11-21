"""Generate exact hour frames in a fresh derived offline/graphs directory.

Reuses the audited hour.py edge-change algorithm; replaces only its hardcoded
RPC prelude with the SAME bounded snapshot loader. No pipeline/online run.
"""
import argparse,ast,hashlib,json,os,subprocess,sys
from pathlib import Path
sys.dont_write_bytecode=True


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--code-root',type=Path,required=True)
    p.add_argument('--offline',type=Path,required=True);p.add_argument('--horizon',type=int,choices=(7200,86400),required=True)
    a=p.parse_args();source=a.source.resolve();offline=a.offline.resolve();out=offline/'graphs'
    if out.exists():raise FileExistsError('fresh graph folder required')
    state=json.loads((offline/'state/index.json').read_text())
    if state['environment_times'][0]!=0 or state['environment_times'][-1]!=a.horizon:
        raise ValueError('derived snapshot window differs')
    if not (offline/'state-derivation.json').exists():raise ValueError('use isolated completed state derivation')
    original=(source/'hour.py').read_text()
    marker="common=set(t for t in net.environment_times"
    if original.count(marker)!=1:raise ValueError('hour source seam changed')
    body=original[original.index(marker):]
    loader_path=source/'workspace/tmp/offline-bounded-memory-20261114'
    if not (loader_path/'bounded_roofline_network.py').is_file():raise FileNotFoundError(loader_path)
    header="""from pathlib import Path
import sys,os,json,time,gzip,bisect,math
sys.dont_write_bytecode=True
from collections import defaultdict
from contextlib import ExitStack
"""
    header+=f'sys.path.insert(0,{str(a.code_root.resolve())!r})\n'
    header+=f'sys.path.insert(0,{str(loader_path)!r})\nfrom bounded_roofline_network import load\n'
    header+=f"start=time.monotonic();a=float(os.environ['ASTER_ROOFLINE_NETWORK_OFFSET']);b=float(os.environ['ASTER_NETWORK_HORIZON_S']);out=Path(os.environ['GRAPH_OUT']);net=load(Path({str(offline)!r}),a,b)\n"
    header+="import inspect\nfrom astermind.engine import NetworkState\n"
    header+=f"if Path({str(a.code_root.resolve())!r}) not in Path(inspect.getfile(NetworkState)).resolve().parents:raise ValueError('wrong Network source')\n"
    script=header+body;ast.parse(script)
    out.mkdir();helper=out/'_isolated_hour.py';helper.write_text(script)
    times=[]
    for hour in range(a.horizon//3600):
        directory=out/f'h{hour:02d}';directory.mkdir()
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',GRAPH_OUT=str(directory),ASTER_ROOFLINE_NETWORK_OFFSET=str(hour*3600),
                 ASTER_NETWORK_HORIZON_S=str((hour+1)*3600))
        subprocess.run([sys.executable,str(helper)],env=env,check=True)
        idx=json.loads((directory/'index.json').read_text())
        if idx['times'][0]!=hour*3600 or idx['end']!=(hour+1)*3600:raise ValueError('hour boundary differs')
        times.extend(idx['times'])
    (out/'index-24h.json').write_text(json.dumps(dict(times=times,end=a.horizon)))
    manifest=dict(original_hour_sha256=hashlib.sha256(original.encode()).hexdigest(),
                  derived_hour_sha256=hashlib.sha256(script.encode()).hexdigest(),
                  bounded_loader_sha256=hashlib.sha256((loader_path/'bounded_roofline_network.py').read_bytes()).hexdigest(),
                  changed='input loading prelude only; same bounded loader; original edge-change/frame loop verbatim',
                  code_root=str(a.code_root.resolve()),frame_boundaries=len(times),horizon_s=a.horizon,online_started=False,physical_recomputed=False)
    (out/'frame-build-manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest))
if __name__=='__main__':main()


