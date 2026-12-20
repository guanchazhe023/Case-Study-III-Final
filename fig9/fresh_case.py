"""Fresh orbital Fast case. Executed inside a new WSL archive by run_wsl.py."""
from time import perf_counter as now
start = now()
import json
import os
import random
import sys
import math
from pathlib import Path
from collections import Counter
from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation
from astermind.engine.compute.fast_mode.summary import FastSummary

out = Path("fresh")
out.mkdir()
kind = sys.argv[1]
assert kind in ("request", "batch") and "FIG9_REUSE_INFO" not in os.environ
assert not Path("fresh-cache").exists() or not (Path("fresh-cache")/"vllm/modelinfos").exists()
stages = {}
last = start
def mark(label):
    global last
    t = now()
    stages[label] = t-last
    last = t
    if os.getenv("FIG9_MEMORY_PHASE"):
        Path(os.environ["FIG9_MEMORY_PHASE"]).write_text(label)
    print(label,round(stages[label],4),flush=True)

def write(name, obj):
    (out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
mark("imports")
epoch="2026-07-20T00:00:00.000000Z"
duration=300
step=2
seed=28037
sats=["OrionA","OrionB"]
ground="station"
def orbit(i):
    return dict(satellite_id=sats[i], satnum=43010+i,classification="U",object_id=f"2026-017{'AB'[i]}",
        epoch_utc=epoch,inclination_deg=61.,raan_deg=8.,eccentricity=.0003,
        argument_of_perigee_deg=0.,mean_anomaly_deg=351.-i*5.,mean_motion_rev_per_day=14.8,
        mean_motion_dot_rev_per_day2=0.,mean_motion_ddot_rev_per_day3=0.,bstar_inv_earth_radii=1e-5,
        ephemeris_type=0,element_set_number=1,revolution_number_at_epoch=1)

manifest = dict(schema_version="orbitserve.network_experiment.v1",
    time=dict(epoch_utc=epoch,duration_s=duration,step_s=step),
    elements=dict(schema_version="orbitserve.sgp4_element_bundle.v1",element_semantics="sgp4_mean_elements",
                  gravity_model="wgs72",ops_mode="improved",time_scale="utc",satellites=[orbit(0),orbit(1)],
                  provenance=dict(source_kind="synthetic_sgp4_mean_elements",source_name="fresh-orion",
                                  source_version="v1",observationally_fitted=False)),
    ground_ingresses=[dict(ingress_id=ground,lat_deg=0.,lon_deg=70.15,min_elevation_deg=8.)],
    network=dict(nodes=[dict(node_id=s,role="compute",isl_terminals=1,sgl_terminals=int(i==0))
                        for i,s in enumerate(sats)]+[dict(node_id=ground,role="ground",isl_terminals=0,sgl_terminals=1)],
                 communication_topology="explicit",ground_roles=[],explicit_pairs=[sats,[ground,sats[0]]],
                 link_profiles=dict(communication_isl=dict(capacity_model="islsim",bandwidth_bps=100e9,setup_time_s=.01),
                                    sgl=dict(capacity_model="fixed",bandwidth_bps=2e9,setup_time_s=.01))))
owners=[dict(id="site",satellites=[ground])]
devices=[dict(id="gateway",satellite=ground,kind="terminal",external_access=True)]
links=[]
cells=[]
def link(a,b,rate):
    links.append(dict(id=f"edge{len(links)}",source=a,target=b,bandwidth_gbps=rate,latency_ns=200))
for i,s in enumerate(sats):
    cid=f"cell{i}"
    owners.append(dict(id=cid,satellites=[s]))
    devices.append(dict(id=s+"sw",satellite=s,kind="switch",capacity_gbps=14400))
    terminals=[]
    for suffix in (["isl","gsl"] if i==0 else ["isl"]):
        terminals.append(s+suffix)
        devices.append(dict(id=s+suffix,satellite=s,kind="terminal",external_access=True))
        link(s+suffix,s+"sw",100 if suffix=="isl" else 2)
    placements=[]
    for k in range(2):
        g=s+str(k)
        devices.append(dict(id=g,satellite=s,kind="gpu"))
        link(g,s+"sw",7200)
        placements.append(dict(rank=k,device=g))
    cells.append(dict(id=cid,model="configs/model/qwen3-8b.json",hardware="configs/hardware/nvidia_h200.yaml",
        hardware_id="nvidia_h200",parallel=dict(tp=2,pp=1),placements=placements,
        ingress_device=s+"0",output_device=s+"0",external_terminals=terminals,
        max_model_len=4096,kv_block_size_tokens=16,max_batched_tokens=4096,max_requests=32,
        prefix_caching=True,enable_chunked_prefill=True,scheduler_adapter="vllm_0_30"))
link(sats[0]+"isl",sats[1]+"isl",100)
link("gateway",sats[0]+"gsl",2)
rng=random.Random(seed)
reqs=[]
# Bursty single-turn traffic, 8 s of drainage or more.
for group in range(96):
    for i in range(rng.randint(5,11)):
        n=rng.randint(64,1536)
        m=rng.randint(32,192)
        rid=f"turn-{group}-{i}"
        reqs.append(dict(id=rid,user_device="gateway",arrival_ns=round((2+group*3+rng.random()*.22)*1e9),
                         input_tokens=n,output_tokens=m,input_bytes=n*4,output_bytes_per_token=4,
                         session_id="s-"+rid,context_id=rid))
reqs.sort(key=lambda r:r["arrival_ns"])
data=dict(physical=dict(cells=owners,satellites=[dict(id=s) for s in [*sats,ground]],devices=devices,links=links),
          physical_network=manifest,satellite_roles={s:"mixed" for s in sats},ground_owners=[ground],
          cells=cells,requests=reqs,compute_mode="fast_mode",compute_placement="cell",timeline_granularity=kind,
          horizon_ns=duration*10**9,cell_selection="least_loaded_per_turn",fast_cell_local_history=True,
          output_delivery="first_then_rest",communication=dict(intra_mode="surrogate"))
ring_cells=int(os.getenv("RING_CELLS","0"))
if ring_cells:
    from scale_case import ring, available_mib
    seed=981037
    reqs,duration,step=ring(data,orbit,ring_cells,int(os.environ["RING_BURSTS"]),seed,
                            dynamic_pairs=os.getenv("FIG9_DYNAMIC_PAIRS")=="1")
if Path("pulses.json").exists():
    pulses = json.loads(Path("pulses.json").read_bytes())
    samples = pulses.pop("samples",None)
    for cell in data["cells"]:
        cell["max_model_len"]=pulses["max_len"]
    data["requests"]=reqs=[]
    for group, rate in enumerate(pulses["rates"]):
        for i in range(rate*pulses["seconds"]):
            rid=f"r{group:03}-{i:03}"
            if samples is None:
                n, m = pulses["lengths"]
                size = n*4
            else:
                n,m,size = samples[i]
            reqs.append(dict(id=rid,session_id="s"+rid,context_id=rid,user_device="gateway",
                             arrival_ns=(10+step*group)*10**9+i*10**9//rate,
                             input_tokens=n,output_tokens=m,input_bytes=size,output_bytes_per_token=4))
    write("pulses.json",pulses)
real = Path("sharechat.json").exists()
if real:
    meta=json.loads(Path("sharechat.json").read_bytes())
    data["requests"]=reqs=meta.pop("rows")
    for cell in data["cells"]:
        cell["max_model_len"]=meta["max_len"]
    # Stop arrivals at the window end. Give admitted requests time to drain.
    duration=(math.ceil(meta["seconds"]/step)+2)*step
    # Keep the reference orbital coverage even in short calibration runs.
    # Each declared ground terminal must have a contact in the built dataset.
    data["physical_network"]["time"]["duration_s"]=max(7440,duration)
    data["horizon_ns"]=duration*10**9
    write("workload.json",meta)
count_cells=len(data["cells"])
write("scenario.json",data)
cfg=SimulationConfig.model_validate(data)
mark("inputs")
def progress(p):
    if ring_cells and p["phase"]=="cells":
        available=available_mib()
        if available<1800:
            raise MemoryError("Stop before exhausting WSL RAM")
        print("cells ready",p["completed"],"free MiB",available,flush=True)
        return
    print('init', p["phase"], round(p["elapsed_s"],3),flush=True)
with Simulation(cfg,cell_init_workers=3 if ring_cells==16 else min(count_cells,6),
                physical_output_dir=out/"network",startup_progress=progress,
                preinspect_model="--no-preinspect" not in sys.argv,
                share_cpu_imports="--share-imports" in sys.argv) as sim:
    mark("construction")
    phases=sim.startup_stages
    assert sim.physical is not None and len(sim.host.net.environment_times)>=duration//step+1
    compressed=os.getenv("FIG9_COMPRESS_TRACE")=="1"
    summary=FastSummary.for_offline(sim,cache_estimates=False,compress_trace=compressed)
    selection=dict(calls=0,wall_s=0.)
    if ring_cells:
        if os.getenv("FIG9_TIME_SELECTION")=="1":
            import selection_probe
            selection["probe"]={}
            selection_probe.install(sim,selection["probe"])
        select=sim._select
        marks=[]
        def tracked_select(r):
            if real and (not marks or sim.loop.now_s>=marks[-1]["at"]+60):
                snapshot=dict(at=float(sim.loop.now_s),elapsed_s=now()-start,
                              batches=summary.counts["batches"],remaining=sim._remaining_requests,
                              calls=selection["calls"],available_mib=available_mib())
                marks.append(snapshot)
                print("progress",snapshot,flush=True)
                with (out/"progress.jsonl").open("a") as f:
                    print(json.dumps(snapshot),file=f)
            if not real and r.id.endswith("-000"):
                print("burst",r.id,round(now()-start,2),"free MiB",available_mib(),flush=True)
                if available_mib()<1300:
                    raise MemoryError("Low memory during replay")
            at=now()
            try:
                return select(r)
            finally:
                selection["calls"]+=1
                selection["wall_s"]+=now()-at
        sim._select=tracked_select
    original=sim.host.run
    def timed(*args,**kwargs):
        probe = None
        if os.getenv("FIG9_TIME_REPLAY")=="1":
            from replay_probe import Replay
            probe = Replay(sim)
        mark("bind_and_enqueue")
        val=probe.run(original,*args,**kwargs) if probe else original(*args,**kwargs)
        mark("replay")
        if probe:
            write("replay.json",probe.report())
        return val
    sim.host.run=timed
    result=sim.run()
    if hasattr(sim, "selection_snapshots"):
        selection["snapshots"] = sim.selection_snapshots.stats
    trace=result["communication_events"]
    log_stats=dict(compressed=compressed,events=len(trace),
                   compressed_bytes=sum(map(len, getattr(trace,"chunks",()))))
    print("network log",log_stats,flush=True)
    report=summary.report()
    assert result["measurement"]["timeline_granularity"]==kind
    assert "estimate_cache" not in summary.report()
    print("result",result["status"],report["counts"],flush=True)
    counts=Counter(v["status"] for v in result["requests"].values())
    workers={k:dict(pid=v["pid"],batches=v["batches"]) for k,v in report["cell_compute"].items()}
    assert len({w["pid"] for w in workers.values()})==count_cells and os.getpid() not in {w["pid"] for w in workers.values()}
    print(counts,len(workers),flush=True)
    net=dict(environment_times=len(sim.host.net.environment_times), dataset=sim.physical.dataset_identity,
             links={k:len(v) for k,v in sim.physical.link_times.items()})
    mark("collect")
mark("shutdown")
rows=[]
failures=[]
for r in reqs:
    state=result["requests"][r["id"]]
    if state["status"]!="completed":
        if ring_cells and state["status"]=="failed":
            failures.append(dict(id=r["id"],arrival_ns=r["arrival_ns"],state=state))
            continue
        print("failed",str(state)[:400])
        raise RuntimeError(r["id"])
    assert state["received_tokens"]==r["output_tokens"]
    metric=state["metrics"]
    if kind=="request":
        first=state["first_token_generated_ns"]
        ttft=first-r["arrival_ns"]
        tpot=(state["compute_complete_ns"]-first)/(r["output_tokens"]-1)
    else:
        ttft,tpot=metric["ttft_ns"],metric["tpot_ns"]
    assert 0<ttft<=metric["e2e_ns"] and tpot>0
    rows.append(dict(id=r["id"],cell=state["cell"],input=r["input_tokens"],output=r["output_tokens"],
                     arrival_ns=r["arrival_ns"],completed_ns=state["completed_ns"],ttft_ms=ttft/1e6,
                     tpot_ms=tpot/1e6,e2e_ms=metric["e2e_ns"]/1e6,slo=ttft<=2e9 and tpot<=2e8))
def stats(key):
    x=sorted(r[key] for r in rows)
    return dict(mean=sum(x)/len(x),p50=x[math.ceil(len(x)*.5)-1],p95=x[math.ceil(len(x)*.95)-1],
                p99=x[math.ceil(len(x)*.99)-1],maximum=x[-1])
slo=sum(r["slo"] for r in rows)
quality=dict(requests=len(rows),completed=counts["completed"],by_cell=Counter(r["cell"] for r in rows),
             input_tokens=sum(r["input"] for r in rows),output_tokens=sum(r["output"] for r in rows),
             slo_count=slo,goodput_rps=slo/duration,ttft_ms=stats("ttft_ms"),tpot_ms=stats("tpot_ms"),
             e2e_ms=stats("e2e_ms"),scope="generation" if kind=="request" else "gateway")
if ring_cells:
    write("failures.json",failures)
    quality.update(requests=len(reqs),failed=len(failures))
    assert len(rows)+len(failures)==len(reqs)
else:
    assert len(quality["by_cell"])==count_cells
write("requests.json",rows)
write("qos.json",quality)
mark("qos_export")
stages["cell_init"]=sum(p["wall_s"] for p in phases if p["phase"]=="cells")
stages["network"]=sum(p["wall_s"] for p in phases if p["phase"]=="physics")
stages["engine"]=stages.pop("construction")-stages["network"]-stages["cell_init"]
assert abs(sum(stages.values())-(last-start))<1e-6 and min(stages.values())>=0
write("profile.json",dict(timeline=kind,seed=seed,pid=os.getpid(),stages=stages,total_s=last-start,
                       communication_log=log_stats,share_imports="--share-imports" in sys.argv,
                       selection=selection if ring_cells else None,
                       preinspect="--no-preinspect" not in sys.argv,
                       startup=phases,network=net,workers=workers,counts=report["counts"],quality=quality))
print("finished",last-start,quality,flush=True)
if list(out.glob("worker-*.json")):
    import hashlib
    def encode(obj):
        return json.dumps(obj,sort_keys=True,separators=(",",":")).encode()
    # Preserve the original JSON array digest without expanding a whole trace in RAM.
    h=hashlib.sha256(b"[")
    for idx,row in enumerate(trace):
        if idx:
            h.update(b",")
        h.update(encode(row))
    h.update(b"]")
    write("digests.json", dict(communication_events=h.hexdigest(),**{
          k:hashlib.sha256(encode(result[k])).hexdigest() for k in
          ("requests","decisions","transfers","compute_completions")}))

