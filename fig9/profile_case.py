"""Fig 9 RR workload probe. Run from repo root, Linux, PYTHONPATH=."""
import time
start=time.perf_counter()
import argparse, json, hashlib, cProfile, pstats, os
from collections import Counter
from pathlib import Path
from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation
from astermind.common.bootstrap import activate
activate()
from astermind.engine.compute.fast_mode.summary import FastSummary
import astermind.engine.simulation as source
assert Path(source.__file__).resolve().is_relative_to(Path.cwd())
print(source.__file__, flush=True)
parser=argparse.ArgumentParser()
parser.add_argument("label")
parser.add_argument("--probe",action="store_true",help="Run the selected WSL diagnostic only")
parser.add_argument("--trace")
parser.add_argument("--cells",type=int,default=16)
parser.add_argument("--limit",type=int,default=168)
parser.add_argument("--profile",action="store_true")
parser.add_argument("--count-events",action="store_true",help="Count executed callbacks by timeline kind")
parser.add_argument("--request-level",action="store_true")
parser.add_argument("--workers",type=int,default=4)
parser.add_argument("--parallel-close",action="store_true")
parser.add_argument("--no-preinspect",action="store_true")
parser.add_argument("--optical", action="store_true")
parser.add_argument("--short", action="store_true", help="Keep two output tokens per request")
parser.add_argument("--shared", action="store_true", help="Enable contention on unchanged fixed links")
parser.add_argument("--no-compact", action="store_true", help="Run Cell with full local communication events")
parser.add_argument("--placement",choices=["engine","auto","cell"],default="auto")
args=parser.parse_args()
args.cache=False  # Keep the field in the timing record for provenance.
live = args.optical or args.shared
if args.no_compact and (not live or args.placement != "cell"):
    parser.error("--no-compact requires a live Cell")
os.environ.pop("FIG9_REUSE_INFO",None)
path=Path(args.trace) if args.trace else next(Path("examples/L3_Quick_Start").glob("*jsonl"))
requests=[json.loads(line) for line in path.read_bytes().splitlines()][:args.limit]
cells=[]; owners=[]; roles={}; links=[]; devices=[]
def owner(name,sats):
    owners.append(dict(id=name,satellites=sats))
def device(sat,name,kind,**extra):
    devices.append(dict(id=name,satellite=sat,kind=kind,**extra))
def link(a,b,bw,delay=200):
    links.append(dict(id=f"l{len(links)}",source=a,target=b,bandwidth_gbps=bw,latency_ns=delay))
owner("ground-resources",["ground"])
device("ground","user","terminal",external_access=True,max_external_links=args.cells)
for i in range(args.cells):
    cid=f"c{i:02}"
    sats=[cid+"a",cid+"b"]
    owner(cid,sats)
    placements=[]
    for j,s in enumerate(sats):
        roles[s]="mixed"
        device(s,s+"sw","switch",capacity_gbps=57600)
        device(s,s+"isl","terminal",external_access=True)
        link(s+"isl",s+"sw",1000)
        for k in range(8):
            g=s+"g"+str(k)
            device(s,g,"gpu")
            link(g,s+"sw",7200)
            placements.append(dict(rank=j*8+k,device=g))
    link(cid+"aisl",cid+"bisl",1000,3336)
    if args.optical:
        links[-1].update(islsim_config={}, distance_km=1.)
    device(sats[0],cid+"gsl","terminal",external_access=True)
    link(cid+"gsl",cid+"asw",1)
    link("user",cid+"gsl",1,2000000)
    cells.append(dict(id=cid,model="configs/model/kimi-k3.json",hardware="configs/hardware/nvidia_h200.yaml",
        hardware_id="nvidia_h200",parallel=dict(tp=8,pp=2),placements=placements,
        ingress_device=cid+"ag0",output_device=cid+"bg0",external_terminals=[cid+"gsl"],
        max_model_len=8192,kv_block_size_tokens=8192,max_batched_tokens=16384,max_requests=64,
        expert_routing_seed=0,prefix_caching=True,enable_chunked_prefill=True,scheduler_adapter="vllm_0_30"))
for i,r in enumerate(requests):
    r.update(cell=cells[i%args.cells]["id"],user_device="user")
    if args.optical or args.short:
        r["output_tokens"] = 2
if args.shared:
    for cell in cells:
        cell["fast_link_contention"] = True
data=dict(physical=dict(cells=owners,satellites=[dict(id=s) for s in [*roles,"ground"]],devices=devices,links=links),
    satellite_roles=roles,ground_owners=["ground"],cells=cells,requests=requests,compute_mode="fast_mode",
    horizon_ns=900*10**9,cell_selection="least_loaded_per_turn",fast_cell_local_history=True,
    output_delivery="first_then_rest",communication=dict(intra_mode="surrogate"))
if args.probe:
    from experiment_probe import run
    run(dict(data,compute_placement=args.placement))
    raise SystemExit
cfg=SimulationConfig.model_validate(dict(data, compute_placement=args.placement,
                                        timeline_granularity="request" if args.request_level else "batch"))
def digest(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(",",":")).encode()).hexdigest()
prepared=time.perf_counter()
print("config ready",prepared-start,flush=True)
stages=os.environ.get("FIG9_STAGE_PROBE")
def mark_phase(phase):
    if os.environ.get("FIG9_MEMORY_PHASE"):
        dest = Path(os.environ["FIG9_MEMORY_PHASE"])
        temp = dest.with_suffix(".tmp")
        temp.write_text(phase)
        temp.replace(dest)

mark_phase("init")
with Simulation(cfg,cell_init_workers=args.workers,preinspect_model=not args.no_preinspect) as sim:
    created=time.perf_counter()
    summary=FastSummary.for_offline(sim,cache_estimates=False)
    if args.count_events:
        events = Counter()
        def observe_event(row):
            name = row["event"]
            events["arrival" if name.startswith("arrival:") else name] += 1
        summary.sinks["event_log"].observe = observe_event
        # Lazy arrivals increment the summary counter directly, bypassing append().
        if not args.request_level and getattr(sim, "_stream_arrivals", False):
            arrive = sim._arrive
            def observe_arrival(request):
                events["arrival"] += 1
                return arrive(request)
            sim._arrive = observe_arrival
    if args.no_compact:
        # Probe only. Keep prediction and phase formation inside the worker.
        # On a shared link there are no fixed completion times to seal.
        for executor in sim.executors.values():
            assert executor.link_contention and executor._admission_fence is not None
            executor._admission_fence = None
    if args.placement == "cell":
        def reject_parent_prediction(*a, **kw):
            raise AssertionError("unexpected compute prediction in Engine")
        for executor in sim.executors.values():
            executor.predictor.estimate=reject_parent_prediction
            executor._price=reject_parent_prediction
            if live:
                executor.pricing.runtime_phases=reject_parent_prediction
    if stages:
        import stage_probe
        host_probe=stage_probe.install_main(sim)
    ready=time.perf_counter()
    print("startup",ready-prepared,"workers",sim.cell_init_workers,flush=True)
    prof=cProfile.Profile()
    if args.profile: prof.enable()
    mark_phase("online")
    t=time.perf_counter(); cpu=time.process_time()
    result=sim.run()
    cpu=time.process_time()-cpu; wall=time.perf_counter()-t
    mark_phase("check")
    if args.profile: prof.disable()
    report=summary.report()
    if args.placement == "cell":
        workers=report["cell_compute"]
        assert len(workers)==len({w["pid"] for w in workers.values()})==args.cells
        assert os.getpid() not in {w["pid"] for w in workers.values()}
        assert sum(w["batches"] for w in workers.values())==report["counts"]["batches"]
        assert report["counts"]["runtime" if live else "cell"]==report["counts"]["batches"]
        assert all(view["pending_request_count"]==0 for view in sim.cell_loads().values())
        assert all(sim.request_view(r["id"])["generated_tokens"]==r["output_tokens"] for r in requests)
        sessions={r.get("session_id") for r in requests if r.get("session_id") is not None}
        assert sum(sim.session_view(s)["completed_turns"] for s in sessions)==sum(
            r.get("session_id") is not None for r in requests)
        assert report["cell_compute"]==summary.report()["cell_compute"], "Engine view issued RPC"
    print("online",wall,report["counts"],flush=True)
    if live:
        view=sim.link_view()
        assert view["version"]>0 and all(x["used_gbps"]==0 for x in view["resources"].values())
        assert result["communication_runtime_stats"]["peak_active_flows"]>1
        print("live allocations",view["version"],"peak flows",
              result["communication_runtime_stats"]["peak_active_flows"],flush=True)
    checked=time.perf_counter()
    mark_phase("close")
    if args.parallel_close:
        from concurrent.futures import ThreadPoolExecutor
        # ServingScheduler.close() is idempotent. Only close independent backends
        # after run and report, retaining normal Simulation cleanup on any error.
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda c:c.close(),sim.cells.values()))
    stopped=time.perf_counter()
closed=time.perf_counter()
mark_phase("export")
states=result["requests"]
out=dict(args=vars(args),source=source.__file__,trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
         config_sha256=digest(data),imports_config=prepared-start,init=ready-prepared,wall=wall,main_cpu=cpu,
         report_and_close=closed-t-wall,summary=report,requests=len(states),status=result["status"],
         completed=sum(r["status"]=="completed" for r in states.values()),
         received=sum(r["received_tokens"] for r in states.values()),
         expected=sum(r["output_tokens"] for r in requests),
         hashes={k:digest(result[k]) for k in ("requests","decisions","transfers","compute_completions","communication_events")})
if stages:
    profiles=[json.loads(p.read_text()) for p in sorted(Path(".").glob("profile-c*.json"))]
    assert len(profiles)==args.cells
    out["probe"]=dict(mode=stages,host_ns=host_probe.times,host_calls=host_probe.calls,
                      startup=result["measurement"]["startup_stages"],cells=profiles,
                      create_s=created-prepared,attach_s=ready-created,check_s=checked-t-wall,
                      stop_cells_s=stopped-checked,cleanup_s=closed-stopped)
if args.count_events:
    out["execution"]=result["measurement"]["request_execution"]
    out["timings"]={r["request_id"]:[r["first_execution_s"].ticks, r["first_token_time_s"].ticks,
                    r["completion_time_s"].ticks, int(states[r["request_id"]]["completed_ticks"])]
                    for r in result["compute_completions"]}
    assert sum(events.values()) == report["omitted_rows"]["event_log"]
    out["timeline_events"] = dict(events.most_common())
    out["communication_trace"] = dict(Counter(row["kind"] for row in result["communication_events"]))
    print("timeline", out["timeline_events"],flush=True)
if args.profile:
    with open(args.label+".txt","w") as f:
        stats=pstats.Stats(prof,stream=f).strip_dirs()
        for order in ("time","cumulative"):
            stats.sort_stats(order).print_stats(65)
if live:
    # Compaction drops purely local trace rows and changes internal serial IDs.
    external = [(row["time_ticks"], row["path"], row["budgets"]) for row in result["communication_events"]
                if row["kind"] == "admit"]
    assert external
    out["external_sha256"]=digest(external)
    out["link_allocations"]=view["version"]
    out["peak_active_flows"]=result["communication_runtime_stats"]["peak_active_flows"]
    out["external_admissions"]=len(external)
Path(args.label+".json").write_text(json.dumps(out,indent=2))
print({k:v for k,v in out.items() if k not in ("summary","timings","probe")},flush=True)
assert out["completed"]==len(requests) and out["received"]==out["expected"] and out["status"]=="completed"
