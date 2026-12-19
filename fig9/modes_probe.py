"""Single-Cell native mode comparison in the isolated archive made by run_wsl.py."""
import json
import os
import traceback
from collections import Counter
from pathlib import Path
from stage_probe import Sections, clock


def attach(control, compute, mode):
    global work, steps
    work, steps = Sections(clock), []
    inventory = Counter()
    for method in ("plan_step", "complete_step"):
        work.wrap(control, method, method)
    if mode == "detail":
        from astermind.engine.compute import runtime
        work.wrap(runtime, "prepare_scheduled_step", "build")
        work.wrap(compute.execution, "predict_local_plan", "compute")
        predict_plan = compute.execution.predict_local_plan
        def observe_plan(plan):
            inventory.clear()
            for call in plan.calls:
                spec = call.kernel_spec
                key = str(spec.kind.value) + "/" + str(getattr(spec, "variant", ""))
                if getattr(spec, "variant", "") == "elementwise":
                    key += "/" + str(spec.attributes.get("operation")) + "/" + str(spec.dtype) + "/" + str(dict(spec.shape))
                inventory[key] += 1
            return predict_plan(plan)
        compute.execution.predict_local_plan = observe_plan
        work.wrap(compute, "_local_plans", "communication")
    else:
        work.wrap(compute.predictor, "estimate", "compute")
        if compute.network:
            work.wrap(compute.network, "price", "communication")
            work.wrap(compute.network, "runtime_plan", "communication")
    work.wrap(compute, "predict", "schedule_and_pack")
    original = compute.predict

    def predict(step):
        before = work.times.copy()
        result = original(step)
        phases=[(r.phase,r.scheduled_tokens,r.computed_tokens) for r in step.schedule.requests]
        row = dict(tokens=step.schedule.token_count, calls=len(getattr(result, "calls", {})),
                   ns=work.times-before,rows=phases)
        if mode == "detail":
            row["kernels"] = dict(inventory)
        else:
            row.update(stage_compute_s=result.stage_compute_s, communication_s=result.communication_s)
            if compute.network and not compute.network.live:
                program = compute.network.pricing.program
                row["stage_transfers"] = [dict(Counter(
                    t.role for t in stage if t.payload(result,program.tp))) for stage in program.stages]
                row["layers"] = len(compute.predictor.layers)
        steps.append(row)
        return result
    compute.predict = predict


def save():
    if "work" in globals():
        Path(f"worker-{os.getpid()}.json").write_text(json.dumps(
            dict(calls=work.calls, ns=work.times, steps=steps)))


def instrument():
    if Path(".git").exists() or not Path("profile_case.py").exists():
        raise RuntimeError("instrument only a disposable archive")
    path = Path("astermind/engine/compute/upstream/src/serving/backend/vllm_scheduler_process.py")
    source = path.read_text()
    for anchor, addition in [
        ('            cell_compute = {"fast": CellCompute, "detail": DetailCompute}[mode](config, control_plane, paths)',
         "            import experiment_probe\n            experiment_probe.attach(control_plane, cell_compute, mode)"),
        ('        elif name == "close":', '            if cell_compute is not None:\n                experiment_probe.save()')]:
        assert source.count(anchor) == 1
        source = source.replace(anchor, anchor + "\n" + addition)
    compile(source, str(path), "exec")
    path.write_text(source)


def measure(data, mode, model, row, tokens):
    from astermind.builder.config import SimulationConfig
    from astermind.engine.simulation import Simulation
    from astermind.engine.compute.fast_mode.summary import FastSummary
    request = mode == "request"
    cell = dict(data["cells"][0], prefix_caching=request, fast_link_contention=mode=="shared")
    if model in ("qwen","qwen8"):
        cell.update(model="configs/model/qwen3-8b.json" if model=="qwen8" else "configs/model/qwen3-4b.json", parallel=dict(tp=2),
                    placements=cell["placements"][:2], output_device="c00ag0",
                    kv_block_size_tokens=16, num_kv_blocks=512, expert_routing_seed=None)
    if model=="qwen8":
        cell.update(max_model_len=4096,max_requests=32,max_batched_tokens=4096)
    req = {k:v for k,v in row.items() if request or k not in ("context_id","session_id","parent_context_id")}
    req["output_tokens"] = tokens
    settings = dict(data, cells=[cell], requests=[req], timeline_granularity="request" if request else "batch")
    if not request:
        settings.update(cell_selection="least_loaded",fast_cell_local_history=False,output_delivery="by_batch")
    if mode in ("midlayer","roofline"):
        settings.update(compute_mode="detail_mode",detail_prediction_method=mode)
    cfg = SimulationConfig.model_validate(settings)
    rec = dict(mode=mode, model=model, tokens=tokens, prompt=req["input_tokens"], pid=os.getpid())
    t = clock()
    with Simulation(cfg, cell_init_workers=1) as sim:
        rec["init_s"] = (clock()-t)/1e9
        rec["shared_links"] = sim.host.shared_links
        print("initialized", rec, flush=True)
        summary = FastSummary.for_offline(sim, cache_estimates=False) if request else None
        scheduler = next(iter(sim.cells.values()))
        plane = scheduler.backend._control_plane
        h = Sections(clock)
        host_run = sim.host.run
        def loop(*args, **kwargs):
            h.wrap(plane, "_rpc", "rpc")
            t0 = clock()
            result = host_run(*args, **kwargs)
            rec.update(loop_ns=clock()-t0, rpc_ns=h.times["rpc"], rpc_calls=h.calls["rpc"])
            return result
        sim.host.run = loop
        bind = scheduler.bind_cell_compute
        def timed_bind(*args, **kwargs):
            t0 = clock()
            result = bind(*args, **kwargs)
            rec["bind_ns"] = clock()-t0
            return result
        scheduler.bind_cell_compute = timed_bind
        begin = clock()
        result = sim.run()
        rec.update(run_ns=clock()-begin, status=result["status"], worker=scheduler.cell_worker.cell_compute_pid,
                   batches=scheduler.cell_worker.cell_batches, timeline=result["measurement"]["timeline_granularity"],
                   output_tokens=sim.request_view(req["id"])["generated_tokens"],
                   method=scheduler.detail_config.compute_mode if scheduler.detail_config else "fast_mode")
        assert rec["worker"]!=os.getpid() and rec["status"]=="completed" and rec["output_tokens"]==tokens
        rec["simulated_e2e_ns"] = result["requests"][req["id"]]["metrics"]["e2e_ns"]
        if summary is not None:
            rec["counts"]=summary.report()["counts"]
        else:
            rec.update(events=Counter(r["event"].split(":")[0] for r in result["event_log"]),
                       communication_events=len(result["communication_events"]),
                       simulated_e2e_ns=result["requests"][req["id"]]["metrics"]["e2e_ns"])
    rec["worker_profile"] = json.loads(Path(f"worker-{rec['worker']}.json").read_text())
    assert len(rec["worker_profile"]["steps"]) == rec["batches"]
    return rec


def run(data):
    instrument()
    results = []
    # Keep a short complete turn, including decode, within the H200 FA3 domain.
    probe = os.getenv("FIG9_PROBE","modes")
    row = data["requests"][0] if probe in ("prefill","qwen8") else next(
        r for r in data["requests"] if r["input_tokens"]<=128
        and 4<=r["output_tokens"]<=6 and not r.get("parent_context_id"))
    def attempt(mode, model="kimi", tokens=row["output_tokens"]):
        print("starting",model,mode,flush=True)
        try:
            rec = measure(data,mode,model,row,tokens)
        except Exception:
            rec = dict(model=model,mode=mode,prompt=row["input_tokens"],tokens=tokens,
                       error=traceback.format_exc()[-3000:])
            print(rec["error"][-1100:],flush=True)
        results.append(rec)
        Path("probe.json").write_text(json.dumps(results,indent=2))
        print("result",str(rec)[:420],flush=True)
        return "error" not in rec
    if probe=="qwen8":
        prompt, output = int(os.environ["FIG9_PROMPT"]), int(os.environ["FIG9_OUTPUT"])
        row=dict(id="qwen8-test",cell=data["cells"][0]["id"],user_device="user",arrival_ns=10**9,
                 input_tokens=prompt,input_bytes=4*prompt,output_tokens=output,output_bytes_per_token=4)
        row.update(session_id="q8",context_id=row["id"])
        for mode in ("request","shared","midlayer","roofline"):
            attempt(mode,model="qwen8",tokens=output)
        return
    if probe=="prefill":
        for mode in ("midlayer","roofline"):
            attempt(mode,tokens=2)
        return
    if probe=="links":
        attempt("shared")
        return
    detailed = attempt("midlayer")
    if not detailed:
        attempt("roofline")
    fast = attempt("fast")
    attempt("request")
    if not (detailed and fast):
        for mode in ("midlayer","fast"):
            attempt(mode, "qwen")

