"""Compare disposable profiles against a replay without stage timers."""
from collections import Counter
from pathlib import Path
import argparse
import json
import statistics


def read(folder):
    return json.loads((folder / "window.json").read_text(encoding="utf-8"))


def union_ns(spans):
    stop = elapsed = 0
    for a,b,*_ in sorted(spans):
        assert a <= b
        elapsed += max(0, b-max(a,stop))
        stop = max(stop,b)
    return elapsed


def proportions(times):
    total = sum(times.values())
    assert total > 0 and min(times.values()) >= 0
    return {k: dict(seconds=round(v,6), pct=round(100*v/total,3))
            for k,v in sorted(times.items(),key=lambda item:-item[1])}


def summarize(run, ref):
    for key in ("config_sha256", "trace_sha256", "hashes", "timings", "execution", "completed",
                "received", "expected","timeline_events"):
        assert run[key] == ref[key], key
    assert run["status"] == "completed" and run["received"] == run["expected"]
    for key in ("tokens","content_hit_tokens","scheduler_hit_tokens","peak_kv_bytes"):
        assert run["summary"][key] == ref["summary"][key], key
    p = run["probe"]
    n = len(p["cells"])
    assert n == run["args"]["cells"]
    stages = dict(config=run["imports_config"], init=run["init"], online=run["wall"],
                  check=p["check_s"], close=p["stop_cells_s"], cleanup=p["cleanup_s"])
    host = {k:v/1e9 for k,v in p["host_ns"].items()}
    host["engine_other"] = run["wall"] - sum(host.values())
    all_calls = []
    by_cell = {}
    startup, times, calls = Counter(), Counter(), Counter()
    for cell in p["cells"]:
        key = cell["cell"]
        own = cell["intervals"]
        meta = run["summary"]["cell_compute"][key]
        assert len(own) == meta["messages"]["advance_requests"]
        assert sum(r[3] for r in own) == meta["batches"]
        m = list(cell["marks"].items())
        phases = {name:(b-a)/1e9 for (name,a),(_,b) in zip(m,m[1:])}
        startup.update(phases)
        by_cell[key] = dict(startup_s=phases,init_observed_s=sum(phases.values()),
                            advance_calls=len(own), batches=meta["batches"],
                            elapsed_s=sum(b-a for a,b,_,_ in own)/1e9,
                            cpu_s=sum(x[2] for x in own)/1e9)
        all_calls.extend(own)
        times.update(cell["cpu_ns"])
        calls.update(cell["calls"])
    total_cpu_ns = sum(r[2] for r in all_calls)
    active = union_ns(all_calls)/1e9
    assert sum(r[3] for r in all_calls)==run["execution"]["batches"]
    assert len(all_calls)==run["execution"]["worker_calls"]
    overall = sum(stages.values())
    output = dict(wall_s=overall, online_s=run["wall"], main_cpu_s=run["main_cpu"],
                  lifecycle=proportions(stages), host=proportions(host), host_calls=p["host_calls"],
                  startup_per_cell=proportions({k:v/n for k,v in startup.items()}),
                  observed_init_mean_s=sum(startup.values())/n, by_cell=by_cell,
                  worker_cpu_s=total_cpu_ns/1e9, active_union_s=active,
                  parallelism_on_active_intervals=sum(v["elapsed_s"] for v in by_cell.values())/active,
                  cell_execution_overlap_pct=100*active/run["wall"],
                  grants_with_no_cell_active_s=host["grants"]+host["unpack"]-active,
                  worker_calls=len(all_calls), calls_no_completed_batch=sum(r[3]==0 for r in all_calls),
                  batches_per_call=statistics.mean(r[3] for r in all_calls))
    if p["mode"] == "detail":
        assert calls["vllm_update"] == calls["vllm_schedule"] == calls["formula_other"] == run["execution"]["batches"]
        times["local_other"] = total_cpu_ns - sum(times.values())
        fine = proportions({k:v/1e9 for k,v in times.items()})
        for k,v in fine.items():
            if calls[k]:
                v.update(calls=calls[k], mean_us=round(times[k]/calls[k]/1e3,3))
        groups = {
            "batch_plan":["vllm_schedule","plan_adapter"],
            "kv":["kv_allocate","kv_lookup","kv_free","snapshot"],
            "formula":["attention","ffn","formula_other","batch_inputs"],
            "communication":["comm_price"],
            "feedback":["vllm_update","update_adapter"],
            "local_control":["dispatch","commit","step_stats","admit","batch_timing","local_other"],
            "audit":["device_audit"],
        }
        grouped = {k:sum(times[key] for key in keys)/1e9 for k,keys in groups.items()}
        assert abs(sum(grouped.values()) - total_cpu_ns/1e9)<1e-6
        output.update(detail=fine, groups=proportions(grouped))
    return output


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference",type=Path,default=root/"day_calibration")
    parser.add_argument("folders",nargs="+",type=Path)
    args = parser.parse_args()
    ref = read(args.reference)
    for folder in args.folders:
        output = summarize(read(folder),ref)
        (folder/"stages.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
        print(folder)
        print(json.dumps({k:v for k,v in output.items() if k not in ("by_cell","host_calls")},indent=1))

