"""Compare exact request ticks, independent of Python floating-point display."""
import argparse
from collections import Counter
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
EVENTS = ("gateway:replay", "cell:arrival", "request:prefill", "request:decode_complete", "gateway:response")
NAMES = ("prefill", "first_token", "last_token", "gateway")
TICKS_PER_NS = 10**9


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(folder, case, control=None):
    old, new = (read(folder / (name + ".json")) for name in ("batch", "request"))
    archived = read(ROOT / ("events_" + case) / "cell.json")
    assert old["hashes"] == archived["hashes"], "legacy path changed relative to the earlier replay"
    for key in ("trace_sha256", "config_sha256", "requests", "completed", "received", "expected"):
        assert archived[key] == old[key] == new[key], key
    assert new["completed"] == new["requests"] and new["received"] == new["expected"]
    assert new["timeline_events"] == dict.fromkeys(EVENTS, new["requests"])
    assert old["hashes"]["decisions"] == new["hashes"]["decisions"]
    assert old["summary"]["counts"]["batches"] == new["execution"]["batches"]
    for key in ("peak_kv_bytes", "tokens", "scheduler_hit_tokens", "content_hit_tokens"):
        assert old["summary"][key] == new["summary"][key], key
    for worker in new["summary"]["cell_compute"].values():
        assert not (set(worker["messages"]) & {"plan_step", "complete_step", "complete_for_resume"})
    assert new["timings"].keys() == old["timings"].keys()
    assert len(new["timings"]) == new["requests"]
    deltas = {name: Counter(new["timings"][rid][i] - t[i] for rid, t in old["timings"].items())
              for i, name in enumerate(NAMES)}
    assert deltas["prefill"] == {0: new["requests"]}
    if case == "static":
        assert old["hashes"]["compute_completions"] == new["hashes"]["compute_completions"]
        assert deltas["gateway"] == {32*TICKS_PER_NS: new["requests"]}
    elif control:
        other = read(control / "control.json")
        assert other["config_sha256"] == new["config_sha256"]
        assert other["hashes"]["compute_completions"] == new["hashes"]["compute_completions"]
        for rid, t in new["timings"].items():
            assert t[:3] == other["timings"][rid][:3]
            assert t[-1] - other["timings"][rid][-1] == 32*TICKS_PER_NS
    def report(run):
        workers = run["summary"]["cell_compute"].values()
        return dict(events=sum(run["timeline_events"].values()), wall_s=run["wall"],
                    startup_s=run["init"], main_cpu_s=run["main_cpu"],
                    rpc_after_bind=sum(sum(w["messages"].values()) for w in workers),
                    last_gateway_ticks=str(max(t[3] for t in run["timings"].values())))
    return dict(requests=new["requests"], tokens=new["received"], batches=new["execution"]["batches"],
                batch=report(old), request=report(new), online_speedup=old["wall"]/new["wall"],
                decisions_equal=True, tokens_and_kv_equal=True, prior_batch_reproduced=True,
                compute_equal=old["hashes"]["compute_completions"] == new["hashes"]["compute_completions"],
                compute_equal_with_same_intra_policy=True if case == "static" or control else None,
                delta_ns_histogram={k: {str(x / TICKS_PER_NS): v for x, v in hist.items()}
                                    for k, hist in deltas.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["static", "optical"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--control", type=Path)
    args = parser.parse_args()
    diff = compare(args.folder, args.case, args.control)
    payload = json.dumps(diff, indent=2)
    (args.folder / "comparison.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)

