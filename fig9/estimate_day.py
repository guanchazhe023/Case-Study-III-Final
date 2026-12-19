"""Wall-time planning only. Use measured WildChat throughput, never simulated latency."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUNDLES = ROOT.parents[2] / "OrbitServe"


def trace_counts(path):
    n = output = prompt = long = over_tokens = 0
    with path.open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            n += 1
            output += row["output_tokens"]
            prompt += row["prompt_tokens"]
            if row["output_tokens"] + row["prompt_tokens"] > 8192:
                long += 1
                over_tokens += row["output_tokens"]
    return dict(requests=n, output_tokens=output, prompt_tokens=prompt,
                over_8192=long, output_tokens_in_overlength_requests=over_tokens)


def estimate(sample, traces, tasks):
    assert sample["completed"] == sample["requests"] and sample["received"] == sample["expected"]
    fixed = sum(sample[k] for k in ("imports_config", "init", "report_and_close"))
    per_token = sample["wall"] / sample["received"]

    def seconds(dataset, load):
        return fixed + per_token * traces[dataset]["output_tokens"] * int(load)

    cases = {key: [round(seconds(key, i) / 3600, 2) for i in range(1, 6)] for key in traces}
    unique = {r["task_id"]: r for r in tasks}
    combinations = {(r["energy_scenario"], r["dataset"], r["hardware"], r["load_multiplier"])
                    for r in tasks}
    assert len(unique) == 194 and len(combinations) == 40
    for r in tasks:
        assert int(r["offered_requests"]) == traces[r["dataset"]]["requests"] * int(r["load_multiplier"])
    fixed_weights = sum(seconds(r["dataset"], r["load_multiplier"]) for r in unique.values())
    # Three one-hot baselines already belong to each weight grid.
    def grid_runs(energy):
        return (6 if energy == "normal" else 26) + 1  # plus Round Robin
    runs = sum(grid_runs(energy) for energy, *_ in combinations)
    grid = sum(grid_runs(energy) * seconds(dataset, load)
               for energy, dataset, _, load in combinations)
    return dict(sample_requests=sample["requests"], sample_output_tokens=sample["received"],
                online_wall_s=sample["wall"], fixed_wall_s=fixed,
                output_tokens_per_wall_s=1/per_token, hourly_budget_1x_to_5x=cases,
                serial_days_prior_weights=round(fixed_weights / 86400, 2),
                unique_prior_runs=len(unique), grid_plus_rr_runs=runs,
                serial_days_grid_plus_rr=round(grid / 86400, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path.home() / "Downloads/fig9_plotted_results.csv")
    parser.add_argument("--bundles", type=Path, default=BUNDLES)
    parser.add_argument("--window", type=Path, default=ROOT / "day_calibration/window.json")
    args = parser.parse_args()
    traces = {
        "WildChat": trace_counts(args.bundles / "wildchat/bundles/2023-05/month_compressed_day/session_requests.jsonl"),
        "ShareChat": trace_counts(args.bundles / "sharechat/bundles/chatgpt_123c_all_work_weekday/session_requests.jsonl"),
    }
    with args.csv.open(encoding="utf-8-sig") as src:
        tasks = list(csv.DictReader(src))
    report = {"traces": traces, "assumptions": [
        "H200 PP2 TP8 Round Robin, 16 Cells, static links, no energy constraints, one simulation at a time.",
        "Constant output tokens per wall second across hardware, load and scheduler is a sensitivity scenario only.",
        "Includes startup once per case. Assumes all long prompts can run. No B300 or full-day measurement.",
    ]}
    for label, path in [("quick_start", ROOT / "verified_request_static/request.json"),
                        ("full_window", args.window)]:
        report[label] = estimate(json.loads(path.read_text(encoding="utf-8")), traces, tasks)
    print(json.dumps(report, indent=2))

