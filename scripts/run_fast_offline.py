"""Run one complete V1 Fast config in offline request-summary mode.

Run from the checkout root with PYTHONPATH=. and the ordinary native vLLM
environment. Supply a complete SimulationConfig, including requests and paths
valid from the current directory. No model, topology or KV settings are added.
A missing summary.json means the output directory is incomplete.
"""
from argparse import ArgumentParser
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter


def write_rows(folder, name, rows):
    count = 0
    with gzip.open(folder / (name + ".jsonl.gz"), "wt", encoding="utf-8", compresslevel=1) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            count += 1
    return count


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path, help="New result directory")
    parser.add_argument("--keep-hops", action="store_true", help="Keep individual orbital hop observations")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    started = perf_counter()
    from astermind.builder.config import SimulationConfig
    from astermind.engine.simulation import Simulation
    from astermind.engine.compute.fast_mode.summary import FastSummary
    raw = args.config.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    cfg = SimulationConfig.model_validate(json.loads(raw))
    del raw
    if (cfg.compute_mode != "fast_mode" or cfg.migrations
            or any(cell.deployment != "colocated" for cell in cfg.cells)):
        parser.error("This summary requires Fast Mode, colocated Cells and no migrations")
    args.output.mkdir(parents=True, exist_ok=False)
    with Simulation(cfg) as sim:
        summary = FastSummary.for_offline(sim, keep_hops=args.keep_hops)
        ready = perf_counter()
        result = sim.run()
        ended = perf_counter()
        report = summary.report()
    hits = report.pop("scheduler_hit_tokens")
    content = report.pop("content_hit_tokens")
    counts = Counter()
    def requests():
        for rid, state in result["requests"].items():
            counts[state["status"]] += 1
            yield dict(request_id=rid, state=state, scheduler_hit_tokens=hits.get(rid, 0),
                       content_hit_tokens=content.get(rid, 0))
    written = {"requests": write_rows(args.output, "requests", requests())}
    for key in ("decisions", "transfers", "compute_completions", "communication_events"):
        written[key] = write_rows(args.output, key, result[key])
    success = (result["status"] == "completed" and counts["completed"] == len(cfg.requests)
               and written["requests"] == len(cfg.requests))
    document = dict(format="fast-request-summary-v1", timeline_playback=False,
                    config_sha256=digest, status=result["status"], all_completed=success,
                    request_counts=dict(counts), rows=written, simulation=report,
                    scheduler_hit_tokens=sum(hits.values()), content_hit_tokens=sum(content.values()),
                    setup_wall_s=ready-started, simulation_and_result_wall_s=ended-ready,
                    close_and_export_wall_s=perf_counter()-ended)
    path = args.output / "summary.json"
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)
    print(json.dumps(dict(status=result["status"], requests=dict(counts), summary=str(path))))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
