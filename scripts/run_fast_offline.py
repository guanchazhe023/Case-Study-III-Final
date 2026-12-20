"""Run a compiled Fast scenario with Midlayer timing in offline summary mode.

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
import sys
from pathlib import Path
from time import perf_counter


def write_rows(folder, name, rows):
    count = 0
    with gzip.open(folder / (name + ".jsonl.gz"), "wt", encoding="utf-8", compresslevel=1) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            count += 1
    return count


def describe_run(cfg):
    """Report parsed defaults without serializing the workload or topology."""
    effective = cfg.routing.policy
    legacy = cfg.communication.routing_policy
    declared = "routing_policy" in cfg.communication.model_fields_set
    notices = []
    if declared and effective != legacy:
        notices.append(f"Device routing uses routing.policy={effective}. "
                       f"communication.routing_policy={legacy} does not override it.")
    return dict(
        routing_policy=effective,
        routing_source="routing.policy" if "policy" in cfg.routing.model_fields_set else "default",
        communication_routing_policy=legacy if declared else None,
        cell_selection=(cfg.cell_selection if isinstance(cfg.cell_selection, str)
                        else cfg.cell_selection.model_dump(mode="json")),
        output_delivery=cfg.output_delivery,
        fast_cell_local_history=cfg.fast_cell_local_history,
        declared_formation_links=len(cfg.fast_formation_distances_km),
        orbital_frames=bool(cfg.fast_orbital_route_frames),
        prepared_device_frames=bool(cfg.fast_device_route_frames),
        cells=[cell.model_dump(mode="json", include={"id", "hardware_id", "model", "parallel",
                                                    "max_requests", "max_batched_tokens",
                                                    "prefix_caching", "wide_ep_enabled"})
               for cell in cfg.cells],
        warnings=notices,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path, help="New result directory")
    parser.add_argument("--keep-hops", action="store_true", help="Keep individual orbital hop observations")
    parser.add_argument("--compress-trace", action="store_true", help="Store the communication log losslessly in compressed chunks")
    startup = parser.add_mutually_exclusive_group()
    startup.add_argument("--share-cpu-imports", action="store_true", default=None,
                         help="Require case-local CPU sharing (automatic on eligible multi-Cell Linux runs)")
    startup.add_argument("--no-share-cpu-imports", action="store_false", dest="share_cpu_imports",
                         help="Start separate native worker interpreters")
    startup.add_argument("--no-preinspect", action="store_true", help="Inspect the model independently in each worker")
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
    settings = describe_run(cfg)
    settings.update(requested_compute_mode=cfg.compute_mode, compute_mode=cfg.compute_mode,
                    detail_prediction_method="midlayer",
                    fast_operator_model="midlayer_calibrated_operator_graph")
    print("Fast uses Midlayer calibration with approximate operator services for similar shapes.",
          file=sys.stderr)
    settings.update(preinspect_model=not args.no_preinspect, share_cpu_imports=args.share_cpu_imports,
                    compress_trace=args.compress_trace)
    for message in settings["warnings"]:
        print("Warning. " + message, file=sys.stderr)
    args.output.mkdir(parents=True, exist_ok=False)
    with Simulation(cfg, preinspect_model=not args.no_preinspect, share_cpu_imports=args.share_cpu_imports) as sim:
        settings["share_cpu_imports"] = sim.share_cpu_imports
        settings["routing_policy"] = sim.host.spec.routing_policy
        summary = FastSummary.for_offline(sim, keep_hops=args.keep_hops,
                                          compress_trace=args.compress_trace)
        ready = perf_counter()
        result = sim.run()
        settings.update(timeline_granularity=result["measurement"]["timeline_granularity"],
                        output_delivery=result["measurement"]["output_delivery"])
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
                    settings=settings, config_sha256=digest, status=result["status"], all_completed=success,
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
