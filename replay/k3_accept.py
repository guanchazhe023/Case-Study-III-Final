"""Run Final's K3 estimator acceptance using captured batches and native KV."""

import argparse
from dataclasses import asdict
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

from k3_cell import fast_cell
from k3_validate import validation_module


def run_fast(reference, corpus, output, repeats=100):
    from astermind.engine.compute.runtime import create_midlayer_runtime

    values = {}
    for reuse in (False, True):
        config, host, network, executor = fast_cell(reference.UPSTREAM, reuse)
        try:
            _, execution, _ = create_midlayer_runtime(config, with_scheduler=False)
            executor.configure(execution, config)
            results = {}
            for name, rows in corpus.items():
                step, prompts = reference.make_batch(name, rows, execution, 768)
                samples = []
                for _ in range(repeats + 1):
                    start = perf_counter()
                    estimate = executor.prepare_batch(step, prompts)
                    communication, _, _ = executor._price(estimate)
                    samples.append((perf_counter() - start) * 1000)
                results[name] = dict(
                    stage_compute_s=estimate.stage_compute_s, communication_s=communication,
                    first_wall_ms=samples[0], median_wall_ms=median(samples[1:]),
                    p95_wall_ms=sorted(samples[1:])[ceil(.95 * repeats) - 1],
                )
            values[str(reuse).lower()] = dict(
                ranges=executor.ranges, cases=results,
                batch_cache=executor.cached_batch.cache_info()._asdict(),
                communication_cache_hits=executor.communication_hits,
            )
        finally:
            network.close()
            host.close()
    output.write_text(json.dumps(values, indent=2), encoding="utf-8")
    for name in corpus:
        for field in ("stage_compute_s", "communication_s"):
            if values["false"]["cases"][name][field] != values["true"]["cases"][name][field]:
                raise AssertionError((name, field))


def run_live_kv(upstream, input_path, output):
    from astermind.engine.cell_events import CellRequest
    from astermind.engine.clock import Time
    from astermind.common.bootstrap import activate

    activate(upstream)
    from astermind.engine.compute.serving import ServingScheduler

    request_rows = json.loads(input_path.read_text(encoding="utf-8-sig"))
    values = {}
    for name, reuse, warm in (("off", False, True), ("on", True, True), ("cold", True, False)):
        config, host, network, executor = fast_cell(upstream, reuse)
        batches, completions = [], []
        cell = None
        try:
            cell = ServingScheduler.create(
                executor.cell_id, host.timeline, config, completions.append, batch_executor=executor,
            )
            executor.configure(cell.execution, config)
            backend = cell.backend
            planned = backend.plan_step

            def record(now):
                step = planned(now)
                if step:
                    batches.append([dict(
                        id=row.request_id, phase=row.phase, q=row.scheduled_tokens,
                        history=row.computed_tokens, hit=row.scheduler_prefix_hit_tokens + row.content_prefix_hit_tokens,
                    ) for row in step.schedule.requests])
                return step

            backend.plan_step = record
            for row in request_rows:
                namespace = row["session_id"]
                parent = row["parent_context_id"]
                if parent and not warm:
                    namespace += "-cold"
                    parent = None
                arrival = Time.from_ns(row["arrival_ns"])
                request = CellRequest(
                    row["id"], float(arrival), row["input_tokens"], row["output_tokens"],
                    0, namespace, row["context_id"], parent,
                )
                host.timeline.schedule(arrival, 0, "k3:validation_arrival",
                                       lambda r=request: cell.submit_ready_request(r))
            started = perf_counter()
            host.run()
            values[name] = dict(
                batches=batches, completions=[asdict(row) for row in completions],
                wall_s=perf_counter()-started, runtime_info=backend.runtime_info,
            )
        finally:
            if cell is not None:
                cell.close()
            network.close()
            host.close()
    output.write_text(json.dumps(values, indent=2, default=str), encoding="utf-8")
    for field in ("batches", "completions"):
        if values["off"][field] != values["on"][field]:
            raise AssertionError(f"KV parity differs for {field}")
    child = request_rows[-1]["id"]
    hits = {name: max((row["hit"] for batch in value["batches"] for row in batch
                      if row["id"] == child), default=0) for name, value in values.items()}
    if not (all(len(value["completions"]) == len(request_rows) for value in values.values())
            and hits["on"] > 0 and hits["cold"] == 0):
        raise AssertionError(f"Native KV fixture failed: {hits}")
    print(json.dumps(hits), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--live-kv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=100, help="timed repetitions after the first quote")
    args = parser.parse_args()
    if args.live_kv:
        if args.upstream is None:
            parser.error("--live-kv requires --upstream")
        run_live_kv(args.upstream, args.live_kv, args.output)
        return
    if not args.benchmark or not args.corpus:
        parser.error("--benchmark and --corpus are required")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    reference = validation_module(args.benchmark)
    run_fast(reference, json.loads(args.corpus.read_text(encoding="utf-8")), args.output, args.repeats)


if __name__ == "__main__":
    main()
