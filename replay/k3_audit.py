"""Compare the K3 quote inventory with the source graph and lowered decode."""

from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from k3_cell import fast_cell
from k3_validate import validation_module


def residual_key(attributes):
    return (attributes["num_blocks"], attributes["block_write_idx"] >= 0,
            attributes["has_delta"], attributes["apply_output_norm"])


def expected_traffic(graph):
    return Counter(
        (row["attributes"]["operation"], tuple(row["attributes"]["participants"]),
         row["attributes"]["bytes"])
        for row in graph if row["kind"] in ("p2p", "collective")
    )


def quoted_traffic(executor, batch):
    program = executor.pricing.program
    transfers = (
        *program.input_transfers, *(t for stage in program.stages for t in stage),
        *(t for boundary in program.boundaries for group in boundary for t in group),
    )
    return Counter(
        (t.operation, t.ranks, t.payload(batch, program.tp)) for t in transfers
        if t.payload(batch, program.tp)
    )


def main(benchmark, mixed_path, decode_path, output):
    reference = validation_module(benchmark)
    from astermind.engine.compute.runtime import create_midlayer_runtime

    mixed = json.loads(mixed_path.read_text(encoding="utf-8"))
    detail = json.loads(decode_path.read_text(encoding="utf-8"))
    capture = [["decode", 1, 111, 96, 0], ["prefill", 512, 0, 512, 0]]
    config, host, network, executor = fast_cell(reference.UPSTREAM, False)
    try:
        _, execution, _ = create_midlayer_runtime(config, with_scheduler=False)
        executor.configure(execution, config)
        stage_residuals = []
        for position, base_rank in enumerate((0, 8)):
            counts = Counter(residual_key(row["attributes"]) for row in mixed
                             if row["rank"] == base_rank and row["variant"] == "kimi_k3_attn_res")
            stage_residuals.append(dict(
                reference_count=sum(counts.values()),
                equal=counts == executor.residual_tasks[position],
                extra=list((executor.residual_tasks[position]-counts).items()),
                missing=list((counts-executor.residual_tasks[position]).items()),
            ))
        step, prompts = reference.make_batch("mixed", capture, execution, 768)
        mixed_estimate = executor.prepare_batch(step, prompts)
        mix_reference = expected_traffic(mixed)
        mix_fast = quoted_traffic(executor, mixed_estimate)
        device_rank = {item["gpu_device_id"]: item["rank"] for item in detail["placements"]}
        decode_reference = Counter(
            (op["operation"], tuple(device_rank[gpu] for gpu in op["participants"]), op["bytes"])
            for task in detail["tasks"] if (op := task.get("communication")) is not None
        )
        step, prompts = reference.make_batch("decode", detail["rows"], execution, 768)
        start = perf_counter()
        decode_estimate = executor.prepare_batch(step, prompts)
        prepared = perf_counter()
        comm, _, strategy = executor._price(decode_estimate)
        ended = perf_counter()
        decode_fast = quoted_traffic(executor, decode_estimate)
        diagnostic = dict(pricing=strategy, prepared_frame=executor.bound_available,
                          communication_plan_stats=dict(executor.fixed.stats),
                          preparation_ms=(prepared-start)*1000, cold_quote_ms=(ended-prepared)*1000)
        try:
            executor.fixed.prepare()
        except Exception as error:
            diagnostic["bind_error"] = str(error)
        result = dict(
            residual=stage_residuals, diagnostic=diagnostic,
            mixed=dict(reference=sum(mix_reference.values()), fast=sum(mix_fast.values()),
                       missing=list((mix_reference-mix_fast).items()), extra=list((mix_fast-mix_reference).items())),
            decode=dict(reference=sum(decode_reference.values()), fast=sum(decode_fast.values()),
                        missing=list((decode_reference-decode_fast).items()),
                        extra=list((decode_fast-decode_reference).items()),
                        detailed_sim_s=detail["simulated_s"], fast_compute_s=decode_estimate.stage_compute_s,
                        fast_comm_s=comm, fast_sim_s=sum(decode_estimate.stage_compute_s)+comm),
            mixed_pp=[
                dict(ranks=ranks, bytes=size, count=count)
                for (op, ranks, size), count in mix_reference.items() if op == "send_recv"
            ],
        )
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if (not all(stage["equal"] for stage in stage_residuals)
                or mix_reference != mix_fast or decode_reference != decode_fast):
            raise AssertionError(f"K3 task inventory differs, see {output}")
    finally:
        network.close()
        host.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("mixed", type=Path)
    parser.add_argument("decode", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.benchmark, args.mixed, args.decode, args.output)
