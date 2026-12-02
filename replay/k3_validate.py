"""Export a Detailed K3 batch and its Final two-satellite communication inputs."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter


from k3_cell import final_cell


def validation_module(path):
    spec = importlib.util.spec_from_file_location("final_k3_reference_batch", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_detailed(reference, name, rows, output):
    from astermind.engine.compute.batch_executor import RuntimeBatchExecutor
    from astermind.engine.compute.runtime import (
        MidlayerCellConfig,
        create_midlayer_runtime,
        prepare_scheduled_step,
    )
    from astermind.engine.network_host import DeviceCommunicationRuntime, DeviceRuntimeHost
    from src.kernel.kernel_spec import KernelKind

    config = MidlayerCellConfig(
        reference.UPSTREAM, model_file="configs/model/kimi-k3.json",
        hardware_file="configs/hardware/nvidia_h200.yaml", hardware_id="nvidia_h200",
        tensor_parallel_size=8, pipeline_parallel_size=2, data_parallel_size=1,
        sequence_parallel_size=1, scheduler_adapter="vllm_0_30", expert_routing_seed=42,
        compute_mode="midlayer", execution_mode="accelerated", max_model_len=147456,
        max_batched_tokens=16384, max_requests=64, kv_block_size_tokens=768,
    )
    _, execution, _ = create_midlayer_runtime(config, with_scheduler=False)
    execution.runtime_inputs = replace(
        execution.runtime_inputs, model_execution_version="vllm_0_30_0",
        symbolic_forward_source="vllm_0_30_k3_mxfp4_sync",
    )
    step, prompts = reference.make_batch(name, rows, execution, config.kv_block_size_tokens)
    scenario, placements = final_cell()
    topology = scenario.topology()
    host = DeviceRuntimeHost(topology, scenario)
    network = DeviceCommunicationRuntime(host, topology)
    executor = RuntimeBatchExecutor(
        placements[0].cell_id, host.timeline, network.communication_policy, placements,
    )
    completed = []
    execute_workload = execution.execute_workload

    def record_workload(workload, **kwargs):
        graph_path = output.with_suffix(".workload.json")
        rows = [
            dict(id=node.node_id, rank=node.rank, kind=node.kind.value,
                 variant=node.variant, dtype=node.dtype, shape=dict(node.shape),
                 attributes=dict(node.attributes or {}))
            for node in workload.nodes
        ]
        graph_path.write_text(json.dumps(rows, default=str, separators=(",", ":")),
                              encoding="utf-8")
        return execute_workload(workload, **kwargs)

    execution.execute_workload = record_workload
    try:
        start = perf_counter()
        plan = prepare_scheduled_step(execution, step, prompts)
        prepared = perf_counter()
        executor.start_batch(executor.cell_id, step.schedule.step_id, plan, execution,
                             completed.append, token_count=step.schedule.token_count,
                             replica_tokens=(step.schedule.token_count,))
        host.run()
        ended = perf_counter()
        if len(completed) != 1:
            raise RuntimeError("Detailed did not complete the selected batch")
        record, = executor.records
        tasks = []
        for call in plan.calls:
            spec = call.kernel_spec
            row = dict(call_id=call.call_id, rank=call.rank,
                       kernel=dict(kind=spec.kind.value, variant=spec.variant,
                                   dtype=spec.dtype, shape=dict(spec.shape),
                                   attributes=dict(spec.attributes or {})))
            if spec.kind == KernelKind.COMMUNICATION:
                operator = executor._operator(call, execution, step.schedule.step_id)
                row["communication"] = asdict(operator)
            tasks.append(row)
        result = dict(
            case=name, rows=rows, inputs_sha256=sha256(json.dumps(rows).encode()).hexdigest(),
            input_scope="captured batch composition; reconstructed K3 KV coordinates",
            source=execution.runtime_inputs.symbolic_forward_source,
            simulated_s=float(completed[0]), prepare_wall_s=prepared-start,
            execute_wall_s=ended-prepared, placements=[asdict(p) for p in placements],
            detail_calls=record["calls"], tasks=tasks,
        )
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, default=str, separators=(",", ":"))
        print(json.dumps({key: result[key] for key in
                          ("case", "source", "simulated_s", "prepare_wall_s", "execute_wall_s")}),
              flush=True)
    finally:
        network.close()
        host.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--case", default="live-mixed2")
    parser.add_argument("--decode-only", action="store_true",
                        help="Keep the decode rows of the same captured batch")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = validation_module(args.benchmark)
    rows = json.loads(args.corpus.read_text(encoding="utf-8"))[args.case]
    if args.decode_only:
        rows = [row for row in rows if row[0] == "decode"]
    run_detailed(reference, args.case + ("/decode-only" if args.decode_only else ""),
                 rows, args.output)


if __name__ == "__main__":
    main()
