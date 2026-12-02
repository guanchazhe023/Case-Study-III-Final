"""Measure actual K3 Scheduler RPCs under long, mixed, and multi-turn requests."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter, perf_counter_ns


def run_probe(upstream, path, *, worker_profile, wrap_owner):
    from astermind.engine.cell_events import CellRequest
    from src.serving.request_gen.request_stream import RequestSpec

    import k3_startup
    from k3_symbolic_history import CompactSessionHistory

    options = dict(max_model_len=262144, max_batched_tokens=2048,
                   kv_block_size_tokens=262144, max_requests=64)

    def build(cid, owner=None):
        return k3_startup.make_serving_cell(upstream, True, cid, None, None, lambda _: None,
                                           owner=owner, scheduler_options=options)

    path.mkdir(parents=True, exist_ok=False)
    if worker_profile:
        output = path / "worker-profile"
        output.mkdir()
        os.environ["K3_PROFILE_WORKER_DIRECTORY"] = str(output)
        share_modelinfos = k3_startup.share_modelinfos

        @contextmanager
        def redirect_worker(*args, **kwargs):
            with share_modelinfos(*args, **kwargs):
                launcher = Path(os.environ["ORBITServe_VLLM030_PYTHON"])
                source = launcher.read_text(encoding="utf-8")
                launcher.write_text(source.replace("k3_shared_scheduler.py", "k3_scheduler_profile_worker.py"),
                                    encoding="utf-8")
                yield

        k3_startup.share_modelinfos = redirect_worker

    ready, setup = k3_startup.warm_cells(path, ("a-owner", "b-cell", "c-cell", "d-cell"), build,
                                         workers=1, shared=True)
    if wrap_owner:
        from k3_shared_scheduler import SharedControl

        backend = ready["a-owner"][0].backend
        backend._control_plane = SharedControl(backend._control_plane, None)
    protocol = defaultdict(lambda: defaultdict(list))
    states, timeline, bytes_read = {}, {}, defaultdict(int)
    digest = sha256()
    admission_sizes = ((3840, 179), (283, 113), (8192, 137), (65, 161),
                       (65280, 145), (113, 153), (1536, 129))

    def trace(value):
        digest.update((json.dumps(value, sort_keys=True, separators=(",", ":"),
                                  default=str) + "\n").encode())

    def register_rpc(cid, backend):
        control = backend._control_plane
        original_rpc = control._rpc

        def timed(cmd):
            tick = perf_counter_ns()
            try:
                return original_rpc(cmd)
            finally:
                protocol[cid][cmd[0]].append(perf_counter_ns() - tick)

        control._rpc = timed
        return control

    def add(cid, label, inputs, outputs, now, *, parent=None):
        backend, control, history, requests = states[cid]
        request_id = f"{cid}-{label}"
        namespace = f"{cid}-{label if parent is None else parent}"
        parent_id = None if parent is None else f"{cid}-{parent}"
        request = CellRequest(request_id, now, inputs, outputs, 0, namespace, request_id, parent_id)
        prepared = history.prepare(request)
        if parent_id is not None:
            inspected = control.rpc("inspect_prefix", history.history(namespace, parent_id), inputs)
            trace((cid, "prefix", inspected))
        control.rpc("prepare_history", request_id, prepared)
        backend.add_request(RequestSpec(now, request_id, inputs, outputs))
        requests[request_id] = request

    def read_bytes(cid, control):
        cached = getattr(control, "cached_referenced_bytes", None)
        if cached is None:
            cached = control.rpc("storage_snapshot", True)["referenced_bytes"]
        else:
            bytes_read[cid] += 1
        return cached

    try:
        for cid, (cell, _, _, _) in ready.items():
            backend = cell.backend
            states[cid] = backend, register_rpc(cid, backend), CompactSessionHistory(), {}
            timeline[cid] = dict(batches=0, mixed=0, detected_hit_tokens=0, finished=0, child_added=False)

        t0 = perf_counter()
        for cid in states:
            for n, (inputs, outputs) in enumerate(admission_sizes[:3]):
                add(cid, str(n), inputs, outputs, 0.)

        for index in range(10000):
            now = index / 1000
            activity = False
            for cid, (backend, control, history, requests) in states.items():
                if index in (2, 29):
                    start = 3 if index == 2 else 5
                    for n, (inputs, outputs) in enumerate(admission_sizes[start:start + 2], start=start):
                        add(cid, str(n), inputs, outputs, now)
                if not backend.has_work():
                    continue
                activity = True
                step = backend.plan_step(now)
                if step is None:
                    raise RuntimeError("Native K3 probe stalled before its known-capacity requests completed")
                scheduled = step.schedule.requests
                state = timeline[cid]
                state["batches"] += 1
                state["mixed"] += len({row.phase for row in scheduled}) > 1
                state["detected_hit_tokens"] += sum(row.content_prefix_hit_tokens for row in scheduled)
                after_plan_bytes = read_bytes(cid, control)
                backend.complete_step(step, now + .0001)
                after_complete_bytes = read_bytes(cid, control)
                trace((cid, asdict(step.schedule), [asdict(event) for event in step.kv_cache_events],
                       dict(step.generated_tokens), after_plan_bytes, after_complete_bytes))
                for rid in step.finished_request_ids:
                    request = requests[rid]
                    history.complete(request, request.output_tokens)
                    state["finished"] += 1
                    if rid == f"{cid}-0":
                        add(cid, "follow", request.input_tokens + request.output_tokens + 77,
                            113, now + .0001, parent="0")
                        state["child_added"] = True
            if index > 30 and not activity:
                break
        wall = perf_counter() - t0
        for cid, state in timeline.items():
            if state["finished"] != len(admission_sizes) + 1 or not state["mixed"] or not state["detected_hit_tokens"]:
                raise RuntimeError(f"Native probe did not cover completion, mixture, and KV for {cid}: {state}")

        def stats(values):
            ordered = sorted(values)
            return dict(count=len(values), sum_s=sum(values) / 1e9, median_us=median(values) / 1000,
                        p95_us=ordered[min(len(ordered) - 1, (95 * len(ordered)) // 100)] / 1000)

        result = dict(transport=os.environ.get("ORBITServe_K3_SHARED_TRANSPORT", "pipe"),
                      inline_state=os.environ.get("ORBITServe_K3_SHARED_STATE") == "1",
                      schedule_sha256=digest.hexdigest(), totals=timeline, host_workload_wall_s=wall,
                      inline_byte_reads=bytes_read, initialization=setup,
                      rpc={cell: {command: stats(calls) for command, calls in phases.items()}
                           for cell, phases in protocol.items()})
        (path / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: result[key] for key in ("schedule_sha256", "totals", "host_workload_wall_s")}),
              flush=True)
    finally:
        for cell, host, network, executor in reversed(tuple(ready.values())):
            cell.close()
            network.close()
            host.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker-profile", action="store_true")
    parser.add_argument("--wrap-owner", action="store_true")
    args = parser.parse_args()
    from astermind.common.bootstrap import activate

    run_probe(activate(args.upstream), args.output.resolve(), worker_profile=args.worker_profile,
              wrap_owner=args.wrap_owner)


if __name__ == "__main__":
    main()
