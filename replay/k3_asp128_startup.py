"""Validate readiness of the declared ASPLOS 128-Cell K3 deployment."""

import argparse
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import resource
from time import perf_counter

from k3_startup import make_serving_cell, warm_cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--compute-physical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    from astermind.common.bootstrap import activate

    upstream = activate(args.upstream)
    raw = args.scenario.read_bytes()
    scene = json.loads(raw)
    cells = scene["cells"]
    raw_physical = args.compute_physical.read_bytes()
    physical = {row["id"]: row for row in json.loads(raw_physical)["cells"] if row["id"] != "ground"}
    ids = {row["id"] for row in cells}
    if len(cells) != 128 or len(ids) != 128 or set(physical) != ids:
        raise ValueError("128 declared Cell deployments are required")
    geometry = ("max_model_len", "max_batched_tokens", "max_requests")
    variants = Counter(tuple(cell[name] for name in geometry) for cell in cells)
    if len(variants) != 1:
        raise ValueError("shared startup currently requires identical Scheduler geometry")
    options = dict(zip(geometry, next(iter(variants)), strict=True))
    options["kv_block_size_tokens"] = options["max_model_len"]
    for cell in cells:
        cid = cell["id"]
        if (cell["hardware_id"], cell["model"], cell["parallel"], len(physical[cid]["satellites"])) != (
                "nvidia_h200", "configs/model/kimi-k3.json", {"tp": 8, "pp": 2}, 2):
            raise ValueError(f"unsupported K3 readiness geometry for {cid}")
        placements = {row["rank"]: row["device"] for row in cell["placements"]}
        if (len(placements) != 16 or set(placements) != set(range(16))
                or len(set(placements.values())) != 16
                or any(not placements[rank].startswith(physical[cid]["satellites"][rank // 8] + "-")
                       for rank in range(16))):
            raise ValueError(f"rank/satellite membership mismatch for {cid}")
    output = args.output.resolve()
    output.mkdir(parents=True)

    def build(cid, owner=None):
        return make_serving_cell(upstream, True, cid, None, None, lambda _: None,
                                 owner=owner, scheduler_options=options)

    started = perf_counter()
    ready, startup = warm_cells(output, ids, build, workers=1, shared=True)
    try:
        from src.serving.request_gen.request_stream import RequestSpec

        owner = next(iter(ready.values()))[0].backend._control_plane
        with Path(f"/proc/{owner._process.process.pid}/status").open() as status:
            memory = {line.split(":")[0]: int(line.split()[1]) for line in status
                      if line.startswith(("VmHWM:", "VmRSS:"))}
        first, last = (ready[cid][0].backend for cid in (min(ids), max(ids)))
        for backend, label, length in ((first, "a", 512), (last, "b", 1024)):
            backend.add_request(RequestSpec(0., label, length, 2, 0))
        observed = []
        for backend in (first, last):
            batches = []
            now = 0.
            while backend.has_work() and now < 1:
                step = backend.plan_step(now)
                now += .1
                batches.extend((row.request_id, row.phase, row.scheduled_tokens)
                               for row in step.schedule.requests)
                backend.complete_step(step, now)
            observed.append(batches)
        for batches, label, length in zip(observed, ("a", "b"), (512, 1024), strict=True):
            prefill = sum(tokens for _, phase, tokens in batches if phase == "prefill")
            if {item[0] for item in batches} != {label} or prefill != length:
                raise RuntimeError(f"prepared Scheduler {label} did not isolate its prefill: {batches}")
        if any(ready[cid][0].backend.has_work() for cid in ids):
            raise RuntimeError("unexpected work after the readiness probe")
        result = dict(
            scope="declared Cell and TP placements, native Scheduler readiness and isolated batches",
            source_sha256=sha256(raw).hexdigest(), physical_sha256=sha256(raw_physical).hexdigest(),
            ready_cells=sorted(ready),
            configuration=options, native_kv_blocks=first.config.num_kv_blocks,
            worker_peak_rss_kib=memory["VmHWM"],
            parent_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            probe_batches=observed, elapsed_s=perf_counter()-started, **startup,
        )
        (output/"readiness.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k:v for k,v in result.items() if k != "ready_cells"}), flush=True)
    finally:
        for cell, host, network, _ in reversed(tuple(ready.values())):
            cell.close()
            network.close()
            host.close()


if __name__ == "__main__":
    main()
