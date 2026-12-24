"""Measure compiled service errors against independent Midlayer execution.

Run with python -m tests.scripts.check_operator_programs. Report construction
and hit times separately. This does not time vLLM or packet delivery.
"""
import argparse
import json
from time import perf_counter

from tests.unit.runtime.test_fast_programs import batch, configuration, evaluate, runtime


def probes():
    for length in (1, 8, 64, 127, 128, 257, 512, 1024):
        yield "prefill", ((length, 0),), ((length, 0),)
    for length, delta in ((1, 123), (255, 0), (512, 119), (1024, 120),
                          (4096, 493), (8192, 980), (32768, 3500)):
        yield "decode", ((0, length),), ((0, length+delta),)
    for length in (16, 64, 256):
        yield "chunk", ((length, 512),), ((length, 512+min(55, length)),)
        yield "mixed", ((0, 640), (length, 0)), ((0, 755), (length, 0))
    yield "decode", ((0, 512), (0, 1024)), ((0, 614), (0, 1141))
    yield "mixed", ((0, 512), (0, 8192), (32, 128)), ((0, 615), (0, 9124), (32, 200))


def projection_probes():
    for count in (1, 4):
        for start, end in ((512, 767), (2048, 3071), (8192, 12287), (32768, 40959)):
            yield "decode", ((0, start),) * count, ((0, end),) * count
            yield "decode", ((0, end),) * count, ((0, start),) * count
    # Include both held-out lengths and discontinuities at aligned M.
    for source, target in ((251, 249), (257, 270), (264, 267), (513, 535), (520, 539),
                           (1190, 1203), (63, 62), (132, 135), (34, 33), (63, 64),
                           (124, 121), (127, 128), (129, 136), (249, 256), (257, 272),
                           (370, 382), (497, 512), (513, 544), (961, 992)):
        yield "prefill", ((source, 0),), ((target, 0),)
    for source, target, kv in ((65, 68, 128), (253, 249, 512), (500, 511, 640)):
        yield "chunk", ((source, kv),), ((target, kv),)
    for source, target, kv in ((260, 270, 128), (303, 292, 0), (257, 271, 128)):
        yield "mixed", ((0, 512), (source, kv)), ((0, 512), (target, kv))


def measure(cfg, *, project=False):
    ref, worker = runtime(cfg, False), runtime(cfg, True)
    owners = {("main", rank): "s" for rank in range(cfg.tensor_parallel_size * cfg.pipeline_parallel_size)}
    results = []
    for i, (role, calibration, target) in enumerate(projection_probes() if project else probes()):
        a, b = batch(2*i, calibration), batch(2*i+1, target)
        if project:
            a.embedding_token_source = b.embedding_token_source = "vllm_length_only_simulation"
        start = perf_counter()
        evaluate(worker, a, owners, fast=True)
        build = perf_counter() - start
        expected, _ = evaluate(ref, b, owners)
        start = perf_counter()
        actual, hit = evaluate(worker, b, owners, fast=True)
        elapsed = perf_counter() - start
        if worker.model.num_experts and hit:
            raise AssertionError("routed steps must run native expert routing")
        if not worker.model.num_experts and calibration == target and not hit:
            raise AssertionError("identical dense input did not reuse its program")
        if expected <= 0 or actual <= 0:
            raise ValueError("non-positive service time")
        row = dict(model=cfg.model_file, hardware=cfg.hardware_id,
                   tp=cfg.tensor_parallel_size, pp=cfg.pipeline_parallel_size,
                   ep=cfg.enable_expert_parallel, role=role, seed=calibration, target=target,
                   detail_s=expected, fast_s=actual, error=abs(actual/expected-1),
                   initial_ms=build*1000, target_ms=elapsed*1000, hit=hit)
        print(json.dumps(row), flush=True)
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3-8b")
    parser.add_argument("--hardware", default="nvidia_h200")
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--ep", action="store_true")
    parser.add_argument("--project", action="store_true", help="vary query length and decode context")
    args = parser.parse_args()
    results = measure(configuration(args.model, args.hardware, args.tp, args.pp, args.ep), project=args.project)
    # Changed shapes must be repriced. Routed workloads cannot bypass routing.
    if not all(r["error"] <= .05 for r in results) or sum(r["error"] for r in results) / len(results) > .02:
        raise SystemExit("kernel accuracy check failed")


if __name__ == "__main__":
    main()
