"""Run exact route and Cell-score differentials on real ShareChat query inputs."""

import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter


def load(path, name):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def response(module, router, query):
    try:
        return dict(ok=True, result=router.run_command(query))
    except module.RouteUnavailable as error:
        tick = router.next_boundary(query["time_s"])
        return dict(ok=True, result=dict(status="no_route", reason=str(error),
                                         retry_at_s=tick if tick < router.horizon_s else None))


def real_queries(trace, start_s, end_s, gateways):
    queries = defaultdict(list)
    prompts = []
    with trace.open() as rows:
        for index, line in enumerate(rows):
            if index % 11:
                continue
            row = json.loads(line)
            at = row["arrival_time_s"]
            if not start_s <= at < end_s:
                continue
            base = dict(gateway=row["gateway_id"], time_s=at, bytes=row["input_bytes"])
            queries["nearest"].append(dict(base, action="upload", policy="nearest"))
            queries["score_preview"].append(dict(base, action="preview_upload", summary_only=True))
            cell = f"cell-{index % 128:03d}"
            queries["fixed_upload"].append(dict(base, action="upload", policy="state_aware", fixed_cell_id=cell))
            if row["output_tokens"] > 0:
                first = row["output_bytes"] // row["output_tokens"]
                for delay, payload in ((20, first), (200, row["output_bytes"] - first)):
                    queries["return"].append(dict(base, action="return", cell_id=cell, bytes=payload,
                                                  time_s=min(math.nextafter(end_s, start_s), at + delay)))
            if index % 121 == 0:
                prompts.append(row["prompt_tokens"])
            if index % 1980 == 0:
                queries["full_preview"].append(dict(base, action="preview_upload"))
    for stamp in range(int(start_s), int(end_s), 60):
        gateway = gateways[(stamp // 60) % len(gateways)]
        for delta in (-0.001, 0.0, 0.0499, 0.05, 1.9999, 2.0):
            at = stamp + delta
            if at < start_s:
                continue
            base = dict(gateway=gateway, time_s=at, bytes=2_000_000)
            queries["boundaries"].append(dict(base, action="upload", policy="nearest"))
            queries["boundaries"].append(dict(base, action="preview_upload", summary_only=True))
    return queries, prompts


def route_differential(old, new, offline, trace, start_s, end_s, n_passes):
    modules = old, new
    a, b = tuple(module.RouteFrames(offline, start_s, end_s) for module in modules)
    queries, prompts = real_queries(trace, start_s, end_s, sorted(a.gateways))
    if not queries or not prompts:
        raise ValueError("probe workload must overlap the offline data")
    receipts = {}
    score_probes = []
    for label, items in queries.items():
        checked = sha256()
        statuses = defaultdict(int)
        for index, query in enumerate(items):
            before, after = response(old, a, query), response(new, b, query)
            if before != after:
                raise AssertionError((label, query, before, after))
            state = before["result"].get("status", "available")
            statuses[state] += 1
            checked.update(json.dumps(before, separators=(",", ":"), allow_nan=False).encode("utf-8"))
            if label == "score_preview" and index % 9 == 0 and state == "available":
                score_probes.append(before["result"]["candidates"])
        wall = [[], []]
        for which in [index for _ in range(n_passes) for index in (0, 1, 1, 0)]:
            module = modules[which]
            router = module.RouteFrames(offline, start_s, end_s)
            started = perf_counter()
            for query in items:
                json.dumps(response(module, router, query), separators=(",", ":"), allow_nan=False)
            wall[which].append(perf_counter() - started)
        receipts[label] = dict(count=len(items), outcomes=statuses, output_sha256=checked.hexdigest(),
                               baseline_wall_s=wall[0], candidate_wall_s=wall[1],
                               speedup=median(wall[0])/median(wall[1]))
        print(json.dumps({"route": label, "count": len(items), "speedup": receipts[label]["speedup"]}), flush=True)
    return receipts, score_probes, prompts


def policy_differential(old, new, samples, prompts, n_passes):
    rng = random.Random(381157)
    decisions = []
    for i, routes in enumerate(samples):
        prompt = prompts[i % len(prompts)]
        if prompt <= 0:
            continue
        rows = []
        for route in routes:
            cid = route["cell_id"]
            delay = route["end_s"] - route["start_s"]
            load = rng.randrange(100) if i % 4 else 0
            prefix = min(prompt, rng.randrange(512)) if i % 5 == 0 else 0
            rows.append((cid, delay, load, 64, rng.uniform(.05, .95), prefix))
        decisions.append((prompt, rows))
    if not decisions:
        raise ValueError("no decision reached a Cell in the score corpus")
    # Delay breaks equal scores even at zero forwarding weight, then Cell ID.
    decisions.extend(((64, [("c", .021, 0, 64, .8, 0), ("a", .03, 0, 64, .8, 0)]),
                      (64, [("c", .021, 0, 64, .8, 0), ("a", .021, 0, 64, .8, 0)])))
    cases = (("paper_pair", dict(forwarding=0, load=.86, energy=0, continuity=.14), None),
             ("four_terms", dict(forwarding=.25, load=.25, energy=.25, continuity=.25), .2),
             ("all_soc_rejected", dict(forwarding=.25, load=.25, energy=.25, continuity=.25), 1.0))
    reports = {}
    for label, weights, threshold in cases:
        policy = new.SelectionPolicy(weights, threshold)
        inputs = [(prompt, [old.Candidate(cid, delay, load, capacity, soc if threshold is not None else None, prefix)
                            for cid, delay, load, capacity, soc, prefix in rows]) for prompt, rows in decisions]
        rows_count = 0
        for prompt, rows in inputs:
            old_winner, baseline = old.select_cell(rows, prompt, weights, threshold)
            rows_count += len(baseline)
            assert (old_winner, baseline) == policy.select(rows, prompt)
            assert (old_winner, len(baseline)) == policy.select(rows, prompt, audit=False)
        variants = (lambda rows, prompt: old.select_cell(rows, prompt, weights, threshold), policy.select,
                    lambda rows, prompt: policy.select(rows, prompt, audit=False))
        timing = [[], [], []]
        for index in [index for _ in range(4 * n_passes) for index in (0, 1, 2, 2, 1, 0)]:
            before = perf_counter()
            for prompt, rows in inputs:
                variants[index](rows, prompt)
            timing[index].append(perf_counter() - before)
        result = dict(decisions=len(inputs), eligible_candidate_rows=rows_count, wall_s=timing,
                      audit_speedup=median(timing[0])/median(timing[1]),
                      count_only_speedup=median(timing[0])/median(timing[2]))
        reports[label] = result
        print(json.dumps({"policy": label, "count": len(inputs), "count_only_speedup": result["count_only_speedup"]}), flush=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--offline", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.passes < 1:
        raise ValueError("positive benchmark pass count required")
    sys.path.insert(0, str(args.before.resolve()))
    old_net = load(args.before / "k3_asp128_routes.py", "asp128_baseline_route_check")
    new_net = load(args.after / "k3_asp128_routes.py", "asp128_candidate_route_check")
    old_policy = load(args.before / "k3_policy.py", "asp128_baseline_policy_check")
    new_policy = load(args.after / "k3_policy.py", "asp128_candidate_policy_check")
    routes, samples, prompts = route_differential(old_net, new_net, args.offline, args.trace, args.start, args.end, args.passes)
    result = dict(route=routes, policy=policy_differential(old_policy, new_policy, samples, prompts, args.passes),
                  timeframe=dict(start_s=args.start, stop_s=args.end), workload=str(args.trace), offline=str(args.offline))
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
