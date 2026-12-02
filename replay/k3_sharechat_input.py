"""Materialize Final replay inputs using the ASPLOS ShareChat upsampler."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType


FACTOR = 5
SEED = 20260804
JITTER_S = 300.0
MAX_CONTEXT = 262144


def _load_upsampler(source):
    package_name = "_asplos_paper_workload"
    package = ModuleType(package_name)
    package.__path__ = [str(source.resolve())]
    sys.modules[package_name] = package
    return importlib.import_module(f"{package_name}.upsample").build_upsampled_request_stream


def _summary(path, starts_at, ends_at, row_count, input_tokens, output_tokens, digest, parents, gateways):
    return {
        "path": str(path),
        "start_s": starts_at,
        "end_s": ends_at,
        "duration_s": ends_at - starts_at,
        "requests": row_count,
        "total_prompt_tokens": input_tokens,
        "total_output_tokens": output_tokens,
        "in_window_compatible_prior_turns": parents,
        "gateway_count": len(gateways),
        "sha256": digest.hexdigest(),
    }


def _write_window(path, rows, start, end, *, control=None, report_oversize=False):
    window = start, end
    expected_count = len(rows)
    digest, control_digest = sha256(), sha256()
    totals, control_totals = Counter(), Counter()
    gateways, control_gateways = set(), set()
    seen, tips = set(), {}
    previous_t = start
    outputs = [path.open("xb")]
    if control is not None:
        outputs.append(control.open("xb"))
    try:
        oversized = 0
        for row in rows:
            rid = row["request_id"]
            timestamp = row["arrival_time_s"] + start
            if not start <= timestamp < end or timestamp < previous_t or rid in seen:
                raise ValueError(f"Upsampled arrivals violate replay ordering or identity for {rid}")
            if row["prompt_tokens"] + row["output_tokens"] > MAX_CONTEXT:
                if not report_oversize:
                    raise ValueError(f"Request {rid} exceeds the declared {MAX_CONTEXT}-token K3 context")
                oversized += 1
            if row["input_bytes"] < 0 or row["output_bytes"] < 0:
                raise ValueError(f"Request {rid} has a negative payload length")
            seen.add(rid)
            previous_t = timestamp

            # Match the bandwidth experiment's final absolute arrival adapter.
            row = dict(row, arrival_time_s=timestamp)
            data = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
            outputs[0].write(data)
            digest.update(data)
            counters = [(totals, gateways)]
            if control is not None and timestamp < start + 15:
                outputs[1].write(data)
                control_digest.update(data)
                counters.append((control_totals, control_gateways))

            sid, turn = row["session_id"], row["turn_index"]
            has_parent = bool(sid and tips.get(sid) == (turn - 1, row["context_tokens_before_turn"]))
            if sid:
                tips[sid] = turn, row["prompt_tokens"] + row["output_tokens"]
            for values, ids in counters:
                ids.add(row["gateway_id"])
                values["rows"] += 1
                values["prompt_tokens"] += row["prompt_tokens"]
                values["output_tokens"] += row["output_tokens"]
                values["parents"] += has_parent
    finally:
        for output in outputs:
            output.close()

    if totals["rows"] != expected_count:
        raise RuntimeError(f"Upsampled {window} yielded {totals['rows']} rows, expected {expected_count}")
    summary = _summary(path, start, end, totals["rows"], totals["prompt_tokens"], totals["output_tokens"],
                       digest, totals["parents"], gateways)
    if report_oversize:
        summary["requests_over_context"] = oversized
    if control is not None:
        summary["control"] = _summary(control, start, start + 15, control_totals["rows"],
                                      control_totals["prompt_tokens"], control_totals["output_tokens"],
                                      control_digest, control_totals["parents"], control_gateways)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Canonical session_requests.jsonl[.gz]")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--paper-source", type=Path, required=True, help="Directory with canonical upsample.py and contract.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full-day", action="store_true", help="write the original 24-hour scope and count oversize rows")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest["seed"] != SEED or manifest["counts"]["request_count"] != 391827:
        raise ValueError("Expected the ASPLOS ShareChat 123-country weekday bundle")
    upsample = _load_upsampler(args.paper_source)
    workload_id = manifest["workload_id"]
    # Whole-minute windows that maximize offered output tokens in the canonical day.
    windows = ({"24h": (0.0, 86400.0)} if args.full_day else
               {"busy30m": (47220.0, 49020.0), "busy4h": (43740.0, 58140.0)})
    base_rows = {name: [] for name in windows}
    source_sha = sha256()
    count = 0
    open_source = gzip.open if args.source.suffix == ".gz" else Path.open
    with open_source(args.source, "rb") as stream:
        for line in stream:
            source_sha.update(line)
            row = json.loads(line)
            count += 1
            for name, (start, end) in windows.items():
                absolute = row["arrival_time_s"]
                if start <= absolute < end:
                    base_rows[name].append(dict(row, arrival_time_s=absolute - start))
    if count != manifest["counts"]["request_count"]:
        raise ValueError(f"The source has {count} requests and doesn't match the canonical manifest")

    receipt = {
        "workload_id": workload_id,
        "bundle_sha256": manifest["bundle_sha256"],
        "source_rows_sha256": source_sha.hexdigest(),
        "upsample_source_sha256": sha256((args.paper_source / "upsample.py").read_bytes()).hexdigest(),
        "source_rows": count,
        "factor": FACTOR,
        "seed": SEED,
        "jitter_window_s": JITTER_S,
        "input_scope": "slice canonical day before the paper's per-session time jitter, then restore absolute arrival time",
        "selection": "maximum total offered output tokens over whole-minute windows",
        "max_model_len": MAX_CONTEXT,
        "length_policy": ("preserve original lengths and count over-limit requests for runtime admission"
                          if args.full_day else "preserve all original token counts and bytes, fail on an over-limit row"),
        "windows": {},
    }
    for name, (start, end) in windows.items():
        rows = upsample(base_rows.pop(name), FACTOR, seed=SEED, horizon_s=end - start,
                        jitter_window_s=JITTER_S, workload_id=workload_id)
        control = args.output / "sharechat-5x-control15s.jsonl" if name == "busy30m" else None
        output = args.output / f"sharechat-5x-{name}.jsonl"
        summary = _write_window(output, rows, start, end, control=control, report_oversize=args.full_day)
        receipt["windows"][name] = summary
        print(json.dumps(summary), flush=True)
    (args.output / "sharechat-5x-input-manifest.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
