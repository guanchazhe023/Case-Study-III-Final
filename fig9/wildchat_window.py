"""Rebase one real window without sampling, sharing text or inventing KV."""
import json


def window(path, start, *, full_day=False):
    if full_day:
        start = 0
    rows = []
    parents = {}
    with path.open(encoding="utf-8") as src:
        for line in src:
            r = json.loads(line)
            t = r["arrival_time_s"]
            if not start <= t < start + (86400 if full_day else 300):
                continue
            sid, rid = r["session_id"], r["request_id"]
            row = dict(id=rid, session_id=sid, context_id=rid, user_device="user",
                       arrival_ns=round(t * 10**9) - start * 10**9,
                       input_tokens=r["prompt_tokens"], output_tokens=r["output_tokens"],
                       input_bytes=r["input_bytes"], output_bytes_per_token=4)
            if sid in parents:
                row["parent_context_id"] = parents[sid]
            parents[sid] = rid
            rows.append(row)
    if not rows or (not full_day and (len(rows)>100000 or any(
            r["input_tokens"] + r["output_tokens"] > 8192 for r in rows))):
        raise ValueError("window outside the current profiling configuration")
    print("Window requests", len(rows), "output tokens", sum(r["output_tokens"] for r in rows), flush=True)
    return "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()

