"""Select a contiguous window of a sorted ShareChat day, without trimming tokens."""
import json
from collections import Counter
from hashlib import sha256


def pressure_lengths(path, count, max_len, seed):
    """Sample whole prompt/output/byte tuples for independent-turn pressure tests."""
    from random import Random
    pairs, digest = [], sha256()
    with path.open("rb") as file:
        for line in file:
            digest.update(line)
            r = json.loads(line)
            n, m = r["prompt_tokens"], r["output_tokens"]
            if n+m <= max_len and m > 1:
                assert r["output_bytes"] == 4*m
                pairs.append((n,m,r["input_bytes"]))
    return dict(samples=Random(seed).sample(pairs,count),eligible=len(pairs),
                source_sha256=digest.hexdigest(),seed=seed)

def prepare(path, seconds, max_len, start_s=0):
    if not 0 <= start_s < start_s+seconds <= 86400:
        raise ValueError("window must lie within one trace day")
    windows = [Counter() for _ in range(12)]
    selected = []
    tips = {}
    previous = -1
    gateways = set()
    digest = sha256()
    with path.open("rb") as file:
        for line in file:
            digest.update(line)
            r = json.loads(line)
            ns = round(r["arrival_time_s"] * 10**9)
            assert previous <= ns < 86400 * 10**9
            previous = ns
            stats = windows[ns // (7200 * 10**9)]
            i,o = r["prompt_tokens"], r["output_tokens"]
            stats.update(requests=1, prompt=i, output=o)
            if i+o <= max_len:
                stats.update(eligible=1, eligible_prompt=i, eligible_output=o)
            gateways.add(r["gateway_id"])
            if not start_s*10**9 <= ns < (start_s+seconds)*10**9:
                continue
            rid,sid = r["request_id"],r["session_id"]
            row = dict(id=rid, session_id=sid, context_id=rid, user_device="gateway",
                       arrival_ns=ns-start_s*10**9, input_tokens=i, output_tokens=o,
                       input_bytes=r["input_bytes"], output_bytes_per_token=4)
            assert r["output_bytes"] == 4*o
            if sid in tips:
                row["parent_context_id"] = tips[sid]
            tips[sid] = rid
            selected.append(row)
    day = sum(windows, Counter())
    if day["requests"] != 391827 or not selected:
        raise ValueError("expected the ShareChat weekday 1x trace")
    return dict(rows=selected, windows=windows, day=day, max_len=max_len, seconds=seconds,
                start_s=start_s, gateway_count=len(gateways), source_sha256=digest.hexdigest())
