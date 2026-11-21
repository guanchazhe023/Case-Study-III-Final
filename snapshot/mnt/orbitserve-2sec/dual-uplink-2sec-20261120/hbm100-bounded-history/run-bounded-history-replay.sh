#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
job=/mnt/orbitserve-2sec/dual-uplink-2sec-20261120
base=/data/orbitserve/glm-jt-e2e-PwepEZ/legacy-sparse-2x-r1/reference
trace="$base/../requests-2x.jsonl"
python=/root/orbitserve-env/bin/python
export PYTHONPATH=/data/orbitserve/template-vllm030 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
test "$(findmnt -nro SOURCE --mountpoint /mnt/orbitserve-2sec)" = /dev/vdb

run() {
  /usr/bin/time -v -o "$1.time" "$python" -u bounded_history_replay.py \
    --variant legacy --window busy --policy min_load --base "$base" \
    --rpc "$job/rpc" --trace "$trace" --cutoff 86400 --output "$1"
}

echo "$(date -Is) control"
ASTER_HISTORY_PROBE=1 ASTER_HISTORY_CONTROL=1 run probe-control
echo "$(date -Is) bounded"
ASTER_HISTORY_PROBE=1 run probe-bounded
"$python" - <<'PY'
import hashlib
import json
from pathlib import Path

left = Path("probe-control/min_load")
right = Path("probe-bounded/min_load")
summary = [json.loads(next(p.glob("*.json")).read_text()) for p in (left, right)]
def retained(result):
    return sum(v["completed_input_histories"] for v in result["retained_histories"].values())

assert retained(summary[0]) > 0 and retained(summary[1]) == 0, summary
assert summary[0]["journals"]["gateway_completed"]["count"] > 100
assert any(v["session_context_count"] for v in summary[1]["retained_histories"].values())
for name in ("batches", "history_bindings", "uploads", "submits", "cell_completions",
             "gateway_completed", "gateway_first_tokens", "returns", "right_censored"):
    paths = [next(p.glob(f"*.{name}.jsonl"), None) for p in (left, right)]
    if paths == [None, None] and name == "right_censored":
        continue
    digests = []
    for path in paths:
        with path.open("rb") as fp:
            digests.append(hashlib.file_digest(fp, "sha256").hexdigest())
    assert digests[0] == digests[1], name
for path in left.glob("*.kv.bin"):
    with path.open("rb") as before, (right / path.name).open("rb") as after:
        assert hashlib.file_digest(before, "sha256").digest() == hashlib.file_digest(after, "sha256").digest(), path
print(f"PASS identical replay outputs; retained completed input histories {retained(summary[0])} -> 0", flush=True)
PY

echo "$(date -Is) START 2x min_load"
run full
"$python" - <<'PY'
import json
from pathlib import Path

result = json.loads(next(Path("full/min_load").glob("*.json")).read_text())
assert result["sim_end_s"] == 86400
assert result["status"] in ("complete", "observation_complete_with_censoring")
assert result["journals"]["arrivals"]["count"] == 215722
assert all(v["completed_input_histories"] == 0 for v in result["retained_histories"].values())
print("COMPLETE", result["journals"]["gateway_completed"]["count"], result["wall_s"])
PY
