#!/usr/bin/env bash
set -euo pipefail

job=/mnt/orbitserve-2sec/dual-uplink-2sec-20261120
out="$job/hbm100-staged"
base=/data/orbitserve/glm-jt-e2e-PwepEZ/legacy-sparse-2x-r1/reference
py=/root/orbitserve-env/bin/python
trace1="$job/rpc/requests-window.jsonl"
trace2="$base/../requests-2x.jsonl"

exec >> "$out/queue.log" 2>&1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/data/orbitserve/template-vllm030
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
test "$(findmnt -nro SOURCE --mountpoint /mnt/orbitserve-2sec)" = /dev/vdb

run() {
  local policy=$1 trace=$2 output=$3
  "$py" -u "$out/staged_returns.py" --variant legacy --window busy \
    --policy "$policy" --base "$base" --rpc "$job/rpc" --trace "$trace" \
    --cutoff 86400 --output "$output"
}

echo "$(date -Is) START smoke"
ASTER_STAGED_SMOKE=1 run nearest "$trace1" "$out/smoke"
"$py" - "$out/smoke/nearest" <<'PY'
import json
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
result = json.loads(next(root.glob("*.json")).read_text())
assert result["compute_contract"]["hbm_efficiency"] == 1
assert result["status"] in ("complete", "observation_complete_with_censoring"), result
def rows(name):
    return [json.loads(line) for line in next(root.glob(f"*.{name}.jsonl")).open()]
requests = {row["request_id"]: row for row in rows("selected_requests")}
returns = defaultdict(list)
for row in rows("returns"):
    returns[row["request_id"]].append(row)
single = multi = 0
for row in rows("gateway_completed"):
    rid = row["request_id"]
    parts = sorted(returns[rid], key=lambda part: part["part"])
    request = requests[rid]
    tokens = request["output_tokens"]
    assert parts[0]["part"] == "first"
    assert sum(p["payload_bytes"] for p in parts) == request["output_bytes"]
    assert parts[0]["requested_at_s"] == row["compute"]["first_token_time_s"]
    assert row["compute"]["first_token_time_s"] <= row["gateway_first_token_s"] <= row["time_s"]
    assert row["gateway_ttft_s"] >= 0
    if tokens == 1:
        assert len(parts) == 1 and row["gateway_tpot_s"] is None
        single += 1
    else:
        assert len(parts) == 2 and parts[1]["part"] == "tail"
        assert row["gateway_post_first_s"] >= 0
        assert row["gateway_tpot_s"] == row["gateway_post_first_s"] / (tokens - 1)
        assert parts[1]["requested_at_s"] == row["compute"]["completion_time_s"]
        multi += 1
assert single and multi, (single, multi)
print(f"PASS smoke: {single} single-token and {multi} multi-token completed requests", flush=True)
PY

for load in 1 2; do
  if [[ "$load" = 1 ]]; then trace=$trace1; expected=107861; else trace=$trace2; expected=215722; fi
  test "$(wc -l < "$trace")" -eq "$expected"
  for policy in nearest min_load; do
    echo "$(date -Is) START ${load}x $policy"
    run "$policy" "$trace" "$out/${load}x-$policy"
    "$py" - "$out/${load}x-$policy/$policy" "$expected" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
result = json.loads(next(root.glob("*.json")).read_text())
assert result["sim_end_s"] == 86400 and result["status"] in ("complete", "observation_complete_with_censoring"), result["status"]
assert result["compute_contract"]["hbm_efficiency"] == 1
assert result["journals"]["arrivals"]["count"] == int(sys.argv[2])
print("PASS", root, result["status"], result["journals"]["gateway_completed"]["count"], result["wall_s"], flush=True)
PY
  done
done
echo "$(date -Is) COMPLETE all four experiments"
