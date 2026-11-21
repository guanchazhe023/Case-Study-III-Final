#!/bin/bash
set -euo pipefail
root=/data/orbitserve
mountpoint=/mnt/orbitserve-2sec
job="$mountpoint/dual-uplink-2sec-20261120"
a="$root/compact-audit-20261118-v49"
py=/root/orbitserve-env/bin/python
code="$root/comm-jt-review18"
base="$root/glm-jt-e2e-PwepEZ/legacy-sparse-2x-r1/reference"
trace=/root/astermind-roofline70-20261114/outputs/wildchat-fast-20261114/full-day-requests.jsonl
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
test "$(findmnt -nro SOURCE --mountpoint "$mountpoint")" = /dev/vdb
exec >> "$job/pipeline.log" 2>&1
echo 'STAGE: physical topology'
"$py" -u "$job/build_physical.py" "$job/input-24h.json" "$job/physical"
echo 'STAGE: state derivation'
"$py" -u "$a/prepare_dual_state_chunked.py" --code-root "$code" --physical "$job/physical" --out "$job/state" --horizon 86400
echo 'STAGE: route frames'
"$py" -u "$a/build_dual_frames.py" --code-root "$code" --source "$root/compact-dual-day51-job/source" --offline "$job/state" --horizon 86400
"$py" -u "$a/prepare_dual_window_rpc.py" --source "$root/dual-jt-day18" --offline "$job/state" --out "$job/rpc" --horizon 86400 --arrival-cutoff 86400 --trace "$trace"
export PYTHONPATH="$root/template-vllm030"
for policy in nearest min_load; do
  echo "STAGE: online 1x $policy"
  "$py" -u "$base/mean-expert-trial/run_glm_jt_e2e.py" --variant legacy --window busy --policy "$policy" --base "$base" --rpc "$job/rpc" --trace "$job/rpc/requests-window.jsonl" --cutoff 86400 --output "$job/$policy"
  "$py" - "$job/$policy" "$policy" <<'PY'
import json, sys
from pathlib import Path
root, policy = Path(sys.argv[1]), sys.argv[2]
path, = (root / policy).glob('*.json')
result = json.loads(path.read_text())
assert result['sim_end_s'] == 86400 and result['status'] in ('complete', 'observation_complete_with_censoring'), (path, result.get('status'))
assert result['journals']['arrivals']['count'] == 107861
print(policy, result['status'], result['journals']['gateway_completed']['count'], flush=True)
PY
done
echo 'COMPLETE: both 24h 1x strategies'
