#!/usr/bin/env bash
# Run the approved Final build through a bounded 5× ShareChat day replay.
set -euo pipefail

if [[ $# != 5 ]]; then
    echo 'usage: k3_night_replay.sh RUN_ROOT PYTHON UPSTREAM START_EPOCH END_EPOCH' >&2
    exit 2
fi
root=$1
python=$2
upstream=$3
start=$4
deadline=$5

while (( $(date +%s) < start )); do
    remaining=$((start - $(date +%s)))
    if (( remaining > 60 )); then remaining=60; fi
    if (( remaining > 0 )); then sleep "$remaining"; fi
done

read -r approved < "$root/approved-stage"
[[ $approved =~ ^[a-zA-Z0-9_-]+$ ]]
stage="$root/stages/$approved"
flags=()
if [[ -f $stage/replay-options ]]; then mapfile -t flags < "$stage/replay-options"; fi
if [[ -f $stage/native-environment ]]; then source "$stage/native-environment"; fi
export ORBITServe_K3_INCREMENTAL_HASH=1

now=$(date +%s)
budget=$((deadline - now))
if (( budget <= 0 )); then exit 1; fi
printf 'approved_stage=%s start_epoch=%s deadline_epoch=%s budget_s=%s\n' "$approved" "$now" "$deadline" "$budget" \
    > "$root/nearest-day.status"
status=0
"$python" "$stage/replay/k3_run_profile.py" --receipt "$root/nearest-day.memory.json" --log "$root/nearest-day.log" -- \
    "$python" "$stage/replay/k3_replay.py" --upstream "$upstream" \
    --offline "$root/inputs/frames-day" --asp-deployment "$ASP128_SCENARIO" --compute-physical "$ASP128_COMPUTE" \
    --trace "$root/inputs/sharechat-day/sharechat-5x-24h.jsonl" --absolute-trace --offset 0 --cutoff 86400 --horizon 93600 \
    --reject-oversize --host-time-budget-s "$budget" --strategy nearest --shared-scheduler --compact-history --light-output \
    --output "$root/nearest-day" "${flags[@]}" || status=$?
printf 'process_exit=%s end_epoch=%s\n' "$status" "$(date +%s)" >> "$root/nearest-day.status"
result="$root/nearest-day/nearest/asplos128-k3-nearest.json"
if [[ -f $result && -f $root/nearest-day.memory.json ]]; then
    "$python" "$root/k3_replay_report.py" --result "$result" \
        --memory "$root/nearest-day.memory.json" --output "$root/nearest-day.summary.json"
fi
exit "$status"
