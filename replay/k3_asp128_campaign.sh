#!/usr/bin/env bash
# Run the shared-input 30-minute comparison and the four-hour nearest replay.
set -euo pipefail

if [[ $# != 6 ]]; then
    echo 'usage: k3_asp128_campaign.sh {all|control|comparison} PYTHON UPSTREAM FRAMES WORKLOADS RESULT_DIR' >&2
    exit 2
fi

mode=$1
python=$2
upstream=$3
frames=$4
workloads=$5
results=$6
replay=$(cd "$(dirname "$0")" && pwd)
weights='{"forwarding":0,"load":0.86,"energy":0,"continuity":0.14}'
history=()
if [[ ${ASP128_COMPACT_HISTORY:-0} == 1 ]]; then
    history=(--compact-history)
fi
mkdir -- "$results"

run() {
    local cpus=$1 label=$2 policy=$3 trace=$4 offset=$5 cutoff=$6 horizon=$7
    shift 7
    taskset -c "$cpus" "$python" "$replay/k3_run_profile.py" \
        --receipt "$results/$label.memory.json" --log "$results/$label.log" -- \
        "$python" "$replay/k3_replay.py" --upstream "$upstream" --offline "$frames" \
        --trace "$trace" --absolute-trace --offset "$offset" --cutoff "$cutoff" --horizon "$horizon" \
        --asp-deployment "$ASP128_SCENARIO" --compute-physical "$ASP128_COMPUTE" \
        --strategy "$policy" --shared-scheduler --output "$results/$label" "${history[@]}" "$@"
}

if [[ $mode == all ]]; then
    bash "$0" control "$python" "$upstream" "$frames" "$workloads" "$results/control"
    bash "$0" comparison "$python" "$upstream" "$frames" "$workloads" "$results/comparison"
elif [[ $mode == control ]]; then
    trace="$results/short-input.jsonl"
    jq -c 'select(.prompt_tokens < 2048 and .output_tokens <= 256)' "$workloads/sharechat-5x-control15s.jsonl" | sed -n '1,12p' > "$trace"
    test "$(wc -l < "$trace")" -eq 12
    run 0-7 nearest-control nearest "$trace" 47220 15 900
    run 0-7 score-control state_aware "$trace" 47220 15 900 --score-weights "$weights"
    for summary in "$results"/*-control/{nearest,state_aware}/asplos128-k3-*.json; do
        if [[ -f $summary ]]; then
            jq -e '(.journals.gateway_completed.count // 0) > 0 and .cell_startup.cell_count == 128' "$summary" >/dev/null
        fi
    done
elif [[ $mode == comparison ]]; then
    trace="$workloads/sharechat-5x-busy30m.jsonl"
    run 0-3 nearest-30m nearest "$trace" 47220 1800 3600 --light-output &
    nearest=$!
    run 4-7 score-30m state_aware "$trace" 47220 1800 3600 --light-output --score-weights "$weights" &
    score=$!
    printf 'nearest_job_pid=%s score_job_pid=%s\n' "$nearest" "$score"
    nearest_status=0
    score_status=0
    wait "$nearest" || nearest_status=$?
    wait "$score" || score_status=$?
    printf 'nearest_exit=%s score_exit=%s\n' "$nearest_status" "$score_status"
    if [[ $nearest_status == 0 && $score_status == 0 ]]; then
        run 0-7 nearest-4h nearest "$workloads/sharechat-5x-busy4h.jsonl" 43740 14400 16200 --light-output
    else
        exit 1
    fi
else
    echo "unknown campaign mode: $mode" >&2
    exit 2
fi
