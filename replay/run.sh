#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mode=$1
phase=$2
export PYTHONPATH="$3"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python=/root/orbitserve-env/bin/python
"$python" -c 'import vllm; assert vllm.__version__.startswith("0.30."), vllm.__version__'

case "$phase" in
    pilot) window=(--horizon 300 --cutoff 245) ;;
    full) window=(--horizon 86400 --cutoff 86400) ;;
    *) exit 2 ;;
esac

out=$PWD/$mode-$phase
/usr/bin/time -v -o "$out.time" "$python" -u hbm_replay.py "$mode" "$out" \
    --fast-cell-comm "${window[@]}" > "$out.log" 2>&1
