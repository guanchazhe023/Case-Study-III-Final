set -eu
cd "$(dirname "$0")"
python=${PYTHON:-python3}
: "${ORBITServe_VLLM030_SOURCE:?Provide the pinned vLLM 0.30 Python source root}"
export H19_STEP=1 N19_LAYOUT=dawn-dusk M19_ENERGY=off PYTHONPATH="$PWD/ref:$PWD/..:$ORBITServe_VLLM030_SOURCE" CAP=8192 CELL_HOP_US=0
export VLLM_TARGET_DEVICE=cpu VLLM_PLUGINS="" TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_CACHE_ROOT="$PWD/kbprofilecache"
export W41_TEST_INLINE=1
export P3_PARTIAL_KV=1
tag=$1
test ! -e "$tag.summary"
test -s ./n19bar.so || { echo 'Build n19bar.so first' >&2; exit 1; }
if [ "${F9_SINGLE:-0}" = 1 ]; then (set -C; echo "$$" > "$tag.pid"); fi
export VLLM_LOGGING_LEVEL=ERROR H19_CHECK_EVERY=4096
export H19_FAST=${H19_FAST:-1}
exec "$python" -u n19run.py "$@"
