# V1 Fast w26 · GLM-5.2 dynamic constellation replay

This branch preserves the V1 Fast implementation used for the 1,078,610-request run. The simulator estimates execution time on modeled H200 GPUs. It uses the vLLM 0.30 scheduler and does not generate text or load GLM weights.

**Scope.** The base tree is [AsterMind 6587b84](https://github.com/GUANYU-Tech/AsterMind/tree/6587b847de0f3276684a638bc48f959673e5ca9f). The second commit contains the w26 engine changes, tests and tools. The release notes and experimental driver are separate. Later K3 scheduling experiments, the zero-hop-processing override and the profiling instrumentation are excluded. The underlying public project retains its original license and notices.

## What ran

- 10 Cells, each with four satellites, H200 TP8 × PP4, up to 64 concurrent requests, a 16,384-token batch limit and 193,904 KV blocks of 16 tokens. One global clock, continuous batching, prefix caching and native per-Cell scheduling.
- Session-fixed placement with a nearest reachable initial Cell. Dynamic gateway routes with separately timed upload, first token and remaining response. The experiment used compact logging and Fast communication estimates without live bandwidth contention.
- Five copies of a 215,722-request 2× WildChat trace. Each copy keeps the timestamps and lengths and has independent session and request IDs. This is a replicated stress workload.
- At simulated second 86,400, 1,074,700 requests had completed. All 1,078,610 completed by second 86,602.286. The run processed 302,115,230 output tokens in 11,977,012 batches.
- Host elapsed time was 12,172.21 seconds (3 h 22 min 52 s) including startup, drain and metrics export. Online time was 12,019.76 seconds. Offline topology generation is excluded. Peak sampled process-tree PSS was 50.04 GiB. This describes a single run on a CPU server, with 13 logical CPUs in its affinity mask. See [delivery checks](full64.delivery.json).

## Running the snapshot

Use Linux and the native vLLM 0.30 environment described in the [source installation guide](../README.md#linux-source-installation). From this checkout, activate the environment, set the interpreter and matching vLLM source path used by the native scheduler, and place the project root on PYTHONPATH.

```bash
export PYTHONPATH="$PWD"
export ORBITServe_VLLM030_PYTHON="$(command -v python)"
export ORBITServe_VLLM030_SOURCE=/path/to/vllm-v0.30.0
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
python scripts/run_fast_offline.py --help
```

For other experiments, pass a complete Fast SimulationConfig, with its own requests, deployments and valid offline paths, to [the offline CLI](../scripts/run_fast_offline.py). The result directory must be new. The CLI exports more detail than the benchmark harness.

```bash
python scripts/run_fast_offline.py /path/to/config.json results-w26
```

## Repeating the archived run

The exact experiment also requires **external data**. The prepared network, orbital frames, gateway mapping, workload and environment are not bundled in this branch. The original upstream examples do not contain this exact workload. Do not substitute the web example and expect the same throughput.

1. Place the prepared 2× input at `wc2.gz`, a gzip JSON-lines file in arrival order. It needs the request and session IDs, turn index, arrival time, effective gateway, prompt/output token counts, byte counts and context length used by [the driver](dynamic_long.py).
2. Provide `dayparts/scenario.json` and its referenced physical network and orbital data. Preserve the original relative paths. The SHA-256 digests of the two inputs were `046b51947cc0f5991fa6e9bce03d60d14460e9722be478ab3d33e6f687a0278d` and `c470cb45742b685a766d78a1154569eb8c6f4b491cb9ef58b51507887ed80256`, respectively.
3. Use a fresh output label. The last numeric argument leaves time to drain outstanding requests.

```bash
unset KEEP MODEL RIGID FULL VERIFY_HOPS
export LOCAL_HISTORY=1 SPAN=1 EXTRA_SLOTS=64
python benchmark-w26/dynamic_long.py smoke dayparts 900 5 89999 session_fixed perf+++
python benchmark-w26/dynamic_long.py full64 dayparts 86400 5 89999 session_fixed perf+++
```

The 900-second run admits the first 5,380 requests and processes 97,778 batches. The full run writes a summary and compressed per-request metrics. Only the aggregate delivery receipt is published here.
