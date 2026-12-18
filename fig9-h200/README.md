# H200 · Fig. 9 · 24-hour energy-off replay

This experiment-specific entry point uses Kimi K3, 128 two-satellite Cells and 16 H200s per Cell (TP8 × PP2). The K3 native Scheduler runs on CPU with continuous batching, block allocation and prefix caching. Each worker owns a subset of Cells. A shared-memory barrier compares all 128 candidates at every request arrival.

The matrix contains five policies for each 1×–5× WildChat and ShareChat trace. Each run admits arrivals over 86,400 seconds and drains outstanding responses. The clock permits an additional day to drain. The archived input counts exclude requests whose input plus output length exceeds 262,144. The index covers 9,043,845 arrivals per policy.

## Scope

One dawn–dusk orbit plane uses 128 distinct orbital phases. The array in this directory records Earth-fixed positions in km every 60 s from 2026-08-03 00:00 UTC for 48 hours. The gateway path uses the closest time sample, a 450 km relay-shell arc and 1 Gbit/s serialization. It omits hop-level routing, visibility masks and live bandwidth contention. TP and PP use fixed intra-Cell communication conditions. This preset has no energy admission, power ledger or remote KV migration.

Policies are nearest (`near`), load only (`load`), KV only (`kv`), round robin (`rr`) and weighted (`aware`). The weighted score combines load (0.94) and reusable prompt fraction (0.06). An active prefill increases the load input by 64 only for the weighted policy. Equal scores favor lower transfer time, then the lower Cell ID. Hits must be adopted by the native allocator. Pending turns can expose only completed, resident prefix blocks.

## Environment

Use Linux on x86-64, GCC, Python 3.12, the repository dependencies and the pinned vLLM 0.30.0 environment described in [FAST-W41](../FAST-W41.md). Set `ORBITServe_VLLM030_SOURCE` to the directory containing the pinned `vllm/` package and optionally set `PYTHON` to the interpreter. Use a dedicated simulation process. `W41_TEST_INLINE=1` is scoped to the launcher and selects the in-process Scheduler transport.

From this directory build the synchronizer and run the small generated input:

```sh
gcc -O3 -std=c11 -shared -fPIC n19bar.c -o n19bar.so
python3 sample.py
export H19_SOURCE="$PWD/sample-input"
F9_SINGLE=1 bash n19.sh demo aware w5 8 180
python3 n19audit.py demo
unset H19_SOURCE
```

Use a new tag for each run. `demo.verified.json` contains the audit. The small fixture exercises the entry point only. [Pilot evidence](n19proof.json) comes from the server trace checks before packaging.

## Full run

Original request traces, gateway mappings, credentials and unfinished per-request outputs are excluded. Supply an authorized trace under `h19full/<window>/`. `s1`–`s5` denote ShareChat and `w1`–`w5` denote WildChat. Each directory contains `index.json` matching [n19index.json](n19index.json), `gateways.json` with gateway_id, lat_deg and lon_deg, and ordered `block000.jsonl`, `block001.jsonl`, etc. Each line is an array in index.keys order. Arrival times use seconds, sizes use bytes, and parent is a valid prior request ID or null. See sample.py for serialization. The dispatcher checks both the input index and the concatenated block digest.

Run one command pair per independent host workspace using its number 1–4 from [n19matrix.json](n19matrix.json). The original hosts each have 128 logical CPUs. Check free disk and CPU capacity before running the whole matrix.

```sh
python3 n19dispatch.py 1 check
python3 -u n19dispatch.py 1 start
```

For one full-day simulation on a supplied trace, use `F9_SINGLE=1 bash n19.sh day aware s5 32 86400` and `python3 n19audit.py day`. Non-archived inputs can use a separate H19_SOURCE with matching local indexes and a single-run launcher.

The dispatcher writes `n19jobs/progress.json`. Only results with status `verified` have completed request and timing checks. Goodput counts arrivals with TTFT ≤ 2 s and TPOT ≤ 200 ms per simulated arrival-window second. It includes drain completions. Host wall time is separate from simulated latency. The `weight` field in the matrix is a scheduling cost hint for assigning runs to hosts, independent of policy coefficients.
