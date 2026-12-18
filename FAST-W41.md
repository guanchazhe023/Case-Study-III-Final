# V1 Fast W41

This branch now contains the W41 simulator. The [W26 snapshot](https://github.com/guanchazhe023/Case-Study-III-Final/tree/9d90a0b08ddc972cbcd536785d8f88d8c2139e66) preserves the original GLM-5.2 replay and timings.

## Run from the repository root

Use the native vLLM 0.30 environment and a complete Fast SimulationConfig. Supply your own requests, deployment and topology paths. The output directory must be new.

```sh
PYTHONPATH=. python scripts/run_fast_offline.py config.json results-w41
PYTHONPATH=. python scripts/run_fast_offline.py config.json results-w41-cached --cache-estimates
PYTHONPATH=. python -m unittest discover -s tests/unit/runtime -p 'test_fast*.py'
```

- The optional estimate cache stores up to 4,096 compute estimates per configured executor for batches of at most 12 ordered rows. It does not share scheduler decisions, KV contents or network state.
- The Fast path reuses eligible repeated communication waves inside one quote, avoids repeated waiting-list conversions and encodes symbolic prefixes in chunks. The scheduler still controls batching and KV allocation.
- The summary includes effective routing settings. Use `--keep-hops` for individual orbital hop observations.

This snapshot includes the reusable engine and tests. The study-specific scoring and energy harness, homogeneous Cell fixture, external ShareChat traces, offline files and server outputs are separate. The W26 benchmark figures belong to the linked W26 snapshot.
