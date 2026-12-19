"""Time fresh native workers without executing arrivals. Run via run_wsl.py."""
import gc
import json
import os
from pathlib import Path
from time import perf_counter
from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation


def sample(data, seconds, requests, label):
    gc.collect()
    t = perf_counter()
    cfg = SimulationConfig.model_validate(dict(data, requests=requests, timeline_granularity="request",
                                               horizon_ns=seconds*10**9))
    t1 = perf_counter()
    with Simulation(cfg, cell_init_workers=1) as sim:
        t2 = perf_counter()
        phases = sim.startup_stages
        assert len(sim.state) == len(requests)
        return dict(label=label, n=len(requests), horizon_s=seconds, validation_s=t1-t, init_s=t2-t1,
                    primed=False,
                    phase_s=phases, cells_s=sum(p["wall_s"] for p in phases if p["phase"]=="cells"))


def run(data):
    # Construction only, including the original long prompts. No decoding or cropping.
    rows = data["requests"]
    short = [r for r in rows if r["arrival_ns"] < 300*10**9]
    out = dict(pid=os.getpid(), over_limit=sum(r["input_tokens"]+r["output_tokens"]>8192 for r in rows),
               samples=[])
    for label, seconds, inputs in [
            ("cold",900,short), ("A",900,short), ("B",86400,short),
            ("B",86400,short), ("A",900,short), ("day",86400,rows)]:
        rec = sample(data,seconds,inputs,label)
        out["samples"].append(rec)
        Path("probe.json").write_text(json.dumps(out,indent=2))
        print("sample", {k:v for k,v in rec.items() if k!="phase_s"},flush=True)

