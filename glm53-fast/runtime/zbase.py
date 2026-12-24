"""Fig. 9 profile: one w38 timeline, native per-cell schedulers."""

import copy, json, sys
from pathlib import Path
from astermind.common.bootstrap import activate

activate()
from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation
from astermind.engine.compute.fast_mode.summary import FastSummary
from astermind.engine.clock import Time
from astermind.engine.timeline import nanoseconds
from collections import Counter
import time



def read(p):
    return json.loads(Path(p).read_text())


def make(rows, n=16, horizon=7200):
    tpl = read("../inputs/kimi-k3-8-1-2-1.json")
    src = tpl["physical"]
    p = {k: [] for k in src}
    p["cells"] = [src["cells"][1]]
    p["satellites"] = [dict(id="ground")]
    p["devices"] = [dict(src["devices"][0], max_external_links=n)]
    cells = []
    for i in range(n):
        cid = "cell-%03d" % i

        def name(k):
            return cid + "-" + k if k != "gateway" else k

        p["cells"].append(dict(id=cid, satellites=[name("sat0"), name("sat1")]))
        p["satellites"] += [dict(id=name("sat0")), dict(id=name("sat1"))]
        for r in src["devices"][1:]:
            p["devices"].append(
                dict(r, id=name(r["id"]), satellite=name(r["satellite"]))
            )
        for r in src["links"]:
            v = dict(
                r, id=name(r["id"]), source=name(r["source"]), target=name(r["target"])
            )
            if v["latency_ns"]:
                v["latency_ns"] = 10000
            p["links"].append(v)
        c = copy.deepcopy(tpl["cells"][0])
        c.pop("memory_policy_file", None)
        c.update(
            model="configs/model/glm-5.3.json",
            id=cid,
            ingress_device=name("g0"),
            output_device=name("g8"),
            external_terminals=[name("exit")],
            max_requests=64,
            max_model_len=262144,
            kv_block_size_tokens=64,
            max_batched_tokens=int(__import__("os").environ["CAP"]),
        )
        for r in c["placements"]:
            r["device"] = name(r["device"])
        cells.append(c)
    reqs = []
    prev = {}
    for r in rows:
        sid = r["session_id"]
        rid = r["request_id"]
        q = prev.get(sid)
        parent = (
            q["request_id"]
            if q
            and q["turn_index"] + 1 == r["turn_index"]
            and q["prompt_tokens"] + q["output_tokens"]
            == r["context_tokens_before_turn"]
            else None
        )
        reqs.append(
            dict(
                id=rid,
                arrival_ns=round((r["arrival_time_s"] - rows[0]["start"]) * 1e9),
                user_device="gateway",
                input_tokens=r["prompt_tokens"],
                output_tokens=r["output_tokens"],
                input_bytes=r["input_bytes"],
                output_bytes_per_token=4,
                session_id=sid,
                context_id=rid,
                parent_context_id=parent,
            )
        )
        prev[sid] = r
    import os

    tpl["communication"] = dict(
        tpl["communication"],
        inter_parameters=dict(hop_processing_us=float(os.getenv("CELL_HOP_US", "0"))),
    )
    spec = dict(
        tpl,
        physical=p,
        cells=cells,
        requests=reqs,
        horizon_ns=horizon * 10**9,
        cell_selection="least_loaded_per_turn",
        output_delivery="first_then_rest",
        fast_cell_local_history=True,
    )
    return SimulationConfig.model_validate(spec)


def startup(rows, n=16):
    sim = Simulation(make(rows, n))
    sm = FastSummary(sim, compact_history=True, pair_steps=True, overlap_cells=True)
    assert (
        sim._legacy_cell_local_history
        and len({id(c.history_store) for c in sim.cells.values()}) == n
    )
    return sim, sm


if __name__ == "__main__":
    row = json.loads(next(open("windows/sharechat-5x-busy30m.jsonl")))
    row["start"] = 47220
    with startup([row], int(sys.argv[1]))[0] as sim:
        print("STARTED", len(sim.cells), flush=True)
        res = sim.run()
        print(str(res["requests"])[:800])
