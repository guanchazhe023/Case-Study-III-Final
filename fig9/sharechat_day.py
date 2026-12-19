"""Estimate a single 128-Cell run from two cold, contiguous 1x trace windows."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

def load(folder):
    folder = Path(folder) / "fresh"
    def read(file):
        return json.loads((folder/file).read_text(encoding="utf8"))
    p = read("profile.json")
    t = p["stages"]
    meta = read("workload.json")
    cfg = read("scenario.json")
    q = read("qos.json")
    rows = cfg["requests"]
    failures = read("failures.json")
    long_ids = {r["id"] for r in rows if r["input_tokens"]+r["output_tokens"] > meta["max_len"]}
    failed_ids = {r["id"] for r in failures}
    assert long_ids <= failed_ids
    assert len(rows)==q["requests"]==q["completed"]+len(failures)
    assert len(p["workers"]) == len(cfg["cells"]) == 128
    assert all(r["arrival_ns"] < meta["seconds"]*10**9 for r in rows)
    assert sum(r["output_tokens"] for r in rows if r["id"] not in failed_ids)==q["output_tokens"]
    assert p["selection"]["calls"] >= len(rows)
    memory = defaultdict(Counter)
    with (folder/"memory.csv").open(encoding="utf8") as f:
        for line in csv.DictReader(f):
            b = memory[line["sample"]]
            b["pss"] += int(line["pss_kib"])
            b["swap"] += int(line["swap_kib"])
            b["avail"] = int(line["wsl_available_kib"])
            b["total"] = int(line["wsl_total_kib"])
    peak = {k: max(row[k] for row in memory.values())/2**20 for k in ("pss","swap","total")}
    peak["minimum_available"] = min(row["avail"] for row in memory.values())/2**20
    s = meta["seconds"]
    sample = dict(start_s=meta.get("start_s",0),duration_s=s,requests=len(rows),overlength=len(long_ids),
                  other_failures=len(failed_ids-long_ids),completed=q["completed"],
                  failure_reasons=dict(Counter(r["state"]["failure"].get("stage","other") for r in failures)),
                  arrival_rate=len(rows)/s,output=q["output_tokens"],prompt=q["input_tokens"],
                  eligible_output=sum(r["output_tokens"] for r in rows if r["id"] not in long_ids),
                  batches=p["counts"]["batches"],total_s=p["total_s"],replay_s=t["replay"],
                  realtime=s/p["total_s"],replay_realtime=s/t["replay"],
                  seconds_per_sim_minute=60*p["total_s"]/s,
                  selection_calls=p["selection"]["calls"],selection_s=p["selection"]["wall_s"],
                  memory_gib=peak,stages=t)
    print(json.dumps(sample,indent=2))
    return meta,sample

def estimate(first,second):
    meta,a = load(first)
    other,b = load(second)
    assert a["duration_s"] == 7200 and a["start_s"]==0
    assert meta["source_sha256"]==other["source_sha256"] and meta["max_len"]==other["max_len"]
    assert meta["day"]==other["day"] and meta["windows"]==other["windows"]
    assert meta["day"]["requests"] == 391827
    assert a["eligible_output"]==meta["windows"][0]["eligible_output"]
    def cost(row, metric):
        # Interpolate seconds of real time per simulated second. This captures
        # the change in parallelism between low and high arrival rates.
        x, y = [z[metric]/z["duration_s"] for z in (a,b)]
        low,high = [z["replay_s"]/z["duration_s"] for z in (a,b)]
        f = (row[metric]/7200 - x)/(y-x)
        return 7200*(low+f*(high-low))
    rows = []
    for j,row in enumerate(meta["windows"]):
        r = dict(start_hour=j*2,**row,arrival_rate=row["requests"]/7200,
                 replay_estimate_s=cost(row,"eligible_output"),
                 request_based_s=cost(row,"requests"))
        rows.append(r)
    t = a["stages"]
    fixed = sum(t[k] for k in ("imports","cell_init","bind_and_enqueue","shutdown"))
    scaled = (t["inputs"]+t["collect"]+t["qos_export"])*meta["day"]["requests"]/a["requests"]
    scaled += (t["engine"]+t["network"])*12
    overhead = fixed+scaled
    estimates = dict(interpolation=overhead+sum(r["replay_estimate_s"] for r in rows),
                     by_arrival_rate=overhead+sum(r["request_based_s"] for r in rows),
                     constant_token_speed_low=overhead+a["replay_s"]*meta["day"]["eligible_output"]/a["eligible_output"],
                     constant_token_speed_high=overhead+b["replay_s"]*meta["day"]["eligible_output"]/b["eligible_output"])
    results = {k:dict(hours=v/3600, realtime=86400/v, seconds_per_sim_minute=v/1440) for k,v in estimates.items()}
    print("day",meta["day"],"overhead seconds",overhead,"estimates",results)
    target = Path(first)
    with (target/"day_windows.csv").open("w",encoding="utf-8-sig",newline="") as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    (target/"day_estimate.json").write_text(json.dumps(dict(
        source_sha256=meta["source_sha256"],max_context=meta["max_len"],measured=[a,b],day=meta["day"],
        fixed_s=fixed,scaled_non_replay_s=scaled,estimates=results,windows=rows),indent=2),encoding="utf8")

if __name__=="__main__":
    if len(sys.argv)==2:
        load(sys.argv[1])
    else:
        estimate(*sys.argv[1:])

