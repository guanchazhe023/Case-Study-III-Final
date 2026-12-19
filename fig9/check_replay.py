"""Reconcile wall spans on Linux CLOCK_MONOTONIC and aggregate Cell CPU separately."""
from collections import Counter
from heapq import merge
from pathlib import Path
from struct import Struct
import json
import sys

root = Path(sys.argv[1]) / "fresh"
def read(name):
    return json.loads((root/name).read_text(encoding="utf8"))

p, r = read("profile.json"), read("replay.json")
cpu, calls, batches, streams = Counter(), Counter(), Counter(), []
workers = []
bound, planner_ns, planner_counts = Counter(), Counter(), Counter()

def spans(path):
    record = Struct("<QQI")
    with path.open("rb") as src:
        while block := src.read(record.size * 4096):
            yield from record.iter_unpack(block)

def events(rows, worker, expected=None, expected_calls=None):
    previous = count = total = 0
    da, dw = int(worker), int(not worker)
    for start, end, n in rows:
        assert previous <= start <= end
        previous = end
        if worker:
            batches[n] += 1
        count += 1
        total += n
        if start != end:
            yield start, da, dw
            yield end, -da, -dw
    if expected is not None:
        assert total == expected and count == expected_calls

for cell, info in p["workers"].items():
    if not info["batches"] and not (root/f"worker-{info['pid']}.json").exists():
        continue
    w = read(f"worker-{info['pid']}.json")
    a = w["replay"]
    bound.update(a.get("bound") or {})
    planner_counts.update(a.get("planner_counts", {}))
    planner_ns.update(a.get("planner_ns", {}))
    assert w["counts"]["advance"] == a["calls"]["local_loop"]
    rows = a["intervals"] if "intervals" in a else spans(root/f"active-{info['pid']}.bin")
    streams.append(events(rows, True, info["batches"], w["counts"]["advance"]))
    cpu.update(a["cpu"])
    calls.update(a["calls"])
    workers.append(sum(a["cpu"].values())/1e9)
rows = ((a,b,0) for a,b in r["waits"]) if r["waits"] is not None else spans(root/"main_wait.bin")
streams.append(events(rows, False))
overlap = Counter()
parallel = Counter()
last = active = waiting = 0
for tick, da, dw in merge(*streams):
    if active or waiting:
        overlap[bool(active),bool(waiting)] += tick-last
        parallel[active] += tick-last
    last = tick
    active += da
    waiting += dw
    assert active >= 0 and waiting in (0,1)
assert active == waiting == 0
ns = r["ns"]
grants = {int(k):v for k,v in r["grants"].items()}
assert sum(k*v for k,v in grants.items()) == sum(batches.values())
assert sum(k*v for k,v in batches.items()) == p["counts"]["batches"] == calls["compute"]
assert overlap[True,True]+overlap[False,True] == ns.get("single_rpc",0)+ns.get("wait",0)
wall = sum(ns.values())
assert 0 <= p["stages"]["replay"] - wall/1e9 < .02
assert calls["plan"] >= calls["compute"]
if bound:
    assert bound["ordinary_fallback"] == calls["operator_quote"] == calls["comm_planner"]
if planner_counts:
    assert sum(planner_counts.values()) == calls["comm_planner"]
    assert sum(planner_ns.values()) <= cpu["comm_planner"]
union = overlap[True,True] + overlap[True,False]
summed = sum(k*v for k,v in parallel.items())
assert union <= wall
def breakdown(t, counts):
    return {k:dict(seconds=v/1e9,pct=v*100/sum(t.values()),calls=counts[k])
            for k,v in sorted(t.items(), key=lambda row:-row[1])}
s = dict(replay_s=wall/1e9,main_thread_cpu_s=r["main_cpu_ns"]/1e9,
         main_process_cpu_s=r["process_cpu_ns"]/1e9,
         cell_cpu_s=sum(cpu.values())/1e9,cell_cpu_range_s=[min(workers),max(workers)],
         wall=breakdown(ns,r["calls"]),cell=breakdown(cpu,calls),
         rpc=sum(batches.values()),rounds=sum(v for k,v in grants.items() if k),
         zero_batches=batches[0],single_grants=grants.get(1,0),peak_grant=max(grants),
         wait_with_worker_s=overlap[True,True]/1e9,wait_without_worker_s=overlap[False,True]/1e9,
         parent_overlap_s=overlap[True,False]/1e9,worker_active_union_s=union/1e9,
         active_mean=summed/union,active_mean_full=summed/wall,
         active_one_pct=100*parallel[1]/union,
         active_seconds={k:v/1e9 for k,v in sorted(parallel.items()) if k and v},
         planner=breakdown(planner_ns, planner_counts),
         batches_per_call=batches,communication_plan_counts=bound,
         comm_stats=r["comm_stats"],scoring=r["examples"])
for k,v in s.items():
    if k in ("wall","cell"):
        print(k)
        for name,t in v.items():
            print(name,round(t["seconds"],4),round(t["pct"],2),t["calls"])
    elif k=="batches_per_call":
        print(k, v.most_common(10))
    elif k not in ("scoring","active_seconds"):
        print(k,v)
(root/"replay_summary.json").write_text(json.dumps(s,indent=2),encoding="utf8")
