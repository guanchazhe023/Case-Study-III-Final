"""Report arrival-cohort SLO throughput. Check for drain between pulses."""
import json
import math
import sys
from pathlib import Path
from collections import Counter

root = Path(sys.argv[1])/"fresh"
def read(name):
    return json.loads((root/(name+".json")).read_bytes())

cfg = read("pulses")
q = read("qos")
assert q["scope"] == "generation" and not q["failed"]
rows = read("requests")
groups = []
for index, rate in enumerate(cfg["rates"]):
    data = [r for r in rows if r["id"].startswith(f"r{index:03}-")]
    assert len(data) == rate * cfg["seconds"]
    start = min(r["arrival_ns"] for r in data)
    finish = max(r["completed_ns"] for r in data)
    if groups:
        assert start > groups[-1]["finish_ns"], "previous pulse has not drained"
    def quantile(name, ratio):
        return sorted(r[name] for r in data)[math.ceil(len(data)*ratio)-1]
    passed = sum(r["slo"] for r in data)
    assert passed == sum(r["ttft_ms"]<=2000 and r["tpot_ms"]<=200 for r in data)
    load = Counter(r["cell"] for r in data)
    duration = (finish-start)*1e-9
    peak = active = 0
    for _,d in sorted([(r["arrival_ns"],1) for r in data]+[(r["completed_ns"],-1) for r in data]):
        active += d
        peak = max(peak, active)
    row = dict(rate=rate, rows=len(data), passed=passed, slo_pct=round(100*passed/len(data),2),
               goodput=passed/cfg["seconds"],ttft_p95=round(quantile("ttft_ms",.95),2),
               tpot_p95=round(quantile("tpot_ms",.95),2), cells=len(load),peak_outstanding=peak,
               elapsed_s=round(duration,3), goodput_with_drain=round(passed/duration,2),
               ttft_misses=sum(r["ttft_ms"]>2000 for r in data),
               tpot_misses=sum(r["tpot_ms"]>200 for r in data),start_ns=start,finish_ns=finish)
    groups.append(row)
    print(row)
assert len(rows)==sum(g["rows"] for g in groups) and q["slo_count"]==sum(g["passed"] for g in groups)
(root/"capacity.json").write_text(json.dumps(dict(config=cfg,groups=groups),indent=2))

