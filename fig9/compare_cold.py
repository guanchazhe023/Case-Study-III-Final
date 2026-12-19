"""Check cold Fast A/B results and measure Linux process-tree PSS at each sample."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys


def measure(folder):
    root = Path(folder)/"fresh"
    def read(name):
        return json.loads((root/name).read_bytes())
    p = read("profile.json")
    workers = p["workers"]
    pids = {worker["pid"] for worker in workers.values()}
    assert len(workers) == len(pids)
    pss, uss, swap = Counter(), Counter(), Counter()
    with (root/"memory.csv").open() as f:
        for row in csv.DictReader(f):
            i = row["sample"]
            pss[i] += int(row["pss_kib"])
            swap[i] += int(row["swap_kib"])
            if int(row["pid"]) in pids:
                uss[i] += int(row["uss_kib"])
    q = read("qos.json")
    assert q == p["quality"]
    signature = {name:read(name) for name in
                 ("scenario.json","requests.json","failures.json","qos.json","workload.json","digests.json")
                 if (root/name).exists()}
    signature.update(counts=p["counts"], network=p["network"], events=p["communication_log"]["events"],
                     batches={key:w["batches"] for key,w in workers.items()}, selections=p["selection"]["calls"])
    assert sum(signature["batches"].values()) == p["counts"]["batches"]
    return signature, dict(cells=len(workers), requests=q["requests"], completed=q["completed"],
        failed=q.get("failed",0), batches=p["counts"]["batches"], output_tokens=q["output_tokens"],
        total_s=p["total_s"], replay_s=p["stages"]["replay"], select_s=p["selection"]["wall_s"],
        init_s=p["stages"]["cell_init"], peak_pss_mib=max(pss.values())/1024,
        peak_worker_uss_mib=max(uss.values())/1024, peak_swap_mib=max(swap.values())/1024)


if __name__ == "__main__":
    first, last = sys.argv[1:]
    a, x = measure(first)
    b, y = measure(last)
    assert a.keys()==b.keys()
    for k in a:
        assert a[k]==b[k], k
    result = dict(reference=first, candidate=last, before=x, after=y, identical=list(a),
                  replay_speedup=x["replay_s"]/y["replay_s"], total_speedup=x["total_s"]/y["total_s"],
                  pss_reduction_pct=100*(1-y["peak_pss_mib"]/x["peak_pss_mib"]))
    print(json.dumps(result,indent=2))
    (Path(last)/"comparison.json").write_text(json.dumps(result,indent=2))

