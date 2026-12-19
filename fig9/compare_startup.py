"""Exact Fast cold-start comparisons. Supply paths containing fresh/profile.json."""
import sys
import csv
import json
from pathlib import Path
from collections import defaultdict


def report(base):
    def read(name):
        return json.loads((base/name).read_text(encoding='utf8'))
    p=read('profile.json')
    workers=p['workers']
    assert len({x['pid'] for x in workers.values()})==len(workers)
    batches={}
    for key,w in workers.items():
        f=read(f"worker-{w['pid']}.json")
        assert w["batches"]>0 and f["pid"]==w["pid"]
        assert all(f["counts"][name]==1 for name in ("ready","bind","request_runner","close"))
        assert len(f['batches_sha256'])==64
        batches[key]=(w["batches"],f['batches_sha256'])
    assert sum(x[0] for x in batches.values())==p["counts"]["batches"]
    print(base.parent.name,len(workers),'workers',p['counts']['batches'],'batches',
          'init',round(sum(p['stages'][k] for k in ['engine','network','cell_init']),3),
          'total',round(p['total_s'],3))
    if (base/'memory.csv').exists():
        totals=defaultdict(lambda:defaultdict(int))
        pids={x["pid"] for x in workers.values()}
        with (base/"memory.csv").open() as stream:
            for r in csv.DictReader(stream):
                s=totals[r['sample']]
                s["live"]+=int(r["pid"]) in pids
                s["pss"]+=int(r["pss_kib"])
                s["swap"]+=int(r["swap_kib"])
                if int(r["pid"]) in pids:
                    s["uss"]+=int(r["uss_kib"])
                s["avail"]=int(r["wsl_available_kib"])
        peaks={k:max(s[k] for s in totals.values()) for k in ("live","pss","swap","uss")}
        peaks["min_available_kib"]=min(s["avail"] for s in totals.values())
        print("sampled KiB",peaks,"private per worker MiB",round(peaks["uss"]/len(workers)/1024,1))
    return dict(**{k:read(k) for k in ("scenario.json","requests.json","qos.json","digests.json")},
                failures=read("failures.json") if (base/"failures.json").exists() else [],
                batches=batches,counts=p["counts"],network=p["network"])


if __name__=="__main__":
    first,*rest=[report(Path(p)/"fresh") for p in sys.argv[1:]]
    for idx,actual in enumerate(rest,1):
        for key in first:
            assert first[key]==actual[key],(idx,key)
    if rest:
        print("Exact equality:",list(first))

