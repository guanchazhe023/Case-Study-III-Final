"""Independent offline checks of native Fast results, link samples and pie weights."""
from pathlib import Path
from math import ceil, isclose
import csv, json, sqlite3, struct, sys, zlib
from collections import Counter

root = Path(sys.argv[1])
def read(file):
    return json.loads((root/file).read_text(encoding="utf8"))

profile = read("profile.json")
cfg = read("scenario.json")
quality = read("qos.json")
requests = read("requests.json")
net = read("network/network_result.json")
assert quality == profile["quality"]
assert net["checks"]["passed"]
failures=read("failures.json") if (root/"failures.json").exists() else []
assert len(requests)==quality["completed"]
assert len(failures)==quality.get("failed",0)
assert len(requests)+len(failures)==len(cfg["requests"])==quality["requests"]
failed={f["id"] for f in failures}
assert len(failed)==len(failures)
assert all(f["state"]["status"]=="failed" for f in failures)
assert len({r["id"] for r in requests})==len(requests)
assert sum(w["batches"] for w in profile["workers"].values()) == profile["counts"]["batches"]
assert Counter(r["cell"] for r in requests)==quality["by_cell"]
if profile.get("selection"):
    assert 0<profile["selection"]["wall_s"]<=profile["stages"]["replay"]
    assert profile["selection"]["calls"]>=len(requests)
if list(root.glob("worker-*.json")):
    widths=Counter()
    for w in profile["workers"].values():
        worker=read(f"worker-{w['pid']}.json")
        if worker.get("batch_widths"):
            assert sum(worker["batch_widths"].values())==w["batches"]
            widths.update(worker["batch_widths"])
    if widths:
        assert sum(widths.values())==profile["counts"]["batches"]
        print("requests per scheduled batch",dict(widths))
for row,source in zip(requests,(r for r in cfg["requests"] if r["id"] not in failed),strict=True):
    if "cell" in source:
        assert row["cell"]==source["cell"]
    assert (row["id"],row["arrival_ns"],row["input"],row["output"])==(
        source["id"],source["arrival_ns"],source["input_tokens"],source["output_tokens"])
    assert row["completed_ns"]<=cfg["horizon_ns"]
    assert isclose(row["e2e_ms"],(row["completed_ns"]-row["arrival_ns"])/1e6)
    assert row["slo"] == (row["ttft_ms"]<=2000 and row["tpot_ms"]<=200)
assert sum(r["slo"] for r in requests) == quality["slo_count"]
assert sum(r["input"] for r in requests) == quality["input_tokens"]
assert sum(r["output"] for r in requests) == quality["output_tokens"]
for name in ("e2e_ms","ttft_ms","tpot_ms"):
    x=sorted(r[name] for r in requests)
    for k in (50,95,99):
        assert quality[name][f"p{k}"]==x[ceil(len(x)*k/100)-1]
with (root/"slices.csv").open(encoding="utf-8-sig") as f:
    slices=list(csv.DictReader(f))
assert isclose(sum(float(r["pct"]) for r in slices),100)
assert isclose(sum(float(r["sec"]) for r in slices),profile["total_s"])
assert isclose(sum(profile["stages"].values()),profile["total_s"])

# Read only this case's freshly generated numeric physical blocks (OSAB2).
db=sqlite3.connect((root/"network/physical_state.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
records=[]
for link,blob in db.execute("select link,value from attributes order by link,time"):
    raw=zlib.decompress(blob)
    assert raw[:6]==b"OSAB2\0"
    pos=10+int.from_bytes(raw[6:10],"little")
    h=json.loads(raw[10:pos])
    arrays=[]
    for typecode,n in h["arrays"]:
        fmt=f"<{n}{typecode}"
        arrays.append(struct.unpack_from(fmt,raw,pos))
        pos+=struct.calcsize(fmt)
    assert pos==len(raw)
    for t,g,i in zip(*(arrays[h[key]] for key in ("times","group_ids","row_ids")),strict=True):
        fields=h["groups"][g][0]
        def field(key):
            if key in fields["constants"]:
                return fields["constants"][key]
            return arrays[fields["columns"][key]["array"]][i]
        records.append(dict(link=link,time_s=t,distance_km=field("distance_km"),
                            propagation_ms=field("propagation_delay_s")*1e3))
db.close()
assert len(records)==net["physical_counts"]["records"]
for link in sorted(set(r["link"] for r in records)):
    group=[r for r in records if r["link"]==link]
    assert [r["time_s"] for r in group]==net["boundary_sample_times_s"]
    distances=[r["distance_km"] for r in group]
    assert max(distances)>min(distances)
print("network",net["checks"]["snapshot_count"],"snapshots",len(net["boundary_sample_times_s"]),"boundaries")
with (root/"link_samples.csv").open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=records[0].keys())
    w.writeheader()
    w.writerows(records)
print("OK",len(requests),"requests",len(records),"link records",len(slices),"slices")

