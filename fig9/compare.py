"""Check output equivalence before comparing timings. Run in the result folder."""
import json
from collections import Counter
from pathlib import Path
import sys

def read(label):
    data=json.loads(Path(label+".json").read_text())
    assert data["status"]=="completed" and data["completed"]==data["requests"]==168
    assert data["received"]==data["expected"]==47442
    return data

base=read("base")
def compare(label):
    d=read(label)
    for key in ("trace_sha256","config_sha256","hashes"):
        assert d[key]==base[key], (label,key)
    def logical_counts(run):
        counts = Counter(run["summary"]["counts"])
        # The same communication is priced at a different process boundary.
        for source in ("cell", "isolated", "reused", "partial_reuse"):
            counts["priced"] += counts.pop(source, 0)
        return counts
    assert logical_counts(d) == logical_counts(base), (label, "counts")
    for key in ("tokens","content_hit_tokens","scheduler_hit_tokens","peak_kv_bytes","omitted_rows"):
        assert d["summary"][key]==base["summary"][key],(label,key)
    phases=[d[k] for k in ("imports_config","init","wall","report_and_close")]
    assert d["args"]["cache"] is False and "estimate_cache" not in d["summary"]
    if label == "cell":
        workers = d["summary"]["cell_compute"]
        assert len(workers) == len({w["pid"] for w in workers.values()}) == 16
        traffic = Counter()
        for cell, worker in workers.items():
            messages = Counter(worker["messages"])
            # Specific to this static, no-migration, offline Fig. 9 case.
            assert messages.keys() <= {"admit_cell_request", "plan_step", "complete_step",
                                       "complete_for_resume", "storage_snapshot"}, (cell, messages)
            paired = messages["complete_for_resume"]
            assert messages["plan_step"] + paired == worker["batches"], cell
            assert messages["complete_step"] + paired == worker["batches"], cell
            assert messages["storage_snapshot"] == 1, cell
            traffic.update(messages)
        assert traffic["admit_cell_request"] == d["requests"]
        assert sum(w["batches"] for w in workers.values()) == d["summary"]["counts"]["batches"]
        print("Cell commands", dict(traffic))
    print(label, *(round(x,4) for x in phases),round(sum(phases),4),d["summary"].get("primed_metadata",0))
print("run imports_config init online report_close total primed_metadata")
for label in sys.argv[1:] or [name for name in ("base","sample","lifecycle","cell")
                             if Path(name+".json").exists()]:
    compare(label)
