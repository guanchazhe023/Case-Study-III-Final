"""Correlations in consecutive ~5-minute segments of the same replay."""
from pathlib import Path
import csv,json,sys,statistics as st
from bisect import bisect_right
from collections import Counter
root=Path(sys.argv[1])/"fresh"
cfg=json.loads((root/"scenario.json").read_text(encoding="utf8"))
results=json.loads((root/"requests.json").read_text(encoding="utf8"))
marks=[json.loads(x) for x in (root/"progress.jsonl").read_text().splitlines() if x]
# Exclude drainage and startup. Use the actual measured interval lengths.
marks=[m for m in marks if m["at"]<=7200][::5]
bounds=[round(m["at"]*1e9) for m in marks]
rows=[Counter() for _ in marks[:-1]]
for r in results:
    i=bisect_right(bounds,r["arrival_ns"])-1
    if 0<=i<len(rows):
        rows[i].update(arrivals=1,prompt=r["input"],requested_output=r["output"])
    j=bisect_right(bounds,r["completed_ns"])-1
    if 0<=j<len(rows):
        rows[j].update(done=1,out=r["output"])
for i,(a,b) in enumerate(zip(marks,marks[1:])):
    dur=b["at"]-a["at"]
    real=b["elapsed_s"]-a["elapsed_s"]
    batch=b["batches"]-a["batches"]
    r=rows[i]
    r.update(start_s=a["at"],duration_s=dur,wall_s=real,batches=batch,
        mean_target=r["requested_output"]/r["arrivals"],mean_prompt=r["prompt"]/r["arrivals"],
        sim_s_per_wall_s=dur/real,wall_s_per_300=real/dur*300,
        req_s=r["arrivals"]/dur,in_s=r["prompt"]/dur,out_s=r["out"]/dur,
        offered_out_s=r["requested_output"]/dur,batches_s=batch/dur,throughput=r["out"]/real)
with (root/"rates.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
def corr(x,y):
    return st.correlation([r[x] for r in rows],[r[y] for r in rows])
print("segments",len(rows),"end",marks[-1]["at"])
for x in ("mean_target","mean_prompt","in_s","req_s","offered_out_s","out_s","batches_s"):
    print(x,"vs normalized wall, realtime factor, throughput",*[round(corr(x,y),3) for y in ("wall_s_per_300","sim_s_per_wall_s","throughput")])
for r in (rows[0],rows[len(rows)//2],rows[-1]):
    print({k:round(v,2) for k,v in r.items()})

