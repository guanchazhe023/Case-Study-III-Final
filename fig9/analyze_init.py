"""Account for elapsed startup time once, splitting overlapping slots equally."""
from collections import Counter,defaultdict
import json,sys
from pathlib import Path

folder=Path(sys.argv[1])/"fresh"
p=json.loads((folder/"profile.json").read_bytes())
cells=[s for s in p["startup"] if s["phase"]=="cells"]
n=cells[0]["workers"]
all_rows={}
for file in folder.glob("init-*.jsonl"):
    rows=sorted(json.loads(line) for line in file.read_text().splitlines())
    all_rows[rows[0][1]]=rows

def index(rows):
    return {r[3]:r[0] for r in rows}

def spans(rows,func):
    starts=[r for r in rows if r[3]==func+".begin"]
    ends=[r for r in rows if r[3]==func+".end"]
    for start,end in zip(starts,ends,strict=True):
        assert start[0] < end[0]
        yield start,end

parent=all_rows[p["pid"]]
pool=index(parent)
server=next(a for a in all_rows.values() if a[0][3]=="server")
template=index(server)
begin,end=pool["pool"],pool["pool.end"]
cut=template["preloaded"]
assert begin < cut < end
time=Counter()
time["preload"]=cut-begin
server_scans=list(spans(server,"_package_python_manifest"))
total_scans=sum(r[3]=="_package_python_manifest.end" for rows in all_rows.values() for r in rows)
final_checks=[(a,b) for a,b in spans(server,"vllm030_source_identity")
              if a[4][0]=="confirm_case_release"]
time["confirm"]=sum(b[0]-a[0] for a,b in final_checks)
print("all process scans",total_scans,"server package scans",len(server_scans),"final checks",len(final_checks))
worker_phases=Counter()
calls=Counter()
by_stage=Counter()
validation=Counter()
files=Counter()
busy=Counter()
threads=defaultdict(list)
assigned={}
meta={}
for row in parent:
    ts,pid,tid,stage,val,cpu=row
    if stage=="cell":
        assigned[tid]=val
    if tid in assigned:
        threads[assigned[tid]].append(row)
    if stage=="cell.end":
        del assigned[tid]
assert set(threads)==set(p["workers"])

for cell,rows in threads.items():
    at=index(rows)
    pid=next(r[4] for r in rows if r[3]=="send")
    assert pid==p["workers"][cell]["pid"]
    w=all_rows[pid]
    worker=index(w)
    # The template's first imports overlap network construction and six parent slots.
    def add(label,a,b):
        assert b>=a
        time[label]+=(max(cut,b)-max(cut,a))/n
    add("parent_before",at["cell"],at["queue"])
    add("fork_wait",at["queue"],at["send"])
    add("parent_after",at["received"],at["cell.end"])
    start=next(r[0] for r in w if r[3]=="vllm030_source_identity.begin")
    add("pipe",at["send"],start)
    add("pipe",worker["worker.ready"],at["received"])
    sc=json.loads((folder/f"worker-{pid}.json").read_bytes())
    worker_phases.update(sc["startup_s"])
    manifest=0
    checks=0
    for a,b in spans(w,"_package_python_manifest"):
        calls[tuple(a[4])]+=1
        files[b[4]]+=1
        manifest+=b[0]-a[0]
        part=("identity" if a[0]<sc["start_ns"]+round(sc["startup_s"]["identity"]*1e9) else
              "kv" if a[0]<worker["allocated"] else "backend")
        by_stage[part]+=(b[0]-a[0])/1e9
        if a[4][0]=="vllm030_allocator_source_identity":
            checks+=b[0]-a[0]
            validation[part]+=(b[0]-a[0])/1e9
    for a,b in spans(w,"vllm030_source_identity"):
        busy[tuple(a[4])]+=(b[0]-a[0])/1e9
        checks+=b[0]-a[0]
        part={"_vllm030_pipe_worker":"identity","allocate_vllm030_model_cache":"kv"}.get(a[4][0],"backend")
        validation[part]+=(b[0]-a[0])/1e9
    elapsed=worker["worker.ready"]-start
    sched=(sc["startup_s"]["scheduler_first"]+sc["startup_s"]["scheduler_session"])*1e9
    assert elapsed>checks+sched and checks>=manifest
    time["manifest"]+=manifest/n
    time["release_other"]+=(checks-manifest)/n
    time["schedulers"]+=sched/n
    time["worker_other"]+=(elapsed-checks-sched)/n
    meta[cell]=dict(total=(at["cell.end"]-at["cell"])/1e9,before=(at["queue"]-at["cell"])/1e9,
                    fork=(at["send"]-at["queue"])/1e9,after=(at["cell.end"]-at["received"])/1e9,
                    child=elapsed/1e9,manifest=manifest/1e9,checks=checks/1e9,main_cpu=(rows[-1][5]-rows[0][5])/1e9)
    if "hw" in at:
        before=["cell","hw","hw.done","plan","execution","create.backend","budget","budget.done","scheduler.parent","process","queue"]
        for a,b in zip(before,before[1:]):
            meta[cell][a+"_duration"]=(at[b]-at[a])/1e9
            meta[cell][a+"_cpu"]=next(r[5] for r in rows if r[3]==b)/1e9-next(r[5] for r in rows if r[3]==a)/1e9
time["slots_idle"]=end-begin-sum(time.values())
assert time["slots_idle"]>=0
span=(end-begin)/1e9
assert abs(span-p["stages"]["cell_init"])<0.2
print("pool s",span,"cell stage s",p["stages"]["cell_init"],"first report after",cells[0]["wall_s"])
print("template vs pool",{k:round((v-begin)/1e9,3) for k,v in template.items() if k in
      ("server","sdk","guard","config","scheduler","astermind","verify","inspect","freeze","preloaded")})
print("per cell workers ms",{k:round(1000*v/len(threads),2) for k,v in worker_phases.items()})
print("package scans",calls,files,"source identity inclusive s",busy)
print("scan seconds in worker phases",by_stage)
print("worker phases minus source verification (ms)",{k:round((v-validation[k])/len(threads)*1000,2)
                                  for k,v in worker_phases.items() if k in validation})
print("parent package scans",sum(r[3]=="_package_python_manifest.begin" for r in parent))
for key,ns in time.items():
    print(key,round(ns/1e9,4),round(ns/1e7/span,2),"%")
later=[v for k,v in meta.items() if k not in cells[0]["active"]] or list(meta.values())
print("after first group mean seconds",{k:round(sum(m[k] for m in later)/len(later),4) for k in later[0]})
report=dict(pool_s=span,slots=n,seconds={k:v/1e9 for k,v in time.items()},cells=meta,
            manifest_calls=sum(files.values()),files_per_scan=list(files),server_scans=len(server_scans),
            all_process_scans=total_scans,
            worker_total_s=dict(worker_phases),manifest_total_s=dict(by_stage),checks_s=dict(validation))
(folder/"initialization.json").write_text(json.dumps(report,indent=2))

