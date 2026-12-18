from pathlib import Path
import time,json,gzip,sys,os,hashlib,resource
from collections import Counter
start=time.perf_counter()
from astermind.builder.config import SimulationConfig
from astermind.engine.simulation import Simulation
from astermind.common.bootstrap import activate
activate()
from astermind.engine.compute.fast_mode.summary import FastSummary
from astermind.engine.clock import stamp
label,folder,cut,repeat,horizon,policy,mode=sys.argv[1:8]
cut=float(cut);repeat=int(repeat)
dest=Path(label)
def save(ext,row):
    dest.with_suffix('.tmp').write_text(json.dumps(row,separators=(',',':')))
    dest.with_suffix('.tmp').replace(dest.with_suffix(ext))
def status(phase,**data):
    row=dict(phase=phase,host=time.perf_counter()-start,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,**data)
    save('.progress',row)
    if phase!='progress': print(json.dumps(row)[:400],flush=True)
def digest(obj):
    h=hashlib.sha256()
    for part in (obj if isinstance(obj,list) else [obj]):
        h.update(json.dumps(part,sort_keys=True,separators=(',',':')).encode())
        h.update(b'\n')
    return h.hexdigest()
def workload():
    prev={}
    accepted=set(json.load(open(os.environ['KEEP']))) if os.getenv('KEEP') else None
    with gzip.open('wc2.gz') as f:
        for line in f:
            row=json.loads(line)
            if row['arrival_time_s']>=cut: break
            if accepted and row['request_id'] not in accepted: continue
            sid=row['session_id'];rid=row['request_id']; p=row['prompt_tokens'];o=row['output_tokens']
            u=row['turn_index'];old,last,turn=prev.get(sid,(None,0,-1))
            assert u==turn+1 and row['output_bytes']==4*o
            if last!=row['context_tokens_before_turn']:
                old=None; prof['mismatch']+=repeat
            prev[sid]=(rid,p+o,u)
            for k in range(repeat):
                tag=f'copy{k}:' if k else ''
                prof['tokens']+=o;prof['turns']+=int(bool(u))
                yield dict(id=tag+rid,arrival_ns=round(row['arrival_time_s']*1e9),user_device=row['effective_gateway']+'/terminal',input_tokens=p,output_tokens=o,input_bytes=row['input_bytes'],output_bytes_per_token=4,session_id=tag+sid,context_id=tag+rid,parent_context_id=(tag+old if old else None))
prof=Counter()
spec=json.loads((Path(folder)/'scenario.json').read_text())
for c in spec['cells']: c.update(prefix_caching=True,fast_kv_pool_blocks=193904)
spec.update(horizon_ns=int(horizon)*10**9,cell_selection=policy,requests=list(workload()))
if os.getenv("LOCAL_HISTORY"):spec["fast_cell_local_history"]=True
if os.getenv('EXTRA_SLOTS'):
    for c in spec["cells"]: c["max_requests"]=int(os.environ["EXTRA_SLOTS"])
if os.getenv('MODEL'): 
    from adapt_model import replace
    replace(spec,os.environ['MODEL'])
if os.getenv('RIGID'):
    spec['fast_formation_distances_km']={v:1.0 for v in spec['physical_link_bindings'].values() if v.startswith("cell_isl:")}
status('input',profile=prof,n=len(spec['requests']))
cfg=SimulationConfig.model_validate(spec);del spec
status('validated')
checks=mode.startswith('check')
n=0;bh=hashlib.sha256();sh=hashlib.sha256()
def step(row):sh.update(bytes.fromhex(digest(stamp(row))))
def batch(row):
    global n
    n+=1
    if "cross_frame" in row:
        prof["cross."+str(row.get("runtime_reason",row["cross_frame"]))]+=1
    if checks:bh.update(bytes.fromhex(digest({k:v for k,v in row.items() if 'wall' not in k})))
    if n==1 or n%10000==0:status('progress',steps=n,sim=float(sim.loop.now_s),online=time.perf_counter()-online,remain=sim._remaining_requests)
paired=mode.endswith('++')
with Simulation(cfg,on_batch_complete=None if paired else batch) as sim:
    summary=FastSummary(sim,on_step=step if checks and not paired else None,**(dict(compact_history=bool(os.getenv("SPAN")),pair_steps=True,overlap_cells=mode.endswith("+++")) if paired else {}),**({'compact_network':True} if mode.endswith('+') and not os.getenv('FULL') else {}))
    if paired and checks:
        # Observation-only harness: retain coalescing guards but hash the
        # original native objects and batches without injecting callbacks.
        for key,cell in sim.cells.items():
            observe=cell.steps.native_step
            def native(st,cell=cell,observe=observe):
                observe(st)
                step({"start_time_s":cell._inflight[1],"end_time_s":sim.loop.now_s,"step":cell._step_record(st)})
            cell.steps.native_step=native
            observed=sim.executors[key].records
            prior=observed.observe
            def audit(row,prior=prior):
                prior(row)
                batch(row)
            observed.observe=audit
    if os.getenv('VERIFY_HOPS'):
        memo=summary.hop_times
        calc=memo.arrival
        def audited(link,first,second,at,size,scale):
            value=calc(link,first,second,at,size,scale)
            ref=memo.net._edge_transfer(link,first,second,at,size,False,bandwidth_fraction=scale)
            assert value==ref['arrival_s'],(link,at,size,value,ref['arrival_s'])
            prof['checked_hops']+=1
            return value
        memo.arrival=audited
    if os.getenv('KEEP'): print('KV storage',str(next(iter(sim.cells.values())).backend.runtime_info.get('kv_group_geometry'))[:400],flush=True)
    status('started')
    online=time.perf_counter()
    if paired:
        import threading
        stop=threading.Event()
        import bisect
        arrivals=sorted(r.arrival_ns for r in cfg.requests)
        def observe():
            while not stop.wait(10) and not checks:
                now=float(sim.loop.now_s)
                issued=bisect.bisect_right(arrivals,round(now*10**9))
                done=len(arrivals)-sim._remaining_requests
                loads={key:len(c._requests)-len(c._completed)-len(c._failed) for key,c in sim.cells.items()}
                args=dict(steps=summary.counts['batches'],sim=now,online=time.perf_counter()-online,remain=sim._remaining_requests,issued=issued,terminal=done,outstanding=issued-done,current_cells=loads,preemptions=summary.counts['preemptions'])
                status('progress',**args)
                with open(label+'.samples','a') as sample:
                    sample.write(json.dumps(args,separators=(',',':'))+chr(10))
        watcher=threading.Thread(target=observe,daemon=True)
        watcher.start()
    try:
        result=sim.run()
    except Exception as error:
        stop.set()
        watcher.join()
        state=Counter((v.get("cell"),v["status"]) for v in sim.state.values())
        save(".failed",dict(host=time.perf_counter()-start,sim=float(sim.loop.now_s),terminal=len(sim.state)-sim._remaining_requests,steps=summary.counts["batches"],reason=str(error)[:1500],by_cell=state.most_common()))
        raise
    if paired:
        stop.set();watcher.join()
        n=summary.counts['batches']
    elapsed=time.perf_counter()-online
    status('done',elapsed=elapsed,steps=n)
    stats=summary.report()
    hits=stats.pop('scheduler_hit_tokens');content=stats.pop('content_hit_tokens')
    states=result['requests']
    out=dict(status=result['status'],startup=online-start,online=elapsed,steps=n,profile=prof,policy=policy,mode=mode,folder=folder,requests=len(states),sim=float(sim.loop.now_s),counts=Counter(r['status'] for r in states.values()),received=sum(r['received_tokens'] for r in states.values()),observed_cells=Counter(r.get('cell') for r in states.values()),hit_r=len(hits),hit_t=sum(hits.values()),content_r=len(content),content_t=sum(content.values()),summary=stats,network=Counter(r['kind'] for r in result['communication_events']),fixed={key:getattr(getattr(ex,'fixed',None),'stats',{}) for key,ex in sim.executors.items()})
    out["max_requests"]=cfg.cells[0].max_requests
    out["path_counts"]=dict(Counter(r.get('operation') for r in result["transfers"]))
    paths={}
    for r in result["transfers"]:
        paths.setdefault((r.get("source"),r.get("target")),set()).add(tuple(r.get("path",())))
    out['changed_paths']=sum(len(p)>1 for p in paths.values())
    out["unique_routes"]=sum(map(len,paths.values()))
    if checks:
        out['sha']={k:digest(result[k]) for k in ['requests','communication_events','decisions','request_state_events','transfers','compute_completions']}
        out['sha'].update(batch=bh.hexdigest(),step=sh.hexdigest(),hits=digest(hits),content=digest(content))
        for k in ['communication_events','transfers','decisions']:
            print(k,str(result[k][:2])[:750])
    if out['status']!='completed':print('example',str(next((r for r in states.values() if r['status']!='completed'),None))[:450])
    with gzip.open(dest.with_suffix('.metrics.gz'),'wt',compresslevel=1) as fp:
        for rid,r in states.items():fp.write(json.dumps([rid,r.get('cell'),hits.get(rid,0),content.get(rid,0),r['received_tokens'],r.get('metrics'),r.get('completed_ns')],separators=(',',':'))+'\n')
out.update(peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,host=time.perf_counter()-start)
save('.json',out)
print(json.dumps(out)[:610],flush=True)
assert n==stats['counts']['batches'] and out['status']=='completed' and out['received']==prof['tokens']

