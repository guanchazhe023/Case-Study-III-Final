"""Sharded synchronized replay. K3, fixed PP2, 128 distinct orbital centers."""
import sys,os,time,struct,json,traceback,gc,signal,multiprocessing as mp
sys.path.insert(0,'rload')
from n19profile import *
import zbase,heapq,gzip
from astermind.builder.config.requests import Request
from static_prices import attach
from astermind.engine.cell_events import ARRIVAL
from time import perf_counter as clk
from collections import Counter
tag,key,window,workers,lim=sys.argv[1:6]
workers=int(workers);lim=int(lim)
assert workers in (8,16,32,64,128)
K=128//workers
F=struct.Struct('=dIId'*1)
tick=clk();day=True
assert os.environ["M19_ENERGY"]=="off" and os.environ['P3_PARTIAL_KV']=='1'
workdir=Path(os.getenv('H19_SOURCE','h19full'))/window
trace=read(workdir/"index.json")
assert trace["window_s"]==lim
if not os.getenv("H19_SOURCE"):assert lim==86400
data={"gateways":read(workdir/"gateways.json")}
start=begin=trace.get("begin",0)
def stream():
    for k in range(trace['files']):
        with (workdir/('block%03d.jsonl'%k)).open() as f:
            for line in f:
                row=dict(zip(trace['keys'],json.loads(line)))
                assert begin<=row['arrival_time_s']<begin+lim and row['prompt_tokens']+row['output_tokens']<=262144
                yield row
rows=[next(stream())]
rows[0]['start']=begin
orig_make=zbase.make
zbase.make=lambda rows,n:orig_make(rows,n,horizon=172800-begin)
print(tag,key,window,'width',workers,flush=True)
ws={'original':[0,.95,0,.05],'load':[0,1,0,0],'kv':[0,0,0,1],'near':[1,0,0,0],'rr':[0,1,0,0],'energy':[0,0,1,0],'aware':[.002,.93,.008,.06],'four':[.002,.93,.008,.06]}
import numpy as np
account=os.environ['M19_ENERGY']!='off'
layout=os.environ.get('N19_LAYOUT','walker' if account else 'dawn-dusk')
assert layout=='dawn-dusk' and not account
positions=np.load('n19-'+layout+'.npy',mmap_mode='r')
assert positions.shape==(128,2881,3) and len(set(tuple(p) for p in positions[:,0]))==128
if account:
    v=json.loads(os.environ.get('N19_WEIGHTS','[0,0.75,0.20,0.05]'))
    assert len(v)==4 and min(v)>=0 and abs(sum(v)-1)<1e-8
    ws['aware']=v
else:
    ws['aware']=[0,.94,0,.06]
w=dict(zip(('forwarding','load','energy','continuity'),ws[key]))
sim,sm=startup(rows,16)
import ctypes as ct,mmap
lib=ct.CDLL('./n19bar.so')
buf=mmap.mmap(-1,8192)
finish_barrier=mp.get_context("fork").Barrier(workers)
ptr=ct.addressof(ct.c_ubyte.from_buffer(buf))
lib.configure.argtypes=[ct.c_void_p]+[ct.c_double]*5+[ct.c_int]
lib.configure.restype=None
lib.arrive.argtypes=[ct.c_void_p,ct.c_int,ct.c_int]
lib.screened.argtypes=[ct.c_void_p]
def worker(z):
    try:
        st=clk();report=[15]
        ids=range(z*K,z*K+K)
        names=[f'cell-{i:03d}' for i in range(K)]
        perm=dict(zip(names,ids))
        p=Profile(sim,rows,w,perm,data['gateways'],positions,account,kind=key)
        from n19fast import install
        install(sim,sm,p,names)
        kc=[0,0,0]
        if os.getenv("H19_FAST")=="1":
            import h19kv
            kc=h19kv.install(sim,names)
            assert not kc[2]
            if os.environ.get('H19_STEP')=='1':
                import h19packstep
                h19packstep.enable()
        partial = os.environ.get("P3_PARTIAL_KV", "0") == "1"
        bindings={}; probes=0
        if partial:
            import partial19
            partial19.install([sim.cells[k] for k in names],p.byid,bindings)
        owned=[];perm={c:i for c,i in zip(names,ids)}
        selected=None
        sim._select=lambda r:sim._cell_configs[selected]
        seq=iter(stream())
        pending=next(seq)
        limits={cell.max_model_len for cell in sim.cells.values()}
        assert len(limits)==1
        context_limit=limits.pop()
        rejected={}
        n=0
        total_response=0
        def post(r):
            a=round((r['arrival_time_s']-begin)*1e9)
            sim.loop.schedule(Time.from_ns(a),ARRIVAL,'arrival:'+r['request_id'],lambda:arrival(r,a))
        def arrival(r,a):
            nonlocal selected,n,total_response,probes
            n+=1;total_response+=r['output_tokens']
            nextrow=next(seq,None)
            if nextrow is not None:post(nextrow)
            now=float(sim.loop.now_s)
            if r["prompt_tokens"]+r["output_tokens"]>context_limit:
                rejected[r["request_id"]]=[r["arrival_time_s"],r["prompt_tokens"],r["output_tokens"],context_limit,"context_limit"]
                if z==0 and nextrow is None:Path(tag+'.seal').write_text(str(clk()))
                return
            offers=bytearray();items=[]
            for c in names:
                cell=sim.cells[c]
                route=p.route(c,r['gateway_id'],now,r['input_bytes'])
                hit=local_prefix(cell,r,p.byid)
                if partial and not hit and r["parent"]:
                    hit=partial19.available(cell,r,p.byid)
                    probes+=int(hit>0)
                soc,reservation=(0.,None) if not account else p.battery.preview(c,r,route,now_s=now,prefix_tokens=hit,concurrency=64,batch_tokens=8192,executor=sim.executors[c])
                load=sim._case_study_load[c]
                if key=='aware' and cell._inflight is not None and any(s.phase=='prefill' for s in cell._inflight[0].schedule.requests):
                    load+=64
                offers.extend(F.pack(route['delay'],load,hit,soc))
                items.append((reservation,route))
            base=128+z*K*F.size
            buf[base:base+len(offers)]=offers
            if now>=report[0]:
                struct.pack_into('=QQ',buf,4096+16*z,len(owned)-sim._remaining_requests,sm.counts['batches'])
            j=lib.arrive(ptr,workers,r['prompt_tokens'])
            if j==-1:
                rejected[r["request_id"]]=[r["arrival_time_s"],r["prompt_tokens"],r["output_tokens"],context_limit,"no_energy_candidate"]
                if z==0 and nextrow is None:Path(tag+'.seal').write_text(str(clk()))
                return
            if j<0:raise RuntimeError(('placement failure',j,now))
            if z==0 and now>=report[0]:
                nums=[struct.unpack_from('=QQ',buf,4096+i*16) for i in range(workers)]
                print(round(now,3),n,total_response,round(clk()-st,4),sum(x[0] for x in nums),sum(x[1] for x in nums),len(rejected),flush=True)
            if now>=report[0]:report[0]+=(60 if day else 15)
            if z==0 and nextrow is None:
                Path(tag+'.seal').write_text(str(clk()))
            if j//K==z:
                selected=names[j%K]
                reservation,route=items[j%K]
                i=r['request_id']
                req=Request(id=i,arrival_ns=a,user_device='gateway',input_tokens=r['prompt_tokens'],output_tokens=r['output_tokens'],input_bytes=r['input_bytes'],output_bytes_per_token=4,session_id=r['session_id'],context_id=i,parent_context_id=r['parent'])
                p.byid[i]=r
                sim.requests[i]=req
                sim.state[i]=dict(status='pending',arrival_ns=a,received_tokens=0,first_token_received_ns=None,last_token_received_ns=None)
                sim._received_chunks[i]=set()
                sim._remaining_requests+=1
                if account:p.battery.accept(selected,i,reservation,now,route)
                owned.append(req.id)
                sim._arrive(req)
            else:
                sim._admission_fence.selected+=1
        sim._remaining_requests=0
        post(pending)
        sim.positions={}
        assert not sim.topology.orbit_grid
        sim.host.run()
        if account:assert sm.counts['batches']==p.battery.actual_batches and not any(p.battery.reservations.values())
        assert sim._remaining_requests==0
        if account:assert p.battery.preview_count==(n-sum(r[-1]=='context_limit' for r in rejected.values()))*K
        if z==0: Path(tag+".rejected.json").write_text(json.dumps(rejected))
        if day:assert n==trace['n'] and total_response==trace['output']
        out=[]
        for i in owned:
            x=sim.state[i];assert x['status']=='completed' and x['received_tokens']==sim.requests[i].output_tokens
            f=x['first_token_received_ns'];last=x['last_token_received_ns'];nt=x['received_tokens']
            out.append([i,'cell-%03d'%perm[x['cell']],f-x['arrival_ns'],0 if nt<2 else (last-f)/(nt-1),x['completed_ns']-x['arrival_ns'],x['completed_ns'],sm.content_hits.get(i,0)])
        if partial:
            results={q[0]:q[6] for q in out}
            actual=[(i,cap,results[i]) for i,cap in bindings.items()]
            assert all(0<=x<=cap for i,cap,x in actual)
            Path(f"{tag}.{z}.kv").write_text(json.dumps([probes,actual] if not day else [probes,len(actual),sum(x for _,_,x in actual)]))
        b=p.battery.ledger if account else None
        stamp=max([min(lim,86400)]+[x[5]*1e-9 for x in out])+1e-5
        struct.pack_into("=d",buf,6400+8*z,stamp)
        finish_barrier.wait(timeout=86400)
        stamp=max(struct.unpack_from("=d",buf,6400+8*j)[0] for j in range(workers))
        audit=p.battery.result(stamp) if account else None
        Path(f"{tag}.{z}.reuse").write_text(json.dumps(kc))
        with gzip.open(f'{tag}.{z}.jsonl.gz','wt',compresslevel=1) as sink:
            for row in out:sink.write(json.dumps(row,separators=(',',':'))+'\n')
        good=sum(a[2]<=2e9 and a[3]<=2e8 for a in out)
        Path(f'{tag}.{z}.part').write_text(json.dumps(dict(rejects=len(rejected),n=n,through_output=total_response,good=good,last=stamp,completed=len(out),hit_tokens=sum(a[6] for a in out),soc=None if not account else min(audit['observed_minima'][sat] for c in names for sat in b.cells[c]),accepted=p.battery.accept_count if account else len(owned),steps=sm.counts['batches'],wall=clk()-st,cpu=time.process_time(),preview=p.battery.preview_count if account else 0,compute=b.committed_compute_j if account else 0,link=b.committed_link_j if account else 0)))

    except BaseException:
        traceback.print_exc()
        os._exit(1)
def run():
    global stamp
    lib.configure(ptr,*w.values(),.7 if account else -1.,int(key=='rr'))
    ctx=mp.get_context('fork');ps=[];pipes=[]
    try:
        gc.collect();gc.freeze()
        stamp=t=clk()
        for z in range(workers):
            pr=ctx.Process(target=worker,args=(z,))
            pr.start();ps.append(pr)
        print('forked',len(ps),clk()-t,flush=True)
        st=clk()
        from multiprocessing.connection import wait
        live={proc.sentinel:proc for proc in ps}
        while live:
            for fd in wait(list(live)):
                proc=live.pop(fd);proc.join()
                assert proc.exitcode==0,proc.exitcode
        end=clk();seal=float(Path(tag+'.seal').read_text());filt=lib.screened(ptr)
        parts=[read(f'{tag}.{i}.part') for i in range(workers)]
        n=parts[0]['n'];total=parts[0]['through_output']
        assert all(q['n']==n and q['through_output']==total for q in parts)
        rejected=read(tag+".rejected.json")
        assert all(q["rejects"]==len(rejected) for q in parts)
        eligible=n-len(rejected)
        if not account:assert not rejected and not filt and sum(q['preview'] for q in parts)==0 and w['energy']==0
        if account:assert sum(q['preview'] for q in parts)==(n-sum(r[-1]=='context_limit' for r in rejected.values()))*128
        scored=n
        assert sum(q['accepted'] for q in parts)==sum(q['completed'] for q in parts)==eligible
        good=sum(q['good'] for q in parts)
        if not day:
            result={a[0]:a for z in range(workers) for a in map(json.loads,gzip.open(f'{tag}.{z}.jsonl.gz','rt'))}
            ids=[r["request_id"] for r in stream() if start<=r["arrival_time_s"]<start+60]
            scored=len(ids)
            seq=[result[i] for i in ids if i not in rejected]
            good=sum(x[2]<=2e9 and x[3]<=2e8 for x in seq)
            Path(tag+'.rows').write_text(json.dumps(seq))
        audit=dict(energy=os.environ["M19_ENERGY"],policy=key,window=window,start=start,rejected=len(rejected),completed=eligible,scored=scored,attainment=good/scored if scored else None,partial=os.environ.get("P3_PARTIAL_KV","0"),n=n,soc=None if not account else min(q['soc'] for q in parts),out=total,last=max(q['last'] for q in parts),weights=w,workers=workers,setup=st-tick,through=seal-st,drain=end-seal,online=end-st,host=end-tick,good=good,filtered=filt,**{k:sum(q[k] for q in parts) for k in ('cpu','compute','link','steps')})
        calls=[read(f"{tag}.{z}.reuse") for z in range(workers)]
        audit.update(kv_calls=sum(c[0] for c in calls),kv_reuse=sum(c[1] for c in calls),input_sha=trace['sha'],excluded=trace['excluded'],window_s=lim,fast=os.getenv("H19_FAST"),step_opt=os.getenv("H19_STEP"),template=template,wall_incl_setup=end-process_start)
        audit.update(layout=layout,positions=128,energy_previews=sum(q['preview'] for q in parts),standby_w=float(os.getenv('N19_IDLE','140')) if account else None)
        if not account:audit.update(compute=None,link=None)
        print(audit,flush=True);Path(tag+'.summary').write_text(json.dumps(audit))
    finally:
        for proc in ps:
            if proc.is_alive():proc.terminate()
        for proc in ps:proc.join()
        for c in pipes:c.close()
        gc.unfreeze()
with sim:
    memo=attach(sim)

    assert all(type(c._fast_pair[0]._connection).__name__=='_LocalLane' for c in sim.cells.values())
    print('template ready',clk()-tick,flush=True)
    process_start=tick;template=clk()-tick;prefix=tag

    print("setup",clk()-tick,flush=True)
    for key in [key]:
        tag=prefix
        if Path(tag+".summary").is_file():continue
        w=dict(zip(('forwarding','load','energy','continuity'),ws[key]))
        buf[:]=bytes(len(buf))
        tick=clk()
        run()
