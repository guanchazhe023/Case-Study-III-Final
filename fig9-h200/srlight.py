"""Exact K3 decode component reuse and two-member energy posting for disjoint cells."""
from math import ceil
from astermind.engine.compute.fast_mode.predictor import Row,BatchEstimate,BF16
def bind(ex):
    pr=ex.predictor
    assert pr.dp==1 and pr.tp==8 and pr.family=='k3' and len(pr.stage_kinds)==2
    cache={}
    base=ex.prepare_batch
    heads=pr.local_heads
    lat=pr.model["kv_lora_rank"];rope=pr.model["qk_rope_head_dim"]
    vocab=ceil(pr.model["vocab_size"]/64)*64//pr.tp
    groups=[tuple((count,pr.attention_keys[k]=='kda') for k,count in counts.items()) for counts in pr.stage_kinds]
    def prep(step,lens):
        reqs=step.schedule.requests
        if any(r.phase!='decode' or r.scheduled_tokens!=1 or r.data_parallel_rank!=0 for r in reqs):return base(step,lens)
        n=len(reqs)
        rows=tuple(Row('decode',1,r.computed_tokens) for r in reqs)
        if n not in cache:
            full=pr.estimate(rows)
            kd=pr._k3(n,rows,'kda')[1]
            output=pr._linear(pr.hidden*vocab,n,dtype=BF16)
            cache[n]=(full.stage_components,kd,output)
        values,kd,output=cache[n]
        visible=n+sum(r.computed_tokens for r in reqs)
        mla=pr.hardware.roofline(2*visible*heads*(2*lat+rope),BF16*visible*(lat+rope))
        parts=tuple((a[0],sum(cnt*(kd if is_kda else mla) for cnt,is_kda in g),a[2],a[3]) for a,g in zip(values,groups))
        obj=BatchEstimate((n,),(n,),parts,(sum(parts[0]),sum(parts[1])+output),rows)
        if str(step.schedule.step_id).endswith('000'):assert obj==base(step,lens)
        return obj
    ex.prepare_batch=prep

def energy(b,c,now,components,comm,e):
    # Respect the same absolute event boundaries and order of updates as EnergyLedger.commit.
    if b.pp_bytes_per_row is None:
        return b.launch_batch(c,now,components,dict(communication_pricing="reused",communication_s=comm),e)
    led=b.ledger
    t=now+b.offset_s
    mid=t+components.stage_compute_s[0];endlink=mid+comm;end=endlink+components.stage_compute_s[1]
    assert t<mid<endlink<end<=led.end_s
    flops=0.;count=0
    for row in components.rows:
        n=row.query
        flops+=n*(led.linear_flops+(2*row.history+n)*led.quadratic_flops)
        count+=n
    traffic=b.pp_bytes_per_row*count
    ec=0.;el=0.
    for sat,share,a,d in zip(led.cells[c],led.stage_flop_shares,(t,endlink),(mid,end)):
        batt=led.batteries[sat];assert batt.now_s<=t
        prof=batt.profile
        cj=flops*share*prof.compute_j_per_flop;lj=traffic*prof.link_j_per_byte
        ec+=cj;el+=lj
        cw=cj/(d-a);lw=lj/(endlink-mid)
        batt.project(t,t,{},advance=True)
        z=batt.changes
        if d==mid:
            z[a]=z.get(a,0.)+cw;z[d]=z.get(d,0.)+(-cw+lw);z[endlink]=z.get(endlink,0.)-lw
        else:
            z[a]=z.get(a,0.)+(cw-lw);z[d]=z.get(d,0.)-cw;z[mid]=z.get(mid,0.)+lw
    led.committed_compute_j+=ec;led.committed_link_j+=el
    b.active_until[c]=end;b.actual_batches+=1
