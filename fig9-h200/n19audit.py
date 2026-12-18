import gzip,json,math,sys,time,os,statistics
from pathlib import Path
from collections import Counter
tag=sys.argv[1]
def get(name):return json.loads(Path(name).read_text())
def ensure(x):
    if not x:raise RuntimeError("inconsistent result")
pid=int(Path(tag+'.pid').read_text())
while not Path(tag+'.summary').exists():
    if not Path(f'/proc/{pid}').exists():
        raise RuntimeError("no summary. Check "+tag+".log")
    time.sleep(45)
s=get(tag+'.summary'); wd=Path(os.getenv('H19_SOURCE','h19full'))/s['window'];trace=get(wd/'index.json');reject=get(tag+'.rejected.json')
ensure(s['n']==trace['n']==s['scored'] and s['rejected']==len(reject))
ensure(s['completed']+len(reject)==s['n'] and s['out']==trace['output'])
ensure(s['window_s']==trace['window_s'] and s['input_sha']==trace['sha'] and s['energy'] in ('off','standard','limited') and s['partial']=='1')
ensure(len({get(f'{tag}.{z}.part')['last'] for z in range(s['workers'])})==1)
if s['energy']=='off':
    ensure(s['soc'] is None and s['energy_previews']==s['filtered']==s['rejected']==0 and s['weights']['energy']==0 and s['compute'] is None and s['link'] is None)
ensure(s['positions']==128)
cells=Counter(); rows={}; TT=[];TP=[];EE=[]
for z in range(s['workers']):
    q=get(f'{tag}.{z}.part')
    n=0
    for x in gzip.open(f'{tag}.{z}.jsonl.gz','rt'):
        i,c,t,p,e,end,h=json.loads(x)
        ensure(i not in rows and i not in reject and e>=t>=0 and p>=0 and 0<=int(c[5:])<128 and h>=0 and h%768==0)
        rows[i]=(end-e,h);cells[c]+=1;n+=1
        TT.append(t);TP.append(p);EE.append(e)
    ensure(n==q['completed']==q['accepted'])
good=sum(t<=2e9 and p<=2e8 for t,p in zip(TT,TP))
ensure(good==s['good'] and len(rows)==s['completed'])
tokens=hit=0
reason=Counter()
for k in range(trace['files']):
    with open(wd/('block%03d.jsonl'%k)) as f:
        for line in f:
            x=dict(zip(trace['keys'],json.loads(line)));rid=x['request_id']
            tokens+=x['prompt_tokens']
            if rid in reject:
                a,q,o,cap,why=reject.pop(rid)
                ensure((a,q,o)==(x['arrival_time_s'],x['prompt_tokens'],x['output_tokens']))
                ensure(why in ('context_limit','no_energy_candidate') and (why=='context_limit')==(q+o>cap))
                reason[why]+=1
            else:
                at,h=rows.pop(rid)
                ensure(at==round((x['arrival_time_s']-s['start'])*1e9) and h<=x['prompt_tokens'])
                hit+=h
ensure(not rows and not reject)
def p95(arr):
    if not arr:return None
    arr.sort()
    return arr[math.ceil(len(arr)*.95)-1]/1e9
s.update(reasons=reason,goodput=good/s["window_s"],cells=len(cells),kv_rate=hit/tokens,avg_tpot=sum(TP)/1e9/max(len(TP),1),avg_e2e=sum(EE)/1e9/max(len(EE),1),avg_ttft=sum(TT)/1e9/max(len(TT),1),ttft95=p95(TT),tpot95=p95(TP),e2e95=p95(EE),within_8h=s["wall_incl_setup"]<=28800)
Path(tag+'.verified.json').write_text(json.dumps(s,indent=2))
print("verified",s)
