"""Only launch in the existing isolated ArchPrism dev checkout. Never change the upstream files."""
import os,sys,traceback,time,collections,json,math,random,gc,hashlib,multiprocessing as mp
from pathlib import Path
import gm2 as g
out=Path('../../gx23');out.mkdir(exist_ok=True)
def setup():
 global run,work,block,gethb
 import inspect
 src=inspect.getsource(g.setup).replace('exec(s,ns)','assert "source_max_model_len=262144" in s\n exec(s.replace("source_max_model_len=262144","source_max_model_len=1048576"),ns)')
 ns=vars(g).copy();exec(src,ns);ns['setup']();run=ns
 from gmdiag2 import evaluate as work
 from src.kernel.predictors.gemm_block_fp8 import is_block_fp8_gemm as block
 from src.kernel.resource_usage import kernel_resource_usage as gethb
def job(x):
 tag,rows=x;f=out/(tag+'.json')
 if f.exists():return 'skip'
 a={'id':tag,'rows':rows};start=time.monotonic()
 try:
  assert 1<=len(rows)<=64 and sum(r[1] for r in rows)<=8192
  assert all(q>=1 and 0<=h and h+q+1<=1048576 for p,q,h,pr,_ in rows)
  assert sum((h+q+63)//64 for p,q,h,*_ in rows)<47270
  plan=run['runplan'](rows);hw=run['hw']
  mid=run['predict_kernel_plan'](plan,{'nvidia_h200':hw},'midlayer',run['KernelPredictionMemo']())
  assert len(mid)==len(plan.calls)
  w=work(plan,mid)
  cache={};rk=[0.]*16;extra=collections.Counter();miss=collections.Counter()
  for x in plan.calls:
   k=x.kernel_spec;kind=k.kind.name
   if kind=='COMMUNICATION':continue
   z=mid[x.call_id];u=z.t_total_s*1e6
   if kind!='MEMCPY':
    rn=int(x.call_id.split(':rank-')[1].split(':')[0]);rk[rn]+=u
   d=z.diagnostics
   if d and any(n.resource_role=='dram' and n.bytes is not None for m in d.memory for n in m.nodes):continue
   if kind=='GEMM' and block(k):
    key=(str(k.shape),str(k.launch),str(k.dtype),str(k.attributes.get('mathematical_program')))
    if key not in cache:cache[key]=gethb(k,hw)['memory_traffic']['hbm']
    hb=cache[key];assert hb['availability']=='available'
    extra['us']+=u;extra['read']+=hb['read_bytes'];extra['write']+=hb['write_bytes']
   else:miss[kind]+=u
  v=[vv for key,vv in w.items() if key!='comm']
  def s(k):return sum(t.get(k,0.) for t in v)
  ct=s('us');cu=s('dram_sample_us')+extra['us'];assert abs(ct-cu-sum(miss.values()))<.01
  assert min(rk)>0 and ct>=sum(rk)-.01
  a.update(ms=sum(rk)/8000,rank_us=rk,ct=ct,cov=100*cu/ct,miss=miss,extra=extra,work=w,
   f=100*(s('fp8')/1979e6+s('bf16')/989.5e6)/ct,r=100*(s('dram_read')+extra['read'])/4.8e6/ct,
   w=100*(s('dram_write')+extra['write'])/4.8e6/ct)
 except Exception:a['error']=traceback.format_exc()[-910:]
 a['elapsed']=time.monotonic()-start
 t=f.with_suffix('.tmp');t.write_text(json.dumps(a));t.replace(f)
 return a.get('error','ok')[-126:]
def d(h):return ['decode',1,h,h,0]
def p(q,h=0,end=True):return ['prefill',q,h,h+q+int(not end),0]
def tasks(wave):
 t=[];rng=random.Random(923)
 def add(name,rows):
  if sum((r[1]+r[2]+15)//16 for r in rows)>=109940:return
  if sum(r[1] for r in rows)>8192:return
  t.append((name,rows))
 if wave=='early':
  for L in (262144,1048576):
   for q in (1,128,8192):
    add(f'lastP_{L}_{q}',[p(q,L-1-q)])
   add(f'lastD_{L}',[d(L-2)])
   add(f'lastM_{L}',[d(L-2),p(128,0)])
   for j in range(L//8192):
    add(f'chain_{L}_{j:03}',[p(8192 if j<L//8192-1 else 8191,8192*j,j==L//8192-1)])
  for b in range(1,65):
   for h in (128,512,2047,2048,2049,4096,8192,16384,32768,65536,131072,262144,524288,1048574):
    add(f'h_{b}_{h}',[d(h)]*b)
   if b>1:
    add(f'tail_{b}',[d(1048574)]+[d(512)]*(b-1))
    add(f'skew_{b}',[d(512)]*(b//2)+[d(7680)]*(b//2)+[d(4096)]*(b%2))
   for n in (1,16,64,128,256,512,1024,2048,4096,8192):
    if n>=b:add(f'pref_{b}_{n}',[p(n//b+(j<n%b)) for j in range(b)])
    if b>1:add(f'mix_{b}_{n}',[d(4096)]*(b-1)+[p(min(n,8193-b))])
  t[:10],tail=t[:10],t[10:];rng.shuffle(tail);t=t[:10]+tail
 elif wave=='matrix':
  for b in range(1,65):
   for pn in range(0,b+1):
    dn=b-pn;add(f'eq_{b}_{pn}',[d(4096)]*dn+[p(32)]*pn)
    rows=[d((512,16384)[j%2]) for j in range(dn)]
    for j in range(pn):
     q,r=divmod(8192-dn,pn)
     rows.append(p(q+int(j<r),[0,128,2048,8192][j%4],j!=pn-1))
    add(f'fill_{b}_{pn}',rows)
  rng.shuffle(t)
 elif wave=='edge':
  for b in (1,2,4,8,16,32,64):
   for q in (1,15,16,17,63,64,65,127,128,129,255,256,257,511,512,513,1024,2047,2048,2049,4096,8193-b):
    for h in (0,2048,32768,131072,262144,524288,1048575-q):
     add(f'pe_{b}_{q}_{h}',[d(2048)]*(b-1)+[p(q,h)])
  for b in (2,4,8,16,32,64):
   for pn in sorted({2,b//2,b}):
    for Q in (128,1024,4096,8192-b+pn):
     if Q<pn:continue
     for h in (0,8192,131072,524288):
      for loc in (0,1):
       add(f'ptail_{b}_{pn}_{Q}_{h}_{loc}',[d(4096)]*(b-pn)+[p(Q-pn+1 if j==0 else 1,h if j==loc else 0) for j in range(pn)])
  rng.shuffle(t)
 else:
  t=json.load(open('../../'+wave+'.json'))
 assert len(set(x[0] for x in t))==len(t)
 return t
if __name__=='__main__':
 wave,node,nproc=sys.argv[1:];allx=tasks(wave)
 items=[x for i,x in enumerate(allx) if i%4==int(node)-1 and not (out/(x[0]+'.json')).exists()]
 print('jobs',wave,len(allx),len(items),flush=True)
 if not items:sys.exit()
 setup();gc.collect();gc.freeze()
 counts=collections.Counter()
 with mp.get_context('fork').Pool(int(nproc),maxtasksperchild=30) as pool:
  for j,v in enumerate(pool.imap_unordered(job,items),1):
   counts[v]+=1
   if j%25==0 or j<4:print(j,counts.most_common(3),flush=True)
   if j>=15 and not counts['ok'] and not counts['skip']:raise RuntimeError('no successful trial')
 print('end',counts.most_common(5),flush=True)
