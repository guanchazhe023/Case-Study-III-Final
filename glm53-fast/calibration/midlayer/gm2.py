import os,time,json,sys,traceback,math,collections,multiprocessing as mp,gc,random
from pathlib import Path
root=Path('../../glm40')
root.mkdir(exist_ok=True)
def setup():
 global runplan
 ns={'__name__':'__main__'}
 sys.argv=['alt','glm-5.3']
 os.environ['VARIANT']='tilesparsepackedfusedfull'
 t=Path('../../alt_branch.py').read_text()
 exec(t[:t.rindex('exec(s)')],ns)
 s=ns['s']
 s=s[:s.index('data=json.load')]+'''opt="tile"
def runplan(rows):
 out={}
 if True:
'''+s[s.index('  req=tuple(ScheduledRequest'):s.index("  out['calls']=")].replace("  write('graph')","")+"""
  return plan
"""
 exec(s,ns)
 runplan=ns['runplan']
 globals().update({k:ns[k] for k in ['predict_kernel_plan','KernelPredictionMemo','hw']})
def job(item):
 name,rows=item
 path=root/(name+'.json')
 if path.exists():return 'skip'
 t=time.monotonic()
 a={'id':name,'rows':rows}
 try:
  assert sum(r[1] for r in rows)<=8192 and len(rows)<=64 and all(q+h<=262144 and q>=1 for _,q,h,_,_ in rows)
  plan=runplan(rows)
  a['graph_s']=time.monotonic()-t
  from src.serving.kernel_lowering.execution_timeline import build_execution_timeline
  h={'nvidia_h200':hw}
  mid=predict_kernel_plan(plan,h,'midlayer',KernelPredictionMemo())
  a['calls']=len(plan.calls)
  assert len(mid)==len(plan.calls)
  a['mid_ms']=float(build_execution_timeline(plan,mid,materialize_timeline_details=False).duration_s)*1000
  a['mid_s']=time.monotonic()-t-a['graph_s']
  try:
   roof=predict_kernel_plan(plan,h,'roofline',KernelPredictionMemo())
   a['roof_ms']=float(build_execution_timeline(plan,roof,materialize_timeline_details=False).duration_s)*1000
  except Exception:
   a['roof_error']=traceback.format_exc()[-490:];roof={}
  diag={}
  vals=collections.defaultdict(lambda:[0,0.,0.,0.,0.])
  for x in plan.calls:
   k=x.kernel_spec
   p=mid[x.call_id];r=roof.get(x.call_id)
   tag=k.variant
   key='|'.join([k.kind.name,str(tag),p.bottleneck_group])
   if name.startswith('test') and key not in diag:
    diag[key]=[x.call_id[:150],str(k.shape)[:300],str(k.dtype),str(p)[:1050],str(r)[:440],str(k.attributes)[:320]]
   z=vals[key]
   z[0]+=1;z[1]+=p.t_total_s*1e6;z[2]+=r.t_total_s*1e6 if r else 0;z[3]+=p.t_launch_s*1e6;z[4]+=p.t_total_s*1e6 if p.diagnostics else 0
  a['services']=dict(vals)
  try:
   from gmdiag2 import evaluate
   a['work']=evaluate(plan,mid);a['revision']=2
  except Exception:
   a['work_error']=traceback.format_exc()[-630:]
  if diag:a['diag']=diag
 except Exception:
  a['error']=traceback.format_exc()[-950:]
 a['elapsed_s']=time.monotonic()-t
 tmp=path.with_suffix('.tmp')
 tmp.write_text(json.dumps(a,default=str));tmp.replace(path)
 return name,a.get('mid_ms'),a.get('roof_ms'),round(a['elapsed_s'],2),a.get('error','')[-170:]
def batch(b,p,q=32,h=4096,hp=0):
 return [['decode',1,h,h,0] for _ in range(b-p)]+[['prefill',q,hp,hp+q,0] for _ in range(p)]
def main():
 group,node,nproc=sys.argv[1:4]
 if group=='test':
  tasks=[(f'test{b}-{p}-{q}',batch(b,p,q,h,hp)) for b,p,q,h,hp in [(1,0,1,4269,0),(2,1,107,2409,0),(64,63,32,4096,0),(64,64,32,0,0),(8,2,128,32768,4096),(1,1,8192,0,0),(64,0,1,4096,0),(1,1,81,0,0)]]
 else:
  tasks=json.loads(Path('../../'+group+'.json').read_text())
  tasks=[v for i,v in enumerate(tasks) if i%4==int(node)-1 and not (root/(v[0]+'.json')).exists()]
 print(group,len(tasks),flush=True)
 setup()
 gc.collect();gc.freeze()
 with mp.get_context('fork').Pool(int(nproc),maxtasksperchild=12) as pool:
  for row in pool.imap_unordered(job,tasks,chunksize=1):print(row,flush=True)
if __name__=='__main__':main()
