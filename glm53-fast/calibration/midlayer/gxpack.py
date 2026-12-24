import json,pathlib,gzip,collections,math,sys,os,hashlib
from pathlib import Path
p=Path('gx23')
cnt=collections.Counter();fail=[]
name=sys.argv[1]
with gzip.open('gxout.gz.tmp','wt',compresslevel=2) as o:
 for f in sorted(p.glob('*.json')):
  a=json.load(f.open())
  if a.get('error'):
   fail.append((f.stem,a['error'][-142:]));continue
  assert a['id']==f.stem
  cnt[f.stem.split('_')[0]]+=1
  v={k:x for k,x in a['work'].items() if k!='comm'}
  rk=a.pop('rank_us')
  a['st']=[sum(rk[:8])/8000,sum(rk[8:])/8000]
  a['skew']=max(max(rk[i:i+8])*8/sum(rk[i:i+8]) for i in (0,8))
  a['idx']=v['indexer']['us']/8000;a['attention']=v['attention']['us']/8000
  a['fp8']=sum(z.get('fp8',0) for z in v.values())
  a['bf16']=sum(z.get('bf16',0) for z in v.values())
  a['read']=sum(z.get('dram_read',0) for z in v.values())+a['extra']['read']
  a['write']=sum(z.get('dram_write',0) for z in v.values())+a['extra']['write']
  del a['work']
  o.write(json.dumps(a,separators=(',',':'))+'\n')
os.replace('gxout.gz.tmp',name)
print(sum(cnt.values()),len(fail),cnt,fail[:2],os.path.getsize(name))
