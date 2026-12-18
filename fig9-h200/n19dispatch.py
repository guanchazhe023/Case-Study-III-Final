"""H200 full-day dispatch. One driver per host, no global kill or job replacement."""
import json,os,sys,time,subprocess,hashlib,shutil,traceback
from pathlib import Path
from datetime import datetime
os.umask(0o077)
server=int(sys.argv[1])
def read(path):return json.loads(Path(path).read_text())
def put(path,data):
    tmp=Path(path+'.next')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)
def now():return datetime.now().isoformat(timespec='seconds')
plan=read('n19matrix.json')
assert {(x['window'],x['policy']) for x in plan}=={(k+str(i),p) for k in 'sw' for i in range(1,6) for p in ('near','load','kv','rr','aware')} and len(plan)==50
jobs=[j.copy() for j in plan if j['server']==server]
def check():
    assert len(jobs) and shutil.disk_usage('.').free>50*2**30
    assert not os.environ.get('H19_SOURCE')
    for win in set(j['window'] for j in jobs):
        p=Path('h19full')/win
        meta=read(p/'index.json')
        assert meta==read("n19index.json")[win]
        h=hashlib.sha256()
        for k in range(meta['files']):h.update((p/('block%03d.jsonl'%k)).read_bytes())
        assert h.hexdigest()==meta['sha'] and meta['window_s']==86400 and meta['factor']==int(win[1])
    paths=['n19-dawn-dusk.npy','n19run.py','n19audit.py','h19kv.py','h19packstep.py','n19.sh','n19profile.py','n19bar.c','partial19.py','n19fast.py','srlight.py','static_prices.py','n19matrix.json','n19index.json','n19dispatch.py']
    fingerprints={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
    print(now(),server,len(jobs),hashlib.sha256(json.dumps(fingerprints).encode()).hexdigest(),flush=True)
    return fingerprints
fp=check()
if sys.argv[2]=='check':sys.exit()
assert sys.argv[2]=='start'
os.environ['H19_STEP']='1'
root=Path('n19jobs')
root.mkdir(exist_ok=True)
lock=root/'run.lock'
with lock.open('x') as l:l.write(str(os.getpid()))
put('n19jobs/build.json',fp)
started=time.monotonic()
active={}
def status():
    put('n19jobs/progress.json',dict(server=server,time=now(),elapsed=round(time.monotonic()-started,1),jobs=jobs))
def stats(j):
    pid=j['pid']
    try:
        children=Path(f'/proc/{pid}/task/{pid}/children').read_text().split()
        procs=[str(pid)]+children
        cpu=0;mem=0
        for p in procs:
            try:
                fields=Path('/proc/'+p+'/stat').read_text().rsplit(')',1)[1].split()
                cpu+=int(fields[11])+int(fields[12])+int(fields[13])+int(fields[14])
                vals=Path('/proc/'+p+'/smaps_rollup').read_text().splitlines()
                mem+=int(next(v for v in vals if v.startswith('Pss:')).split()[1])
            except (OSError,ValueError,StopIteration,IndexError):pass
        j.update(processes=len(procs),cpu_s=round(cpu/os.sysconf('SC_CLK_TCK'),2),pss_mib=round(mem/1024,1),peak_mib=max(j.get('peak_mib',0),round(mem/1024,1)))
    except OSError:pass
    try:
        lines=Path(j['tag']+'.log').read_text(errors='replace').splitlines()
        for line in reversed(lines):
            x=line.split()
            if len(x) in (6,7) and x[1].isdigit() and x[5].isdigit() and (len(x)==6 or x[6].isdigit()):
                j.update(sim=float(x[0]),arrivals=int(x[1]),wall=float(x[3]),returns=int(x[4]),batches=int(x[5]),rejects=int(x[6]) if len(x)==7 else None)
                break
    except (OSError,ValueError):pass
def start(j):
    tag=j['tag']
    assert not Path(tag+'.pid').exists()
    env=dict(os.environ,M19_ENERGY='off',N19_LAYOUT='dawn-dusk',H19_FAST='1',H19_STEP='1')
    with open(tag+'.log','xb') as log:
        pr=subprocess.Popen(['nice','-n','8','bash','n19.sh',tag,j['policy'],j['window'],str(j['workers']),'86400'],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    Path(tag+'.pid').write_text(str(pr.pid))
    j.update(pid=pr.pid,state='running',started=now(),step=env['H19_STEP'])
    active[tag]=pr
    print(now(),tag,pr.pid,flush=True)
for j in jobs:
    try:start(j)
    except Exception:
        traceback.print_exc();j['state']='launch_failed'
    status()
    time.sleep(0.9)
while active:
    for j in jobs:
        tag=j['tag']
        if tag not in active:continue
        pr=active[tag];exitcode=pr.poll()
        if exitcode is None:
            if j['state']=='running':stats(j)
            continue
        del active[tag]
        if j['state']=='running' and exitcode==0 and Path(tag+'.summary').is_file():
            j.update(state='checking',ended=now())
            with open(tag+'.qa','xb') as log:
                active[tag]=subprocess.Popen(['nice','-n','10','python3','n19audit.py',tag],stdout=log,stderr=subprocess.STDOUT)
        else:
            ok=j['state']=='checking' and exitcode==0 and Path(tag+'.verified.json').is_file()
            j.update(state='verified' if ok else 'failed',code=exitcode,finished=now())
            print(now(),tag,j['state'],exitcode,flush=True)
    status()
    if active:time.sleep(30)
print('done',now(),flush=True)
