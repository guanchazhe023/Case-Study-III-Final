import json
from pathlib import Path
from statistics import mean, median, quantiles

old = Path('/data/orbitserve/glm-jt-e2e-PwepEZ/results/day-legacy-sparse-2x-nearest-r1/nearest')
new = Path('2x-nearest/nearest')
least = Path('2x-min_load/min_load')
end = 79864.94562461234
def done(root):
    file=next(root.glob('*.progress.jsonl'))
    with file.open('rb') as stream:
        return {row['request_id']: (row['sim_time_s'], row['sim_time_s']-row['e2e_latency_s'])
                for line in stream if b'"event": "gateway_complete"' in line
                and line.endswith(b'\n') and (row:=json.loads(line))}
def timing(root, arr):
    file=next(root.glob('*.cell_completions.jsonl'))
    with file.open('rb') as stream:
        return {rid: (row['cell_id'],1000*(row['cell_ready_time_s']-arr[rid]),
                      1000*(row['first_execution_s']-row['cell_ready_time_s']),
                      1000*(row['first_token_time_s']-row['first_execution_s']))
                for line in stream if line.endswith(b'\n') and (row:=json.loads(line)) and (rid:=row['request_id']) in arr}
a,b,c=(done(p) for p in (old,new,least))
ids=sorted(k for k in a.keys() & b.keys() & c.keys() if max(a[k][0],b[k][0],c[k][0])<=end)
assert max(abs(a[k][1]-b[k][1]) for k in ids)<1e-8
oo=timing(old,{k:a[k][1] for k in ids})
nn=timing(new,{k:b[k][1] for k in ids})
phase_names=('upload','wait_to_first_batch','first_batch_to_first_token')
def p95(seq):
    return quantiles(seq,n=100,method='inclusive')[94]
def summarize(ks):
    x=[oo[k][1:] for k in ks]
    y=[nn[k][1:] for k in ks]
    return dict(n=len(ks),old_p95=p95(map(sum,x)),new_p95=p95(map(sum,y)),
                phases={label: dict(old_p95=p95(v[i] for v in x),new_p95=p95(v[i] for v in y),
                                    delta_p50=median(n[i]-o[i] for o,n in zip(x,y)),
                                    delta_mean=mean(n[i]-o[i] for o,n in zip(x,y)))
                        for i,label in enumerate(phase_names)})
r=dict(all=summarize(ids),same_cell=summarize([k for k in ids if oo[k][0]==nn[k][0]]),
       different_cell=summarize([k for k in ids if oo[k][0]!=nn[k][0]]))
for tag,mask in (('old_tail95',lambda k:sum(oo[k][1:])>=r['all']['old_p95']),):
    ix=[k for k in ids if mask(k)]
    r[tag]=dict(n=len(ix), phases={name: median(nn[k][i]-oo[k][i] for k in ix)
                                          for i,name in enumerate(phase_names,1)})
print(json.dumps(r,indent=2))
