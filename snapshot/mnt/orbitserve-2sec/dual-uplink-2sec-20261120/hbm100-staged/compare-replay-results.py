from pathlib import Path
import json
from statistics import fmean

def records(root):
    path, = Path(root).glob('*/*.gateway_completed.jsonl')
    result = {}
    with path.open('rb') as stream:
        for line in stream:
            if not line.endswith(b'\n'):
                continue
            prefix, sep, remainder = line.partition(b', "first_token_path": ')
            if not sep:
                raise ValueError(path)
            r=json.loads(prefix+b'}')
            c=r['compute']; n=c['generated_tokens']
            rid=r['request_id']
            assert rid not in result, rid
            result[rid] = (r['time_s'], r['arrival_time_s'], r['cell_id'],
                           1000*r['gateway_ttft_s'],
                           1000*r['gateway_tpot_s'] if r['gateway_tpot_s'] is not None else None,
                           r['e2e_latency_s'],
                           1000*(c['first_token_time_s']-r['arrival_time_s']),
                           1000*(c['last_token_time_s']-c['first_token_time_s'])/(n-1) if n>1 else None,
                           1000*(c['cell_ready_time_s']-r['arrival_time_s']),
                           r['gateway_post_first_s'],
                           1000*(r['gateway_first_token_s']-c['first_token_time_s']))
    return result

names=('gateway_ttft_ms','gateway_tpot_ms','e2e_s','cell_output_ttft_ms','cell_tpot_ms','upload_ms','post_first_s','first_token_return_ms')
def summarize(rows):
    columns={}
    for idx,name in enumerate(names,3):
        values=sorted(x[idx] for x in rows if x[idx] is not None)
        def pct(p):
            pos=(len(values)-1)*p
            i=int(pos)
            return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(pos-i)
        columns[name]=[len(values),round(fmean(values),6),*[round(pct(p),6) for p in (.5,.95,.99)]]
    return columns

out={}
for load, cutoff in ((1,86400),(2,79864.94562461234)):
    a=records(f'{load}x-nearest')
    b=records(f'{load}x-min_load')
    aa={k for k,v in a.items() if v[0]<=cutoff}
    bb={k for k,v in b.items() if v[0]<=cutoff}
    pair=sorted(aa & bb)
    assert all(a[k][1]==b[k][1] for k in pair)
    out[load]=dict(cutoff=cutoff, nearest_total=len(a),min_load_total=len(b), nearest_at_cutoff=len(aa),min_load_at_cutoff=len(bb),common=len(pair),
                   different_cell=sum(a[k][2]!=b[k][2] for k in pair),
                   nearest=summarize([a[k] for k in pair]),min_load=summarize([b[k] for k in pair]))
    print(json.dumps({load:out[load]},indent=2),flush=True)
Path('staged-latency-comparison.json').write_text(json.dumps(out,indent=2))
