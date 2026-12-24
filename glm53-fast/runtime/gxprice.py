"""GLM-5.3 H200 TP8 PP2. One service-time model for all supported batches."""
from bisect import bisect_right, bisect_left
from functools import lru_cache
from pathlib import Path
import json, hashlib, os

def interp(series,x):
    xs,ys=series
    if x<=xs[0]:return ys[0]
    if x>=xs[-1]:return ys[-1]
    i=bisect_right(xs,x)
    return ys[i-1]+(x-xs[i-1])/(xs[i]-xs[i-1])*(ys[i]-ys[i-1])

class Rates:
    def __init__(self,t):
        assert t['version']=='shared-core-tiles-v1' and 'd' not in t
        self.fixed=t['index_fixed_s']
        self.tile=t['index_tile_s']
        assert self.fixed>0 and self.tile>0
        self.core=t['core']
        self.ns=t['ns']
        self.pc=t['pc']
        self.version=t['version']
        assert self.ns[-1]==8192 and self.core[0][0][-1]==8192

    def pindex(self,q,h):
        i=bisect_left(self.ns,q)
        if i==0 or self.ns[i]==q:return interp(self.pc[i],h)
        a,b=self.ns[i-1],self.ns[i]
        return interp(self.pc[i-1],h)*(b-q)/(b-a)+interp(self.pc[i],h)*(q-a)/(b-a)

    def common(self,n):
        """All batches share the same non-Indexer cost at a given new-token count."""
        full=interp(self.core[0],n)
        first=interp(self.core[1],n)
        return first,full-first

    def single_steps(self,core,tiles):
        idx=self.fixed+self.tile*tiles
        return core[0]+idx*11/21,core[1]+idx*10/21

    def stage(self,rows):
        b=len(rows)
        if not 1<=b<=64:raise ValueError('GLM batch outside 1..64')
        n=logits=tiles=0
        idx=0.
        for r in rows:
            h,q=r.history,r.query
            n+=q
            if not (1<=q and n<=8192 and h>=0 and h+q<=262144):
                raise ValueError('unsupported GLM batch')
            logits+=r.logits
            if q==1:
                # The visible context includes the new token. Round each row separately.
                tiles+=h//256+1
            else:
                idx+=self.pindex(q,h)
        core=self.common(n)
        if n==b:
            return n,logits,*self.single_steps(core,tiles)
        if tiles:
            idx+=self.fixed+self.tile*tiles
        return n,logits,core[0]+idx*11/21,core[1]+idx*10/21

@lru_cache(1)
def load():
    data=Path(__file__).with_name('gxrates.json').read_bytes()
    if hashlib.sha256(data).hexdigest()!=os.environ['GX_TABLE_SHA']:
        raise RuntimeError('table mismatch')
    return Rates(json.loads(data))

def apply(e):
    from astermind.engine.compute.fast_mode.predictor import BatchEstimate
    p=e.predictor
    assert (p.name,p.tp,p.dp,p.ep)==('glm-5.3',8,1,1) and len(p.stage_kinds)==2
    assert not e.link_contention
    rate=load()
    def priced(rows,*,runtime_detail=False):
        if runtime_detail:raise ValueError('not supported in shared-core replay')
        n,l,a,b=rate.stage(rows)
        return BatchEstimate((n,),(l,),(),(a,b),rows)
    p.estimate=priced
    e._small_batch_cache=None
