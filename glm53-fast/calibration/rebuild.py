"""Regenerate the GLM-5.3 computation table without a simulator or model weights."""
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, quantiles
from types import SimpleNamespace
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
from gxprice import Rates


def series(groups):
    xs = sorted(groups)
    return [xs, [median(groups[x])/1000 for x in xs]]


def ordered_sum(items):
    # Keep the original left-to-right rounding across Python versions.
    result = 0.0
    for value in items:
        result += value
    return result


def build(rows):
    core = [defaultdict(list), defaultdict(list)]
    pc = defaultdict(lambda: defaultdict(list))
    grid = {2,4,8,16,32,48,64,96,128,192,256,320,384,448,512,640,768,896,
            1024,1280,1536,1792,2048,2560,3072,3584,4096,5120,6144,7168,8192}
    fit = []
    for key, batch, total, idx, first, validation in rows:
        if validation:
            continue
        n = sum(q for _, q, _ in batch)
        if n == len(batch) and key != "pref_1_1":
            if key.split("_")[0] in ("h", "high") and max(h+1 for _,_,h in batch) <= 262144:
                assert all(p == "decode" and q == 1 for p,q,h in batch)
                fit.append((sum(h//256+1 for _,_,h in batch), idx/1000))
            continue
        if len(batch) == 1:
            p, q, h = batch[0]
            if p == "prefill" and q in grid:
                pc[q][h].append(idx)
        core[0][n].append(total-idx)
        core[1][n].append(first-idx*11/21)
    ns = sorted(q for q in pc if min(pc[q]) == 0 and max(pc[q]) > 735000)
    mx, my = map(mean, zip(*fit))
    slope = ordered_sum((x-mx)*(y-my) for x,y in fit)/ordered_sum((x-mx)**2 for x,y in fit)
    assert len(core[0]) == 1733 and len(ns) == 31 and len(fit) == 775
    return dict(core=list(map(series,core)), ns=ns, pc=[series(pc[q]) for q in ns],
                version="shared-core-tiles-v1", index_fixed_s=my-slope*mx, index_tile_s=slope)


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    with gzip.open(ROOT/"calibration/samples.jsonl.gz") as source:
        rows = list(map(json.loads, source))
    table = build(rows)
    data = json.dumps(table,separators=(",",":")).encode()
    digest = hashlib.sha256(data).hexdigest()
    expected = json.loads((ROOT/"reference/table.json").read_bytes())["table_sha256"]
    assert digest == expected and data == (ROOT/"runtime/gxrates.json").read_bytes(), digest
    print("Byte-identical table", digest)
    rate = Rates(table)
    errors = defaultdict(list)
    for key, batch, ref, _, _, phase in rows:
        if not phase:
            continue
        x = tuple(SimpleNamespace(query=q,history=h,logits=int(p=="decode")) for p,q,h in batch)
        n, _, a, b = rate.stage(x)
        assert a>0 and b>0
        if n == len(batch):
            assert (a,b) == rate.single_steps(rate.common(n),sum(r.history//256+1 for r in x))
        errors[phase].append(100*abs((a+b)*1000/ref-1))
    assert sum(map(len,errors.values())) == 2314
    for phase, arr in sorted(errors.items()):
        print(phase, len(arr), "APE % (mean, p95, max)", mean(arr),
              quantiles(arr,n=100,method="inclusive")[94], max(arr))
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open("xb") as out:
            out.write(data)


if __name__ == "__main__":
    main()
