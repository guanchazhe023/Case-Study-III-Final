"""Create a tiny, deterministic example with two turns per session."""
from pathlib import Path
import hashlib
import json

root = Path("sample-input/w5")
root.mkdir(parents=True, exist_ok=False)
rows = []
for j in range(4):
    sid = f"s{j}"
    rows.append([sid+"a",sid,0,1+j,"g",8192,2048,32,0,None])
    rows.append([sid+"b",sid,1,121+j,"g",8576,2144,16,2080,sid+"a"])
rows.sort(key=lambda x: x[3])
blob = "".join(json.dumps(row)+"\n" for row in rows).encode()
(root/"block000.jsonl").write_bytes(blob)
(root/"gateways.json").write_text(json.dumps([dict(gateway_id="g",lat_deg=31.,lon_deg=121.)]))
keys = json.loads(Path("n19index.json").read_text())["w5"]["keys"]
meta = dict(keys=keys, n=len(rows), files=1, valid=4, output=sum(x[7] for x in rows),
            prompt=sum(x[6] for x in rows), window_s=180, begin=0, excluded=0,
            sha=hashlib.sha256(blob).hexdigest(), workload="synthetic")
(root/"index.json").write_text(json.dumps(meta))
