"""Validate selection counters, recompute Qwen3-8B estimates and align three mode probes."""
import json
import math
import sys
from pathlib import Path

base=Path(sys.argv[1])/"fresh"
def read(path):
    return json.loads(path.read_text(encoding="utf8"))

p=read(base/"profile.json")
case=read(base/"scenario.json")
probe=p["selection"]["probe"]
stats=probe["network"]
counts=probe["counts"]
s=probe["seconds"]
n=counts["select"]*len(case["cells"])
if table := p["selection"].get("snapshots"):
    assert table["candidates"]==n and table["requests"]==table["offline_requests"]==counts["select"]
    assert not table["live_rows"] and table["offline_rows"]==len(probe["by_burst"])
    assert stats["hits"]+table["route_inserts"]==n and not stats["negative_hits"]
    assert counts["refresh"]==counts["select"] and not stats["searches"]
    assert not any(counts.get(k) for k in ("lookup","position","route","distance","aggregate","project"))
    assert not probe["hops"]
    parts=dict(refresh=s["refresh"],other=s["select"]-s["refresh"])
    print("offline build",table["build_s"],"candidates",n)
else:
    assert n==counts["route"]==counts["distance"]==counts["lookup"]
    assert counts["position"]==2*n and not counts.get("missing_position")
    assert stats["hits"]+stats["searches"]==n and not stats["negative_hits"]
    assert sum(probe["hops"].values())==n
    assert all(b["searches"]==128 and b["calls"]==256 for b in probe["by_burst"].values())
    parts=dict(refresh=s["refresh"],lookup=s["lookup"],project=s["project"],aggregate=s["aggregate"],
               route_other=s["route"]-sum(s[k] for k in ("refresh","lookup","project","aggregate")),
               distance=s["distance"],other=s["select"]-s["route"]-s["distance"])
assert min(parts.values())>=0 and math.isclose(sum(parts.values()),s["select"])
print("selection",s["select"],"edge resources",sum(int(k)*v for k,v in probe["hops"].items()),parts)

# Independent model arithmetic. Only evaluates already captured samples.
model=read(Path(__file__).resolve().parents[1]/"astermind/engine/compute/upstream/configs/model/qwen3-8b.json")
hidden=model["hidden_size"]
dim=model["head_dim"]
qwidth=model["num_attention_heads"]//2*dim
kvwidth=model["num_key_value_heads"]//2*dim
layers=model["num_hidden_layers"]
def verify(x):
    hw=x["hardware"]
    def roof(flops,memory):
        return max(flops/(hw["bf16_flops"]*hw["tensor_efficiency"]),
                   memory/(hw["hbm_bytes"]*hw["hbm_efficiency"]))
    def linear(w,ops):
        return roof(2*total*w,w*2+ops)
    assert not x["live"] and x["unique_kinds"]==[["gqa","dense"]]
    total=sum(q for _,_,q,h in x["rows"])
    assert [total]==x["replica_tokens"] and x["layers"]==layers
    visible=sum(q*h+q*(q+1)//2 for _,_,q,h in x["rows"])
    cache_rows=sum(q+h for _,_,q,h in x["rows"])
    proj=linear(hidden*(2*qwidth+2*kvwidth),total*(2*hidden+qwidth+2*kvwidth)*2)
    aux=roof(0,4*total*(2*hidden+2*qwidth+2*kvwidth))
    attn=roof(4*visible*qwidth,4*(kvwidth*(cache_rows+total)+qwidth*total))
    ffn=linear(3*hidden*model["intermediate_size"]//2,8*total*hidden)
    head_weights=hidden*(math.ceil(model["vocab_size"]/64)*64//2)
    head=roof(2*head_weights*x["logits"][0],2*head_weights) if x["logits"][0] else 0.
    group=[layers*(proj+aux),layers*attn,0.,layers*ffn]
    assert group==x["components"][0] and sum(group)+head==x["compute_s"][0]
    return [v*1e3 for v in (*group,head,x["compute_s"][0],x["communication_s"],x["compute_s"][0]+x["communication_s"])]
checked=0
for cell,w in p["workers"].items():
    examples=read(base/f"worker-{w['pid']}.json")["examples"]
    for name,row in examples.items():
        result=verify(row)
        checked+=1
        if cell=="cell000":
            print(cell,name,"ms",result)
print("verified grouped estimates",checked)
modes=read(Path(sys.argv[2])/"probe.json")
assert [m["mode"] for m in modes]==["shared","midlayer","roofline"]
for m in modes:
    w=m["worker_profile"]
    assert m["status"]=="completed" and m["batches"]==4 and m["shared_links"]
    assert [a["rows"] for a in w["steps"]]==[[["prefill",128,0]]]+[[["decode",1,i]] for i in (128,129,130)]
    print(m["mode"],"plan records",sum(r["calls"] for r in w["steps"]),
          "loop ms",m["loop_ns"]/1e6,"predict ms",sum(w["ns"].get(k,0) for k in
          ("build","compute","communication","schedule_and_pack"))/1e6,"E2E ms",m["simulated_e2e_ns"]/1e6)

