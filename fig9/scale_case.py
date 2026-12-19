"""Generate a new orbital ring and a fresh series of synchronized inference bursts."""
from pathlib import Path
import random

def ring(data, orbit, count, rounds, seed, *, dynamic_pairs=False):
    step=120
    duration=7200
    satellites=[f"LEO{i:03}" for i in range(count)]
    manifest=data["physical_network"]
    manifest["time"].update(duration_s=duration,step_s=step)
    manifest["elements"]["satellites"]=[
        dict(orbit(i%2), satellite_id=s, satnum=44100+i,object_id=f"2026-018{chr(65+i//26)}{chr(65+i%26)}",
             inclination_deg=3.,mean_anomaly_deg=360*i/count) for i,s in enumerate(satellites)]
    manifest["elements"]["provenance"]["source_name"]="long-orbital-ring"
    manifest["ground_ingresses"][0].update(min_elevation_deg=3.)
    net=manifest["network"]
    net["nodes"]=[dict(node_id=s,role="compute",isl_terminals=2,sgl_terminals=1)
                  for s in satellites]+[dict(node_id="station",role="ground",isl_terminals=0,sgl_terminals=4)]
    net["explicit_pairs"]=[]
    for p in net["link_profiles"].values():
        p["setup_time_s"]=0.
    # The 16-node control has ~2734 km ISLs. Declare a longer-range
    # terminal profile in both arms; the 128-node ring uses the defaults.
    if count==16:
        net["link_profiles"]["communication_isl"]["islsim_config"]={"tx":{"tx_power_w":40.}}
    physical=data["physical"]
    physical["satellites"]=[dict(id=s) for s in satellites+["station"]]
    physical["cells"]=[dict(id="site",satellites=["station"])]
    devices=physical["devices"]=[dict(id="gateway",satellite="station",kind="terminal",external_access=True,
                                      max_external_links=count)]
    links=physical["links"]=[]
    def link(a,b,bw):
        links.append(dict(id=f"l{len(links)}",source=a,target=b,bandwidth_gbps=bw,latency_ns=200))
    base=data["cells"][0]
    cells=[]
    for i,s in enumerate(satellites):
        cid=f"cell{i:03}"
        physical["cells"].append(dict(id=cid,satellites=[s]))
        devices.append(dict(id=s+"sw",satellite=s,kind="switch",capacity_gbps=14400))
        ports=[s+"left",s+"right",s+"gsl"]
        for name in ports:
            devices.append(dict(id=name,satellite=s,kind="terminal",external_access=True))
            link(name,s+"sw",2 if name.endswith("gsl") else 100)
        for k in range(2):
            devices.append(dict(id=s+str(k),satellite=s,kind="gpu"))
            link(s+str(k),s+"sw",7200)
        nxt=satellites[(i+1)%count]
        net["explicit_pairs"].extend([[s,nxt],["station",s]])
        link(s+"right",nxt+"left",100)
        link("gateway",s+"gsl",2)
        cells.append(dict(base,id=cid,ingress_device=s+"0",output_device=s+"0",external_terminals=ports,
                          placements=[dict(rank=k,device=s+str(k)) for k in range(2)]))
    rng=random.Random(seed)
    rows=[]
    # The paired test keeps the token sequence but lets the live policy choose.
    for burst in range(rounds):
        t=10+(burst*59//(rounds-1))*step
        for j in range(count * (2 if dynamic_pairs else 1)):
            rid=f"r{burst:03}-{j:03}"
            n=rng.randint(64,1024)
            rows.append(dict(id=rid,user_device="gateway",arrival_ns=t*10**9,
                             input_tokens=n,output_tokens=rng.randint(32,128),input_bytes=n*4,
                             output_bytes_per_token=4,session_id="s"+rid,context_id=rid))
            if not dynamic_pairs:
                rows[-1]["cell"]=cells[j]["id"]
    data.update(cells=cells,requests=rows,satellite_roles={s:"mixed" for s in satellites},
                horizon_ns=duration*10**9)
    return rows,duration,step


def available_mib():
    return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])//1024

