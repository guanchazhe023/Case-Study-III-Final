"""Aggregate contemporaneous samples only; never add per-process high-water marks."""
import argparse
import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

names=dict(config="导入",init="初始化",online="在线仿真",check="校验",close="退出",export="导出")
def analyze(folder, ref):
    case = json.loads((folder/"window.json").read_text(encoding="utf-8"))
    for key in ("trace_sha256","config_sha256","hashes","timings","execution","received","status"):
        assert case[key] == ref[key], key
    cells = {str(entry["pid"]):k for k,entry in case["summary"]["cell_compute"].items()}
    rows = defaultdict(list)
    cell_peaks = defaultdict(float)
    with (folder/"memory.csv").open(encoding="utf-8",newline="") as src:
        for r in csv.DictReader(src):
            rows[int(r["sample"])].append(r)
    series=[]
    for index,group in sorted(rows.items()):
        r=group[0]
        row=dict(seconds=float(r["elapsed_s"]),phase=r["phase"],scan_ms=float(r["scan_ms"]),
                 wsl_available=int(r["wsl_available_kib"])/1024, processes=len(group))
        for k in ("rss","pss","uss","swap"):
            row[k]=sum(int(m[k+"_kib"]) for m in group)/1024
        main=[m for m in group if m["pid"]==r["root_pid"]]
        row["main_pss"]=sum(int(m["pss_kib"]) for m in main)/1024
        row["main_rss"]=sum(int(m["rss_kib"]) for m in main)/1024
        current={cells[m["pid"]]:int(m["pss_kib"])/1024 for m in group if m["pid"] in cells}
        for key,value in current.items():
            cell_peaks[key]=max(cell_peaks[key],value)
        row["cells_pss"]=sum(current.values())
        row["cell_count"]=len(current)
        row["other_pss"]=row["pss"]-row["cells_pss"]-row["main_pss"]
        series.append(row)
    online=[r for r in series if r["phase"]=="online" and r["cell_count"]==len(cells)]
    assert len(online)>=3 and len(cell_peaks)==case["args"]["cells"]
    metrics=("rss","pss","uss","swap","main_pss","main_rss","cells_pss","other_pss")
    peaks={k:max(r[k] for r in series) for k in metrics}
    phase_stats={}
    for phase in dict.fromkeys(r["phase"] for r in series):
        samples=[r for r in series if r["phase"]==phase]
        phase_stats[phase]=dict(samples=len(samples),peak_pss=max(r["pss"] for r in samples),
                                peak_rss=max(r["rss"] for r in samples))
    result=dict(units="MiB",trace_matches=True,samples=len(series),online_samples=len(online),
                median_period_s=st.median(b["seconds"]-a["seconds"] for a,b in zip(series,series[1:])),
                median_scan_ms=st.median(r["scan_ms"] for r in series),
                peak_by_metric=peaks,at_peak_pss=max(series,key=lambda r:r["pss"]),
                phases=phase_stats,online_avg={k:st.mean(r[k] for r in online) for k in metrics},
                online_first_last_pss=[online[0]["pss"],online[-1]["pss"]],
                online_each_cell_mean=st.mean(r["cells_pss"] for r in online)/len(cells),
                per_cell_peak_pss=dict(sorted(cell_peaks.items())),
                min_wsl_available=min(r["wsl_available"] for r in series),
                wsl_total_mib=int(group[0]["wsl_total_kib"])/1024)
    (folder/"memory_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    with (folder/"series_mib.csv").open("w",newline="",encoding="utf-8") as dst:
        w=csv.DictWriter(dst,fieldnames=list(series[0]))
        w.writeheader()
        w.writerows(series)
    return result,series


def chart(stats,series):
    peak=stats["at_peak_pss"]
    avg=stats["online_avg"]
    peaks=stats["peak_by_metric"]
    scale=math.ceil(peaks["rss"]/1024)
    def x(row):
        return 48+814*row["seconds"]/series[-1]["seconds"]
    def y(value):
        return 265-224*value/1024/scale
    s=f"""<details open><summary>07　主机内存曲线 · 单独复跑</summary>
    <p>峰值 PSS 为 <b>{peak['pss']/1024:.2f} GiB</b>，出现在{names[peak['phase']]}阶段的第 {peak['seconds']:.1f} 秒（从运行开始计）。在线平均 PSS 为 {avg['pss']/1024:.2f} GiB，主进程 {avg['main_pss']:.1f} MiB，单个 Cell 平均 {stats['online_each_cell_mean']:.1f} MiB。</p>
    <svg viewBox="0 0 890 310" role="img" aria-label="进程树实际内存占用随时间变化，单位 GiB">
    <text x="8" y="19" font-size="13">GiB</text>"""
    for i in range(0,scale+1,max(1,round(scale/6))):
        py=y(i*1024)
        s+=f'<path d="M48 {py:.1f}H862" stroke="#dce7ea"/><text x="12" y="{py+5:.1f}" font-size="13">{i}</text>'
    for i in range(6):
        s+=f'<text x="{48+814*i/5:.1f}" y="289" font-size="13" text-anchor="middle">{series[-1]["seconds"]*i/5:.0f} s</text>'
    for phase in ("init","online","close"):
        items=[v for v in series if v["phase"]==phase]
        if items:
            start=x(items[0])
            s+=f'<path d="M{start:.1f} 34V265" stroke="#7a929e" stroke-dasharray="4 3"/><text x="{start:.1f}" y="30" font-size="12" text-anchor="middle">{names[phase]}</text>'
    for name,color in (("rss","#84929c"),("pss","#0b826c"),("uss","#516ab5")):
        coords=" ".join(f'{x(r):.1f},{y(r[name]):.1f}' for r in series)
        s+=f'<polyline fill="none" points="{coords}" stroke="{color}" stroke-width="2.4"/>'
    for r in series:
        s+=f'<rect x="{x(r)-2:.1f}" y="36" width="4" height="229" fill="transparent"><title>{r["seconds"]:.1f} s · {names[r["phase"]]} · PSS {r["pss"]/1024:.2f} GiB · RSS {r["rss"]/1024:.2f} GiB</title></rect>'
    s+="</svg>"
    s+=f"""<p><b style="color:#0b826c">PSS 按比例分摊共享页</b>　·　<b style="color:#516ab5">USS 独占页</b>　·　<b style="color:#84929c">RSS 含重复共享页</b></p><table>
    <tr><th>阶段</th><th>采样数</th><th>PSS 峰值</th><th>RSS 峰值</th></tr>"""
    for phase,r in stats["phases"].items():
        s+=f'<tr><td>{names[phase]}</td><td>{r["samples"]}</td><td>{r["peak_pss"]/1024:.2f} GiB</td><td>{r["peak_rss"]/1024:.2f} GiB</td></tr>'
    return s+f"""</table><p>Linux 进程树累计采样 {stats["samples"]} 次，中位间隔 {stats["median_period_s"]:.2f} s，采样峰值可能漏掉极短的突发分配。USS 峰值 {peaks["uss"]/1024:.2f} GiB，交换区峰值 {peaks["swap"]:.1f} MiB。WSL 可用内存最低 {stats["min_wsl_available"]/1024:.2f} GiB。内存监控单独运行，按相同请求和输出复核。此处统计仿真程序实际使用的主机内存，不含模拟 GPU 显存。</p></details>"""


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--reference",type=Path,default=Path(__file__).parent/"day_calibration")
    args=p.parse_args()
    ref=json.loads((args.reference/"window.json").read_text(encoding="utf-8"))
    stats,series=analyze(args.folder,ref)
    print(json.dumps(stats,indent=2))

