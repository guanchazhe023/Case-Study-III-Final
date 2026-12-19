"""Plot Linux process-tree PSS for each independently measured Fast case."""
import csv
import json
import sys
from pathlib import Path
from itertools import groupby
from html import escape

base = Path(__file__).resolve().parent
colors = ["#2355a1", "#008778", "#d49226"]
labels = ["Cell 进程", "主进程", "辅助进程"]


def panel(folder, title):
    root = base / folder / "fresh"
    profile = json.loads((root/"profile.json").read_bytes())
    workers = {w["pid"] for w in profile["workers"].values()}
    samples = []
    with (root/"memory.csv").open() as f:
        for _, group in groupby(csv.DictReader(f), lambda r: r["sample"]):
            parts = [0, 0, 0]
            for row in group:
                pid = int(row["pid"])
                part = 0 if pid in workers else 1 if pid == profile["pid"] else 2
                parts[part] += int(row["pss_kib"]) / 1048576
            samples.append((float(row["elapsed_s"]), *parts))
    peak = max(sum(s[1:]) for s in samples)
    stop = max(samples[-1][0],profile["total_s"])
    def x(t):
        return 58 + t*920/stop
    def y(m):
        return 245 - m*18
    items = []
    for i in range(0,13,3):
        items.append(f'<path d="M58 {y(i)}h920" stroke="#dce7f0"/><text x="44" y="{y(i)+5}" text-anchor="end">{i}</text>')
    for i in (3,2,1):
        pts = " ".join(f"{x(s[0]):.2f},{y(sum(s[1:i+1])):.2f}" for s in samples)
        items.append(f'<polygon points="58,245 {pts} {x(samples[-1][0])},245" fill="{colors[i-1]}"/>')
    stages=profile["stages"]
    replay=sum(stages[k] for k in ("imports","inputs","network","cell_init","engine","bind_and_enqueue"))
    for t in [replay, replay+stages["replay"]]:
        items.append(f'<path d="M{x(t)} 22V245" stroke="#933947" stroke-dasharray="4 3" stroke-width="1.7"/>')
    for i in range(6):
        t=i*stop/5
        items.append(f'<text x="{x(t)}" y="270" text-anchor="middle">{t:.1f} s</text>')
    return f"""<section><h2>{escape(title)} <strong>峰值 {peak:.2f} GiB</strong></h2>
<svg viewBox="0 0 1020 283" aria-label="进程树 PSS 随墙钟时间变化">{''.join(items)}</svg>
<p>回放区间 {replay:.2f} 至 {replay+stages['replay']:.2f} 秒　·　脚本至 QoS 导出 {profile['total_s']:.2f} 秒　·　{len(samples)} 次采样</p></section>"""


if __name__ == "__main__":
    legend = "".join(f'<span style="color:{color}">■ {label}</span>' for color,label in zip(colors,labels))
    cases = [panel(*arg.split("=",1)) for arg in sys.argv[1:]]
    (base/"process_memory.html").write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Fast Mode 进程内存</title><style>body{{background:#f2f6fa;color:#162e46;max-width:1060px;margin:40px auto;font:16px/1.6 "Microsoft YaHei",sans-serif}}
section{{padding:22px 28px;background:white;margin:20px 0;border-radius:10px}}strong{{float:right}}h2{{margin:0;font-size:20px}}p,text{{color:#445e78;fill:#445e78;font-size:15px}}span{{margin-right:24px;font-weight:bold}}</style>
<h1>Fast Mode 进程树内存</h1>{legend}<span style="color:#933947">┊ 回放起止</span>
<p>纵轴统一为 0 至 12 GiB，按 PSS 分摊共享内存。横轴为每次运行的实际秒数，含 QoS 导出后的校验。采样间隔为 16 Cell 每 0.4 秒、128 Cell 每 3.2 秒，短峰值可能漏采。两条虚线在短回放中可能重叠。</p>
{''.join(cases)}</html>""",encoding="utf8")
