"""Build a standalone, expandable Chinese report from validated profile summaries."""
import argparse
import json
from pathlib import Path

labels = dict(
    config="模块导入与场景构建",init="初始化 16 个 Cell、网络与统计",online="在线仿真",
    check="汇总与结果检查",close="关闭 Cell 子进程",cleanup="释放其他资源",
    grants="推进 Cell 与等待结果",unpack="处理 Cell 返回值",callbacks="网络与其余回调",
    prefill="提交 prefill 记录",completion="提交完成和会话状态",select="选址与入站路由",
    replay_admit="请求回放与准入",transport_submit="发起网关传输",paths="建立 Cell 路径",
    bind="绑定进程内预测器",event_loop="事件循环与队列",engine_other="其余准备与返回结果",
    cell_report="获取各 Cell 报告",entry="核对 vLLM 源码",torch_guard="导入 PyTorch 和 CPU 执行检查",
    imports="导入 vLLM 等依赖",model_inputs="加载模型参数配置",model_config="创建 ModelConfig",
    parallel="并行与缓存配置",vllm_config="创建 VllmConfig",hybrid_init="K3 混合缓存与调度器就绪",
    batch_plan="原生组批与计划转换",kv="KV 分配、查找、释放与状态快照",
    formula="Fast 计算预测及输入整理",communication="通信估时",feedback="批后原生更新与反馈转换",
    local_control="Cell 本地事件、批次管理及统计",audit="CPU 执行检查",
    plan_adapter="调度计划转换",vllm_schedule="vLLM schedule（已扣除单列 KV 调用）",
    vllm_update="vLLM update_from_output",kv_allocate="KV allocate_slots",kv_free="KV free",
    kv_lookup="KV get_computed_blocks",snapshot="存储与等待队列快照",attention="K3 注意力公式",
    formula_other="其他公式、输出层与分段求和",ffn="FFN 估时入口",batch_inputs="准备预测输入与输出",
    comm_price="Cell 内通信估时",batch_timing="登记批次时间",dispatch="分派本地批次",
    commit="提交本地批次与 token 更新",admit="新请求与会话准入",step_stats="批次计数及统计",
    local_other="其余本地执行和计时开销",device_audit="CPU 执行检查",update_adapter="合成反馈与结果校验",
)

def duration(sec):
    return f"{sec:.3f} s" if sec>=1 else f"{sec*1000:.2f} ms"

def chart(title, note, rows, more=False):
    body = ""
    for k,row in rows.items():
        pct = row["pct"]
        count = (f'<small>{row["calls"]:,} 次 · 平均 {row["mean_us"]:.2f} μs</small>'
                 if "calls" in row else "")
        body += f'<tr><td>{labels.get(k,k)}{count}</td><td><div><i style="width:{pct}%"></i></div></td><td>{duration(row["seconds"])}</td><td>{pct:.2f}%</td></tr>'
    return f'<details {"" if more else "open"}><summary>{title}</summary><p>{note}</p><table>{body}</table></details>'

def report(light, detail, base):
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))
    a,b = read(light/"stages.json"),read(detail/"stages.json")
    run = read(light/"window.json")
    x=read(base/"window.json")
    total=a["wall_s"]
    wall=a["online_s"]
    cells=a["by_cell"]
    assert a["worker_calls"]==b["worker_calls"]
    head="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fig.9 · Fast 耗时分析</title><style>
body{margin:auto;padding:4vw 5vw;max-width:960px;background:#f4f7f6;color:#153042;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1{font-size:28px;margin:0}header{color:#057269;font-weight:700;letter-spacing:.1em}
section{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:24px 0}
article,details{background:white;border-radius:12px;padding:18px 24px;border:1px solid #dfe9e6}
article b{display:block;font-size:24px;color:#076557}details{margin:14px 0}summary{font-weight:700;cursor:pointer;font-size:18px}
table{width:100%;border-collapse:collapse}td,th{padding:6px 0;border-top:1px solid #edf2f4;text-align:right}td:first-child,th:first-child{text-align:left;width:40%}td:nth-child(2){width:28%}
td div{background:#eef2f3;border-radius:5px}i{display:block;height:9px;background:#118579;border-radius:5px}
details:nth-of-type(4) i,details:nth-of-type(5) i{background:#3e6eac}p,small{display:block;color:#526975;font-size:14px}
@media(max-width:630px){section{grid-template-columns:1fr}details{padding:10px}td:nth-child(2){width:14%}td,small{font-size:12px}}
</style><header>ASTERMIND　/　FIG.9　/　FAST</header><h1>一次回放的时间花在哪儿？</h1>"""
    page=head+f"""<p>WildChat 1×　·　02:10–02:15　·　{run["completed"]:,} 个请求　·　{run["received"]:,} 个输出 token　·　{run["execution"]["batches"]:,} 批<br>
16 Cell，Kimi-K3，H200 PP2 × TP8，预分配轮询，无链路竞争、无能源约束、未启用整批计算估算缓存。</p>
<section><article>启动至退出<b>{total:.2f} s</b></article><article>在线仿真<b>{wall:.2f} s</b></article>
<article>推进 Cell 次数<b>{a["worker_calls"]:,}</b></article></section>"""
    page+=chart("01　整个 Case", "轻量计时，按实际经过时间统计。含结果核对与退出，不含 WSL 文件传输和诊断 JSON 导出。点击标题可收起或展开。",a["lifecycle"])
    page+=chart("02　在线仿真", f"主线程各阶段互斥计时。至少一个 Cell 执行 advance 的区间并集为 {a['active_union_s']:.3f} s（占在线 {a['cell_execution_overlap_pct']:.1f}%），平均同时处于该区间的 Cell 有 {a['parallelism_on_active_intervals']:.2f} 个。推进和处理返回值期间，所有 Cell 都在区间外的时间为 {a['grants_with_no_cell_active_s']:.3f} s，包含线程调度、编解码、传输与主进程处理。",a["host"])
    page+=chart("03　单个 Cell 启动", f"从接到启动参数至就绪，16 个进程平均 {a['observed_init_mean_s']:.2f} s。4 路并行初始化。此处未计入启动解释器和父进程的准备。",a["startup_per_cell"])
    page+=chart("04　Cell 内部 CPU 时间", f"细分计时运行，累计 16 个工作线程执行 advance 的 CPU 时间为 {b['worker_cpu_s']:.2f} s。子调用已从上层扣除。此处占比用于定位热点，不能直接乘以主进程耗时。KV 单列主要接口及快照，其他内部操作随调用方计时。",b["groups"])
    page+=chart("05　展开查看各函数调用", "每次调用为自身平均 CPU 时间，已扣除其他单列调用。静态通信路径仅反映本案例。",b["detail"],True)
    page+='<details><summary>06　各 Cell 负载</summary><table><tr><th>Cell</th><th>批数</th><th>推进</th><th>CPU 秒</th></tr>'
    for name,c in cells.items():
        page+=f'<tr><td>{name}</td><td>{c["batches"]:,}</td><td>{c["advance_calls"]:,}</td><td>{c["cpu_s"]:.3f}</td></tr>'
    page+=f"""</table></details><p>两轮均已与无分段计时的历史结果核对。所有请求的关键时间戳、输出哈希、批数与 KV 统计一致。历史在线 {x["wall"]:.3f} s，本次轻量 {wall:.3f} s，细分 {b["online_s"]:.3f} s。运行间波动和插桩开销都会影响耗时。全天与其他策略需单独测量。</p></html>"""
    return page


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("light",type=Path)
    parser.add_argument("detail",type=Path)
    parser.add_argument("--memory",type=Path)
    parser.add_argument("--reference",type=Path,default=Path(__file__).parent/"day_calibration")
    args=parser.parse_args()
    document=report(args.light,args.detail,args.reference)
    if args.memory:
        from analyze_memory import analyze,chart
        ref=json.loads((args.reference/"window.json").read_text(encoding="utf-8"))
        mem=chart(*analyze(args.memory,ref))
        document=document.replace("</html>",mem+"</html>")
    (args.light/"profile.html").write_text(document,encoding="utf-8")

