"""Standalone viewer for the measured replay and the recorded tree paths."""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1]) / "fresh"
s = json.loads((root/"replay_summary.json").read_text(encoding="utf8"))
case = json.loads((root/"scenario.json").read_text(encoding="utf8"))
times = sorted(set(q["arrival_ns"]//10**9 for q in case["requests"]))
assert len(times)==len(s["scoring"])==8 and len(case["cells"])==128
for at, row in zip(times,s["scoring"]):
    assert row["key"][0] == at//120 + 1
    row["at"] = at

def groups(part, rows):
    values = s[part].copy()
    result = []
    for label, keys in rows:
        total = sum(values.pop(key,{}).get("seconds",0) for key in keys.split())
        result.append([label,total])
    result.append(["其余事件与状态维护",sum(x["seconds"] for x in values.values())])
    return result

wall = groups("wall",[
    ("等待或同步调用 Cell","wait single_rpc"),
    ("全网带宽分配与传输推进","allocate publish comm_rebalance comm_settle"),
    ("通信记录写入与压缩","trace_pack"),
    ("网络帧刷新","comm_refresh comm_network_changed"),
    ("传输提交、路径与到达","comm_attempt comm_arrive comm_submit_transfer"),
    ("Cell 派发与回包处理","advance _receive"),
    ("选择 Cell","engine_select")])
cpu = groups("cell",[
    ("同星 TP2 通信估时","local_comm local_plan operator_quote comm_planner rank_quote bound_eval partial_lookup"),
    ("vLLM 组批与调度","plan"),
    ("本地事件、审计与统计","local_loop audit_step"),
    ("批次完成与状态更新","complete"),
    ("Fast 计算预测","compute"),
    ("实验批次校验","batch_digest"),
    ("预测输入与结果封装","predict_other"),
    ("负载与 KV 状态读取","load_kv")])
payload = dict(wall=wall,cpu=cpu,rows=s["scoring"],busy=s["wait_with_worker_s"],
               other=s["wait_without_worker_s"],rpc=s["rpc"],rounds=s["rounds"])
html = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fast · 128 Cell 回放剖析</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f8;color:#162e43;font:15px/1.6 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1120px;margin:32px auto;padding:0 18px}h1,h2,p{margin:0 0 12px}h1{font-size:29px}h2{font-size:19px}
small,p{color:#496177}small{font-size:13px}section{padding:24px;background:white;border:1px solid #dce4ea;border-radius:14px;margin-top:18px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}b{color:#0b776f}button{border:1px solid #d2dee8;background:white;padding:7px 11px;border-radius:6px;color:#30516a;cursor:pointer;font:inherit;margin:0 5px 5px 0}
button[aria-pressed=true]{background:#145578;color:white;border-color:#145578}button:hover{border-color:#128577}
.metric{display:flex;justify-content:space-between;gap:8px;font-size:14px;margin-top:11px}.track{height:7px;border-radius:5px;background:#edf2f5;margin:4px 0 8px}.fill{height:100%;border-radius:5px;background:#247b9b}#cpu .fill{background:#148576}
svg{width:100%;max-height:355px}#route{overflow-wrap:anywhere;font:13px/1.7 monospace;color:#38556f;margin:12px 0}
#facts{font-size:17px;color:#0d766d;margin:16px 0}summary{cursor:pointer} @media(max-width:800px){.grid{grid-template-columns:1fr}section{padding:14px}.metric{font-size:13px}}
</style><main><small>ASTERMIND　 /　 FAST MODE　 /　 QWEN3-8B · TP2</small><h1>128 Cell 的回放时间花在哪里？</h1>
<p>两小时仿真 · 2,048 条请求 · 97,851 批 · 一次冷启动复测。左图按主线程经历的时间拆分，右图合计 128 个进程的 CPU 时间。两图不能相加。</p>
<div class="grid"><section><h2 id="wh"></h2><div id="wall"></div></section><section><h2 id="ch"></h2><div id="cpu"></div></section></div>
<section><h2>主进程等 Cell 时发生了什么？</h2><p id="waitText"></p><p>等待期间的子进程活动按时间区间取并集。间隙可能包含线程排队、进程调度、序列化、收发及首次创建运行器，无法直接等同于纯通信时间。</p></section>
<section><h2>从快照读取 Gateway 到 Cell 的路径</h2><p>选择一波请求和一个样本 Cell。环上 128 个点表示卫星，按编号排列。橙线为前驱树还原的接入路径，绿色为星间转发，灰环表示候选邻接关系。已折叠星内设备，图形不表示地理方位和距离。</p>
<div id="times"></div><div class="grid"><svg viewBox="0 0 390 354" id="ring" role="img" aria-label="选中路径在星座环上的位置"></svg>
<div><p id="window"></p><div id="cells"></div><div id="facts"></div><p id="ends"></p><details><summary>展开全部转发卫星</summary><div id="route"></div></details>
<small>直线距离用于打分。路径跳数由图决定，正式传输耗时还要结合当时的带宽竞争。网关位于图心仅为便于阅读。</small></div></div></section></main>
<script>
const data=PAYLOAD, el=id=>document.getElementById(id);
function bars(id,title,header){
 const all=data[id].reduce((a,b)=>a+b[1],0);el(header).textContent=title+'　'+all.toFixed(2)+' s';
 el(id).innerHTML=data[id].map(([name,v])=>'<div class="metric"><span>'+name+'</span><strong>'+v.toFixed(2)+' s　'+(100*v/all).toFixed(1)+'%</strong></div><div class="track"><div class="fill" style="width:'+100*v/all+'%"></div></div>').join('')}
bars('wall','回放实际用时','wh');bars('cpu','Cell 累计 CPU','ch');
el('waitText').textContent=data.rounds.toLocaleString()+' 轮非空派发，共 '+data.rpc.toLocaleString()+' 次 Cell 调用。主线程等待或同步调用期间，有 '+data.busy.toFixed(2)+' 秒至少一个 Cell 正在执行 advance，另有 '+data.other.toFixed(2)+' 秒没有 Cell 处于该函数内。';
let wave=0, cell=2;
function buttons(id,items,current,update){el(id).innerHTML='';items.forEach((name,i)=>{let b=document.createElement('button');b.textContent=name;b.setAttribute('aria-pressed',String(i===current));b.onclick=()=>{update(i);draw()};el(id).appendChild(b)})}
function xy(i){let a=i*Math.PI/64-Math.PI/2;return [195+143*Math.cos(a),177+143*Math.sin(a)]}
function dot(p,r,c){return '<circle cx="'+p[0]+'" cy="'+p[1]+'" r="'+r+'" fill="'+c+'"/>'}
function draw(){
 const row=data.rows[wave], start=(row.key[0]-1)*120, entry=row.sample[cell], path=entry.owner_path.slice(1), pts=path.map(n=>xy(Number(n.slice(3))));
 buttons('times',data.rows.map(x=>x.at+' s'),wave,i=>wave=i);buttons('cells',row.sample.map(x=>x.cell),cell,i=>cell=i);
 el('window').textContent='快照区间 ['+start+', '+(start+120)+') 秒 · '+row.reachable+' / 128 个 Cell 可达';
 el('facts').textContent='几何距离 '+entry.distance_km.toFixed(2)+' km　·　'+(path.length-1)+' 跳 ISL';
 el('ends').textContent='Gateway → '+path[0]+(path.length>1?' → … → '+path[path.length-1]:'')+' → '+entry.cell;
 el('route').textContent=entry.owner_path.join(' → ');
 let svg='<circle cx="195" cy="177" r="143" fill="none" stroke="#b7c8d4" stroke-width="2"/>';
 for(let i=0;i<128;i++)svg+=dot(xy(i),2.4,'#9cb1c3');
 svg+='<polyline points="195,177 '+pts[0]+'" fill="none" stroke="#df8a15" stroke-width="3"/><polyline points="'+pts.join(' ')+'" fill="none" stroke="#078479" stroke-width="4"/>';
 for(let p of pts)svg+=dot(p,3,'#078479');
 svg+=dot(pts[0],6,'#df8a15')+dot(pts[pts.length-1],4.5,'#153c75')+dot([195,177],7,'#df8a15');
 for(let [x,y,t] of [[195,201,'Gateway'],[195,19,'000'],[363,182,'032'],[195,343,'064'],[26,182,'096']])svg+='<text text-anchor="middle" x="'+x+'" y="'+y+'" fill="#304d66" font-size="13">'+t+'</text>';
 el('ring').innerHTML=svg
}draw()
</script></html>"""
(root/"replay.html").write_text(html.replace("PAYLOAD",json.dumps(payload)),encoding="utf8")
