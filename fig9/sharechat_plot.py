"""Self-contained ShareChat window explorer, generated from measured progress."""
from pathlib import Path
import csv,json,sys
root=Path(sys.argv[1])/"fresh"
rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader((root/"rates.csv").open(encoding="utf-8-sig"))]
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ShareChat · Token 量和仿真速度</title>
<style>
body{background:#f1f5f9;color:#18334b;font:16px/1.6 "Microsoft YaHei",sans-serif;margin:0}
main{max-width:920px;margin:3vh auto;padding:22px}h1{font-size:26px;margin:0}p{color:#476175}
article{background:white;border-radius:15px;padding:22px}select{font:inherit;padding:5px;border:1px solid #b7cbd9;border-radius:6px;margin:4px 5px}
#r{float:right;color:#08736a;font-size:20px;font-weight:bold}svg{width:100%}text{font:14px "Microsoft YaHei",sans-serif;fill:#39556b}circle{cursor:pointer;stroke:white;stroke-width:1.5;opacity:.9}circle:hover{stroke:#12486a;stroke-width:3}#tip{padding:10px 14px;background:#e4f6f2;border-radius:8px}small{color:#456077}
</style><main><h1>ShareChat 1×　哪些因素和仿真速度有关？</h1>
<p>128 Cell · Qwen3-8B · TP2 · 00:00 至 02:00 · 选取 23 段约 5 分钟的连续观测，去掉启动和末尾不足一段的部分。每个点代表一个时间段。</p>
<article><div id="r"></div><label>横轴<select id="x"></select></label><label>纵轴<select id="y"></select></label>
<svg viewBox="0 0 840 412" id="plot" role="img" aria-label="散点与线性拟合"></svg><div id="tip">悬停或点击散点查看该时段的实测数据。</div></article>
<p>横轴统计最终完成的请求。按到达时刻归入各段，单条平均长度使用该段到达的请求。吞吐量按完成时间将整条请求的输出归入对应时段。所有 5 分钟总量都按实际观测秒数折算。</p>
<small>r 为 Pearson 相关系数。虚线只描述观测范围内的线性关系。负载、上下文长度、并行度同时变化，不能据此判定独立因果效应。倍率为仿真秒数除以实际经过秒数。</small></main>
<script>
const data=DATA; const G=id=>document.getElementById(id);
for(let d of data){d.out300=300*d.offered_out_s/10000;d.in300=300*d.in_s/10000;d.n300=d.req_s*300;d.batch300=d.batches_s*300/10000}
const X={out300:'输出总量（万 token / 5 分钟）',mean_target:'平均输出长度（token）',in300:'输入总量（万 token / 5 分钟）',mean_prompt:'平均输入长度（token）',n300:'到达请求量（条 / 5 分钟）',batch300:'批次数（万批 / 5 分钟）'};
const Y={wall_s_per_300:'实际耗时（秒 / 5 分钟）',sim_s_per_wall_s:'实时倍率',throughput:'输出吞吐量（token / 墙钟秒）'};
for(let [name,values] of [['x',X],['y',Y]]){G(name).innerHTML=Object.entries(values).map(([k,v])=>'<option value="'+k+'">'+v+'</option>').join('');G(name).onchange=draw}
function draw(){
const x=data.map(t=>t[G('x').value]), y=data.map(t=>t[G('y').value]), avg=a=>a.reduce((a,b)=>a+b,0)/a.length;
const cov=(a,b)=>avg(a.map((v,i)=>(v-avg(a))*(b[i]-avg(b))));
const r=cov(x,y)/Math.sqrt(cov(x,x)*cov(y,y));G('r').textContent='r = '+r.toFixed(3);
const scale=(a,n,l)=>v=>n+l*(.06+.88*(v-Math.min(...a))/(Math.max(...a)-Math.min(...a)));
const sx=scale(x,78,730), sy=scale(y,350,-310);
let t='';for(let i=0;i<6;i++){let val=a=>Math.min(...a)+i/5*(Math.max(...a)-Math.min(...a));let yy=sy(val(y));
t+='<path stroke="#dfebf0" d="M78 '+yy+' H808"/><text text-anchor="end" x="67" y="'+(yy+4)+'">'+val(y).toFixed(1)+'</text><text text-anchor="middle" x="'+sx(val(x))+'" y="374">'+val(x).toFixed(1)+'</text>'}
let line=[Math.min(...x),Math.max(...x)].map(v=>sx(v)+','+sy(avg(y)+cov(x,y)/cov(x,x)*(v-avg(x)))).join(' ');
t+='<polyline stroke="#c08023" stroke-dasharray="6 4" stroke-width="2" points="'+line+'"/>';
t+=x.map((v,i)=>'<circle cx="'+sx(v)+'" cy="'+sy(y[i])+'" fill="#0b8279" r="7" onclick="show('+i+')" onmouseenter="show('+i+')"/>').join('');
G('plot').innerHTML=t;
}
function show(i){let a=data[i];G('tip').textContent='第 '+(i+1)+' 段 · 从第 '+(a.start_s/60).toFixed(1)+' 分钟起 · '+a.arrivals+' 条请求 · 输出目标 '+a.requested_output.toLocaleString()+' token · 实际耗时 '+a.wall_s.toFixed(2)+' 秒 · '+a.sim_s_per_wall_s.toFixed(2)+' 倍实时'}
draw()
</script></html>"""
(root/"token_speed.html").write_text(html.replace("DATA",json.dumps(rows)),encoding="utf8")
