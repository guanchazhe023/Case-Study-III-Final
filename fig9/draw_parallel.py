"""Build the measured concurrency chart and an adjustable fixed-cost projection."""
from pathlib import Path
from collections import Counter
from html import escape
import json, math

root = Path(__file__).resolve().parent
out = root / 'profile_754_light'
def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

light = read(out/'stages.json')
detail = read(root/'profile_754_detail/stages.json')
case = read(out/'window.json')
cells = case['probe']['cells']
intervals = [i[:2] for cell in cells for i in cell['intervals']]
events = sorted((t,d) for a,b in intervals for t,d in [(a,1),(b,-1)])
base = prev = events[0][0]
span = events[-1][0]-base
hist = Counter()
count = 0
for t,d in events:
    hist[count] += (t-prev)/1e9
    prev,count = t,count+d
active=sum(v for k,v in hist.items() if k)
assert count==0 and abs(active-light['active_union_s'])<1e-6
assert len(intervals)==light['worker_calls']
W,H=1340,1640
navy,ink,muted,teal,blue,gold,lightgray = '#112D40','#17394D','#486579','#087D77','#3868AC','#CE7929','#E4ECF0'
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Microsoft YaHei, sans-serif">']
def box(x,y,w,h,color):
    svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>')
def text(x,y,s,size=20,color=ink,bold=False,align="start",id=""):
    attr=f' id="{id}"' if id else ''
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{align}" dominant-baseline="central"{attr}>{escape(s)}</text>')
def title(x,y,s):
    text(x,y,s,26,navy,True)
def line(y):
    box(44,y,1252,1,'#D4E0E6')
def bar(x,y,w,parts):
    offset=x
    for v,c in parts:
        box(offset,y,w*v,22,c)
        offset+=w*v
def legend(x,y,label,color):
    box(x,y-7,14,14,color)
    text(x+23,y,label,19,ink,True)
def rows(x,y,items,den,c):
    assert abs(sum(v for _,v in items)-den)<.001
    peak=max(v for _,v in items)
    for i,(label,v) in enumerate(items):
        top=y+44*i
        text(x,top,label,19)
        box(x+216,top-6,187,13,lightgray)
        box(x+216,top-6,187*v/peak,13,c)
        text(x+505,top,f'{v:.2f} s',18,muted,False,'end')
        text(x+594,top,f'{100*v/den:.1f}%',20,c,True,'end')

box(0,0,W,H,'#FFFFFF')
box(0,0,W,119,navy)
text(44,40,'AsterMind   /   一次回放的耗时与并行度',34,'#FFFFFF',True)
text(44,88,'WildChat 1×    ·    5 分钟窗口    ·    754 个请求    ·    192,359 批    ·    H200   PP2 × TP8    ·    16 个 Cell',21,'#CDE4EE')
life=light['lifecycle']
total=light['wall_s']
init=life['init']['seconds']
online=light['online_s']
close=life['close']['seconds']
rest=total-init-online-close
title(44,158,f'01    整次实验   /   {total:.2f} 秒')
text(1296,158,'按实际经过时间统计，包含启动与退出',19,muted,False,'end')
palette=[blue,teal,gold,'#8A9DA8']
values=[init,online,close,rest]
bar(44,194,1252,[(v/total,c) for v,c in zip(values,palette)])
for x,label,v,c in zip([44,396,724,1006],['初始化','在线仿真','关闭 Cell','配置、校验及清理'],values,palette):
    legend(x,247,label,c)
    text(x+23,283,f'{v:.2f} 秒    {100*v/total:.2f}%',22,ink,True)
line(316)
title(44,354,f'02    在线仿真   /   {online:.2f} 秒')
title(698,354,f'03    Cell 内部   /   {detail["worker_cpu_s"]:.2f} CPU 秒')
text(44,395,'主线程实际经过时间，包含等待子进程的时间',19,muted)
text(698,395,'细分计时轮次，16 个进程累计，已扣除嵌套调用',19,muted)
box(667,342,1,403,lightgray)
h=light['host']
def sec(*keys):
    return sum(h[k]['seconds'] for k in keys)
grants=sec('grants','unpack')
bind=sec('bind')
paths=sec('paths')
var=online-bind-paths
fixed=total-var
mainitems=[('Cell 执行区间并集',active),('绑定预测器',bind),
           ('推进与接收的其余时间',grants-active),('网络及其他回调',sec('callbacks')),
           ('建立通信路径',paths),('请求与时间线管理',sec('event_loop','select','completion','prefill','replay_admit')),
           ('传输提交、报告等',sec('transport_submit','cell_report','engine_other'))]
rows(44,444,mainitems,online,teal)
groups=detail['groups']
parts=[('组批与计划转换','batch_plan'),('计算预测与输入整理','formula'),
       ('本地批次与事件管理','local_control'),('KV 管理与状态快照','kv'),
       ('批后更新与反馈','feedback'),('设备检查','audit'),('通信估时','communication')]
rows(698,444,[(label,groups[k]['seconds']) for label,k in parts],detail['worker_cpu_s'],blue)
text(44,757,'两栏分母不同。左侧按时间轴去重，右侧把各 Cell 的 CPU 工作量相加。横条按各栏最大项缩放。',18,muted)
line(787)
title(44,828,'04    主进程下发任务，多个 Cell 并行执行')
text(1296,828,'实测时间轴   /   从首次推进 Cell 开始计时',19,muted,False,'end')
text(44,872,f'在至少一个 Cell 执行期间，平均有 {light["parallelism_on_active_intervals"]:.2f} 个 Cell 同时推进，峰值 {max(hist)} 个。主进程收齐本轮结果后再推进全局时钟。',20,ink)
x0,w=138,1158
for j in range(16):
    yy=928+17*j
    box(x0,yy,w,13,'#EFF4F6')
    text(45,yy+6.5,f'Cell {j:02}',14,muted)
    duty=[0.0]*w
    for a,b,*_ in cells[j]['intervals']:
        l=(a-base)*w/span
        r=(b-base)*w/span
        for k in range(int(l),min(w,math.ceil(r))):
            duty[k]+=min(k+1,r)-max(l,k)
    shades=['#EFF4F6','#BDDCDA','#71B8B3','#369892',teal]
    start=0
    level=[min(4,math.ceil(4*v)) for v in duty]+[-1]
    for end in range(1,w+1):
        if level[end]!=level[start]:
            if level[start]:
                box(x0+start,yy,end-start,13,shades[level[start]])
            start=end
for s in [0,3,6,9,12,span/1e9]:
    xx=x0+w*(s*1e9/span)
    text(round(xx),908,f'{s:g} s' if s<=12 else f'{s:.2f} s',16,muted,False,'end' if s>12 else 'middle')
    box(xx,922,1,278,'#C3D4DE')
text(44,1225,f'颜色越深，该时段内 Cell 执行占比越高。{len(intervals):,} 个执行区间中，至少两个 Cell 同时推进的总时长为 {active-hist[1]:.2f} 秒。',18,muted)
mc,wc=light["main_cpu_s"],light["worker_cpu_s"]
legend(44,1272,f'主进程 CPU   {mc:.2f} 秒  ·  {mc/(mc+wc):.1%}',gold)
legend(455,1272,f'16 个 Cell 推进 CPU   {wc:.2f} 秒  ·  {wc/(mc+wc):.1%}',teal)
bar(44,1298,1252,[(mc/(mc+wc),gold),(wc/(mc+wc),teal)])
text(44,1344,'轻量计时轮次。此比例只比较主进程与 Cell 推进线程的 CPU 用量，未包含子进程启动、绑定及收发等时间。',18,muted)
line(1364)
title(44,1402,'05    连续回放越长，初始化占比越低')
text(1296,1402,'按本轮相同负载密度线性外推，全天未实测',19,muted,False,'end')
for i,(label,n) in enumerate([('5 分钟 · 实测',1),('1 小时',12),('6 小时',72),('24 小时',288)]):
    x=44+i*319
    fraction=init/(fixed+n*var)
    text(x,1450,label,19,muted)
    text(x+280,1450,f'{fraction:.1%}',24,blue,True,'end')
    box(x,1478,280,14,lightgray)
    box(x,1478,280*fraction,14,blue)
text(44,1532,f'假设同一 Case 仅启动一次。固定部分约 {fixed:.2f} 秒，包含初始化、路径与预测器绑定等。每多回放 5 分钟，估计增加 {var:.2f} 秒。',18,ink)
text(44,1570,'不同 Case 目前仍分别启动。高负载组批、长时间内存增长和不同调度策略都可能改变实测比例。',18,muted)
text(44,1606,'数据来源    Fig.9  ·  轻量计时与函数级计时两轮独立采样    /    固定网络、无链路竞争、无能源约束',16,muted)
svg.append('</svg>')
content=''.join(svg)
(out/'parallel.svg').write_text(content,encoding='utf-8')
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Fast 并行度与初始化占比</title>
<style>body{background:#e8eef1;margin:0;color:#17394D;font:18px system-ui,sans-serif}main{max-width:1270px;margin:auto;background:white}svg{width:100%;height:auto;display:block}footer{position:sticky;bottom:0;padding:18px 3.3%;background:#112D40;color:white;display:flex;gap:18px;align-items:center;flex-wrap:wrap}input{flex:1;min-width:170px;accent-color:#64DBCF}output{color:#98EDDF;font-weight:700;min-width:310px}</style><main>"""+content+"""
<footer><label for="n">调整连续回放时长</label><input type="range" id="n" min="1" max="288" value="288"><output id="result"></output></footer>
<script>
const n=document.getElementById('n');
function update(){let m=5*n.value; document.getElementById('result').textContent=Math.floor(m/60)+' 小时 '+m%60+' 分钟  ·  初始化占比 '+(100*INIT/(FIXED+n.value*VAR)).toFixed(2)+'%'}
n.oninput=update;update()
</script></main></html>""".replace('INIT',str(init)).replace('FIXED',str(fixed)).replace('VAR',str(var))
(out/'parallel.html').write_text(page,encoding='utf-8')
print('active, concurrent, peak, fixed, variable',active,active-hist[1],max(hist),fixed,var)

