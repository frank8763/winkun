"""Plot only audited T975 test decisions, no re-calibration or inference."""
import json, math, os
from t962_manuscript import D,R,start,text,rect,BLUE,GRAY,TEAL,RUST,INK,line,LIGHT,dot
assert os.sched_getaffinity(0)=={14}
rd=lambda p:json.loads(p.read_text())
p=rd(R/'t975_event/review/RESULT.json')
a=rd(R/'t975_report/CHECK.json')
assert p['passed']==a['passed'] and p['gate']==a['gate'] and p['metrics']==a['metrics']
c0=a['calibration'];n=a['denom']
sf,c=start(654,397)
def label(x,y,w,msg,size=10,col=INK,bold=False,align=0):
    h=text(c,x,y,w,str(msg),size,col,bold,align)
    assert h<1.83*size,(msg,h)
def rule(y):line(c,18,y,636,y,LIGHT,.7)
label(18,10,470,'同一预测器，哪种校准能保留安全动作？',15,BLUE,True)
label(468,15,168,'T975     /     封闭检验 32 对',9.6,GRAY,True,2)
rule(41)
for x,t in zip([18,151,250,346,439,539],['离线判定规则','危险误放','接触误放','仅制动保留','仅推进保留','合计保留']):
    label(x,49,96,t,9.7,GRAY,True)
for i,(tag,t,col) in enumerate([('raw','未校准',GRAY),('numeric','数值下界',BLUE),('event','危险事件',TEAL)]):
    m=p['metrics'][tag];g=p['groups'][tag]
    y=70+23*i
    if i==2:rect(c,15,y-2,622,20,'#E6F3F1')
    for x,s in zip([18,151,250,346,439,539],[t,f"{m['miss']} / {n['unsafe']}",f"{m['contact_miss']} / {n['contacts']}",
        *[f"{g[b]['retained']} / {g[b]['feasible']}" for b in ['brake','drive','all']]]):
        label(x,y,102,s,10.8,col,True)
rule(143)
label(18,151,460,'安全动作和危险动作的原始预测分布',12,BLUE,True)
label(482,154,154,'预测净空（cm）',9.5,GRAY,True,2)
thresholds=[('原始',5.,GRAY),('事件',max(5.,100*c0['event']) if c0['event']!=None else 5.,TEAL),
            ('数值',5.+100*c0['numeric'],BLUE)]
for i,(t,v,col) in enumerate(thresholds):
    x=20+i*146
    line(c,x,184,x+17,184,col,1.6,True)
    op='>' if i==1 and c0['event']!=None and c0['event']>=.05 else '≥'
    label(x+22,176,123,f'{t}  {op} {v:.3f}',9.4,col,True)
label(444,176,190,'线的位置按未舍入数值绘制',9,GRAY,False,2)
unsafe=[100*min(s) for scores,truth in zip(p['segments'][64:],p['truth'][64:]) for s,y in zip(scores,truth) if y<.05]
groups=[('危险动作',sorted(unsafe),RUST),('仅制动起点',a['profiles']['brake']['best_safe_cm'],TEAL),
        ('仅推进起点',a['profiles']['drive']['best_safe_cm'],TEAL)]
values=unsafe+[v for t,v,col in thresholds]+a['profiles']['all']['best_safe_cm']
left=math.floor(min(0.,min(values)));right=math.ceil(max(values)+.25)
step=math.ceil((right-left)/9);xx=lambda v:119+(v-left)*505/(right-left)
for v in range(left,right+1,step):
    line(c,xx(v),203,xx(v),312,LIGHT,.45)
    label(xx(v)-12,314,24,v,8.8,GRAY,False,1)
for i,(name,values,col) in enumerate(groups):
    y=219+i*37
    line(c,119,y,624,y,'#DFE8EA',.5)
    label(18,y-8,98,f'{name}  {len(values)}',9.2,col,True)
    for j,v in enumerate(values):
        dot(c,xx(v),y+((j*3)%7-3)*3.05,col,1.65 if not i else 2.05)
for i,(t,v,col) in enumerate(thresholds):
    line(c,xx(v),200,xx(v),310,col,1.1,True)
rule(335)
label(18,341,619,'红点为每个危险动作的评分，绿点为该起点真实安全动作中的最高分。点的竖向错开只为减少重叠。',9.25,GRAY)
label(18,358,619,'危险误放按分支计，保留按起点计。三种判定使用同一批原始分数。真实净空须全程至少 5 cm。',9.25,GRAY)
label(18,375,619,'训练场固定干预，截止 4.8 秒。图中保留数不代表导航到达数。',9.25,GRAY)
file=D/'T975_EVENT.png'
assert not file.exists()
sf.write_to_png(str(file))

