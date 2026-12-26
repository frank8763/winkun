"""Paired result and descriptive separation diagnostics from the sealed records only."""
import math, json, os
from t962_manuscript import D,R,start,text,rect,BLUE,GRAY,TEAL,RUST,INK,line,LIGHT,dot
assert os.sched_getaffinity(0)=={14}
def read(path):return json.loads(path.read_text())
p=read(R/'t977_breach/pending/review/RESULT.json')
a=read(R/'t977_report/CHECK.json')
assert p['gate']==a['gate'] and p['metrics']==a['metrics']
den=p['denom'];colors=[BLUE,TEAL];models=['control','joint']
sf,c=start(686,446)
def label(x,y,w,msg,size=10,col=INK,bold=False,align=0):
    h=text(c,x,y,w,str(msg),size,col,bold,align)
    assert h<1.82*size,(msg,h)
def rule(y):line(c,20,y,666,y,LIGHT,.8)
label(20,11,511,'分动作首次越线监督能否保住更多安全动作？',15,BLUE,True)
label(495,16,171,'T977    /    独立检验 32 对',9.8,GRAY,True,2)
rule(43)
xs=[20,147,246,344,438,532,620]
for x,t in zip(xs,['事件监督','危险误放','全败误放','仅制动保留','仅推进保留','合计保留','上限']):
    label(x,52,95 if x<600 else 50,t,9.5,GRAY,True)
for i,name in enumerate(models):
    m=p['metrics'][name];g=p['groups'][name]
    y=75+25*i
    if i:rect(c,17,y-3,651,21,'#E9F5F1')
    vals=[('无  /  对照','有  /  实验')[i],f"{m['miss']} / {den['unsafe']}",f"{m['false_release']} / {den['none']}",
        *[f"{g[k]['retained']} / {g[k]['feasible']}" for k in ['brake','drive','all']],p['ceiling'][name]['upper']]
    for j,(x,v) in enumerate(zip(xs,vals)):
        label(x,y,90 if x<600 else 40,v,10.5,RUST if j in (1,2) and int(str(v).split()[0]) else colors[i],True)
rule(127)
label(20,138,395,'同一起点的最佳安全分与最高危险分之差',12,BLUE,True)
for j,name in enumerate(['对照','实验']):
    x=490+88*j
    dot(c,x,149,colors[j],2.4);label(x+10,140,60,name,9.5,colors[j],True)
gaps=[]
for i,yi in enumerate(p['truth'][192:]):
    s=[j for j,v in enumerate(yi) if v>=.05]
    if not s:continue
    typ=0 if max(s)<2 else 1 if min(s)>=2 else 2
    row=[]
    for model in models:
        z=p['models'][model]['predicted_segments'][i+192]
        row.append(100*(max(min(z[j]) for j in s)-p['ceiling'][model]['max_unsafe']))
    gaps.append((typ,*row))
gaps.sort()
assert len(gaps)==den['feasible']
for j,model in enumerate(models):
    assert sum(v[j+1]>0 for v in gaps)==p['ceiling'][model]['separated']
x0,x1=76,653;y0,y1=188,330
lo=math.floor(min([0.]+[min(r[1:]) for r in gaps])-.05)
hi=math.ceil(max([0.]+[max(r[1:]) for r in gaps])+.05)
fy=lambda x:y1-(x-lo)*(y1-y0)/(hi-lo)
step=(x1-x0)/len(gaps)
for v in range(lo,hi+1):
    if (hi-lo)>7 and v%2:continue
    label(19,fy(v)-7,45,f'{v:+d}' if v else '0',9,GRAY,False,2)
    line(c,x0,fy(v),x1,fy(v),GRAY if v==0 else LIGHT,1 if not v else .5,v==0)
label(19,163,51,'厘米',9,GRAY,False,2)
startx=x0
for j,t in enumerate(['仅制动','仅推进','两类均可']):
    count=sum(k==j for k,_,_ in gaps)
    if not count:continue
    w=count*step
    if j:line(c,startx,182,startx,333,LIGHT,.8,True)
    if w>=70:label(startx,163,w,f'{t}  {count} 个',9.5,INK,True,1)
    elif w>8:label(startx,163,w,'*',9.5,GRAY,True,1)
    startx+=w
for i,(_,before,after) in enumerate(gaps):
    x=x0+(i+.5)*step
    line(c,x-1.45,fy(before),x+1.45,fy(after),'#98AEB4',1.2)
    dot(c,x-1.45,fy(before),BLUE,2.25);dot(c,x+1.45,fy(after),TEAL,2.25)
suffix='   * 表示两类均可。' if any(k==2 for k,_,_ in gaps) else ''
label(20,341,644,'每列为一个可行起点。组内按对照分差排序，连线配对同一起点。'+suffix,9.5,INK)
rule(365)
label(20,373,646,'分差为该起点真实安全动作的最高评分减去全检验区危险动作的最高评分。正值说明两者可以分开。',9.5,GRAY)
label(20,393,646,'表中上限另要求原始评分至少 5 cm。分差和上限都使用检验真值，仅作事后解释，不参与独立校准。',9.5,GRAY)
label(20,413,646,'误放按危险分支或四臂全败起点统计，保留按可行起点统计。本图未测量闭环导航到达率。',9.5,GRAY)
file=D/'T977_BREACH.png'
assert not file.exists()
sf.write_to_png(str(file))

