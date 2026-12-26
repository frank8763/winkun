"""Plot the complete pair inventory and one deterministic example after audit."""
from t962_manuscript import D,R,start,text,line,rect,dot,color,BLUE,TEAL,GRAY,RUST,LIGHT,INK
import json,struct,os
assert os.sched_getaffinity(0)=={14}
def read(p):return json.loads(p.read_text())
r=read(R/'t972_finite/BREAKDOWN.json')
cfg=read(D/'T971_RANK_AUTHORIZATION.json')

loc={j:(slot,i) for slot,a in enumerate(cfg['slots']) for i,j in enumerate(a)}
names=['制动 −','制动 +','推进 −','推进 +']
gold='#A56913';purple='#704C8F'
palette={'drive':TEAL,'brake':'#355F99','both':purple,'neither':'#D9DFE3'}
title={'drive':'仅推进','brake':'仅制动','both':'均可行','neither':'均不达标'}
def lab(c,x,y,w,s,n=10,shade=INK,bold=False,align=0):
    h=text(c,x,y,w,str(s),n,shade,bold,align)
    assert h<1.9*n,(s,h,n)
def save(sf,name):
    f=D/(name+'.png');assert not f.exists();sf.write_to_png(str(f))
def results():
    prediction=read(R/'t972_finite/review/RESULT.json')
    report=r
    if not prediction['fits']:return
    sf,c=start(650,385)
    g=prediction['groups'];metrics=prediction['metrics'];h=report['heads'];denom=prediction['denom']
    styles=[('ordered_mse','三包回归','#476889'),('ordered_rank','三包加排序',TEAL),
         ('minimum_mse','无序回归','#476889'),('minimum_rank','无序加排序',TEAL)]
    lab(c,15,10,404,'排序能否多保留一个安全选项？',15,BLUE,True)
    lab(c,400,14,235,'封闭检验   /   32 个几何对，64 个方向起点',9.5,GRAY,False,2)
    line(c,15,40,634,40)
    lab(c,15,50,615,'A    统一扣减后的保留数和固定排序的零漏放上限',11,BLUE,True)
    x0=111;dx=291/denom['feasible']
    for x,caption in [(408,'保留'),(462,'上限'),(513,'危险误放'),(581,'接触误放')]:
        lab(c,x,71,53,caption,8.7,GRAY,True,1)
    for i,(key,caption,shade) in enumerate(styles):
        y=93+20*i;n=metrics[key]['retained'];upper=h[key]['test']['upper']
        lab(c,15,y-3,92,caption,9.65,BLUE,i==1)
        rect(c,x0,y,291,9,'#E6EDEE')
        if n:rect(c,x0,y,n*dx,9,shade)
        line(c,x0+dx*upper,y-2,x0+dx*upper,y+11,gold,2.0)
        for x,value in [(408,f"{n}/{denom['feasible']}"),(462,str(upper)),(513,f"{metrics[key]['miss']}/{denom['unsafe']}"),(581,f"{metrics[key]['contact_miss']}/{denom['contacts']}")]:
            lab(c,x,y-3,53,value,9.25,shade if x==408 else BLUE,True,1)
    lab(c,15,174,620,'金线根据检验真值计算，仅用于定位误拒。条形为固定校准后仍有至少一条达标分支获放的起点数。',8.95,GRAY)
    line(c,15,195,634,195)
    lab(c,15,205,302,'B    三包输入下各类可行起点的保留',10.8,BLUE,True)
    for i,(k,title_) in enumerate([('brake','仅制动'),('drive','仅推进'),('flank','车侧'),('cross_front','前横穿'),('cross_back','后横穿')]):
        y=233+21.2*i
        lab(c,15,y-1,57,title_,9.25,BLUE,False)
        for j,(tag,_,shade) in enumerate(styles[:2]):
            val=g[tag][k];n=val['retained'];den=val['feasible']
            rect(c,75,y+j*6,164,4.5,'#EBEFF1')
            if n:rect(c,75,y+j*6,164*n/den,4.5,shade)
            lab(c,243+j*41,y-2,40,f'{n}/{den}' if den else '—',8.85,shade,True,2)
    line(c,337,207,337,339)
    lab(c,353,205,282,'C    32 对逐对保留变化',10.8,BLUE,True)
    for k,(layout,label_) in enumerate([('flank','车侧'),('cross_front','前横穿'),('cross_back','后横穿')]):
        row=[v for v in report['pairs'] if v['layout']==layout];y=231+26*k
        lab(c,353,y,51,label_,9.2,BLUE)
        for i,v in enumerate(row):
            x=406+i*14.3;d=v['rank']-v['mse']
            shade=TEAL if d>0 else RUST if d<0 else '#E0E8EB'
            rect(c,x,y,13,16,shade)
            lab(c,x,y+1,13,str(d) if d<=0 else '+'+str(d),8.3,'#FFFFFF' if d else GRAY,True,1)
    lab(c,353,311,281,'每格为加排序后净增的起点数，按组内编号排序。',8.55,GRAY)
    lab(c,353,327,280,f"逐起点新增 {len(report['added'])} 个，失去 {len(report['lost'])} 个。",9.3,BLUE,True)
    line(c,15,350,634,350)
    lab(c,15,360,619,'蓝色为回归，绿色为加排序。安全指完整窗口无接触且净空不低于 5 cm。固定干预结果不能解释为闭环导航成功率。',8.7,GRAY)
    save(sf,'T972_RETENTION')
if __name__=='__main__':results()
