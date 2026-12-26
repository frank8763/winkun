"""Plot the complete pair inventory and one deterministic example after audit."""
from t962_manuscript import D,R,start,text,line,rect,dot,color,BLUE,TEAL,GRAY,RUST,LIGHT,INK
import json,struct,os
assert os.sched_getaffinity(0)=={14}
def read(p):return json.loads(p.read_text())
r=read(R/'t970_report/CHECK.json')
cfg=read(D/'T970_EARLY_AUTHORIZATION.json')
rows=r['rows'];pairs=r['pairs'];allg=r['groups']['all']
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
def grid():
    sf,c=start(650,330)
    lab(c,15,11,405,'提前干预后，同一当拍观测需要哪种驱动？',14.8,BLUE,True)
    lab(c,427,15,207,'训练场全窗审核   /   64 个几何对',9.7,GRAY,False,2)
    line(c,15,41,634,41)
    lab(c,15,51,535,'A    每列为一个几何对，行人运动方向相反。两行均按从重置到窗口结束的净空判断。',10.25,BLUE,True)
    x0=67
    for start_idx,typ,count,caption in [(0,'flank',32,'车侧斜行'),(32,'cross_front',16,'前方横穿'),(48,'cross_back',16,'后方横穿')]:
        items=[(i,p) for i,p in enumerate(pairs) if p['layout']==typ];assert len(items)==count
        x=x0+start_idx*8.85
        lab(c,x,76,count*8.85-5,caption+'  '+str(count)+' 对',9.15,GRAY,True,1)
        for k,(idx,p) in enumerate(items):
            xx=x+8.85*k
            for side in (0,1):
                rect(c,xx,100+20*side,7.35,17,palette[rows[idx*2+side]['category']])
            if p['opposite']:line(c,xx,95,xx+7.35,95,gold,2.1)
    for j in [0,1]:lab(c,15,101+j*20,45,'方向 '+('a' if not j else 'b'),9.2,BLUE,True)
    for j,tag in enumerate(['brake','drive','both','neither']):
        xx=16+95*j;rect(c,xx,153,10,9,palette[tag]);lab(c,xx+15,150,75,title[tag],9.1)
    line(c,441,157,458,157,gold,2.15);lab(c,464,149,166,'上方短线标记驱动需求相反',9.1)
    line(c,15,179,634,179)
    lab(c,15,189,292,'B    各布局的相反需求对',11,BLUE,True)
    lab(c,350,189,282,'C    128 个方向起点的全窗结果',11,BLUE,True)
    for i,(tag,caption) in enumerate([('flank','车侧斜行'),('cross_front','前方横穿'),('cross_back','后方横穿'),('all','全部')]):
        a=r['groups'][tag];v=a['opposite'];n=a['pairs'];y=214+20*i
        lab(c,15,y,62,caption,9.15,INK,i==3);rect(c,83,y+4,165,8,'#E9EEF0')
        if v:rect(c,83,y+4,165*v/n,8,gold)
        lab(c,250,y-1,52,f'{v}/{n}',9.5,BLUE,True,2)
    for i,tag in enumerate(['drive','brake','both','neither']):
        y=214+20*i;v=allg[tag]
        lab(c,350,y,67,title[tag],9.15,INK,True)
        rect(c,418,y+4,165,8,'#E9EEF0')
        if v:rect(c,418,y+4,165*v/128,8,palette[tag])
        lab(c,583,y-1,49,str(v),9.6,BLUE,True,2)
    line(c,15,299,634,299)
    lab(c,15,307,620,'每种驱动有两个转向，只要其中一个完整走满 4.8 秒且全程净空至少 5 cm，就记为该驱动可行。该实验不评价导航成功率。',8.7,GRAY)
    save(sf,'T970_PAIRS')
def trajectory():
    idx=next((i for i,p in enumerate(pairs) if p['opposite'] and p['during']),None)
    if idx is None:idx=next((i for i,p in enumerate(pairs) if p['opposite']),0)
    sf,c=start(650,295)
    lab(c,15,9,420,'从重置开始看安全净空',15,BLUE,True)
    lab(c,435,15,198,'同一几何对   /   '+pairs[idx]['pair'],9.9,GRAY,True,2)
    line(c,15,39,634,39)
    for col in (0,1):
        k=idx*2+col;w=rows[k]
        x0=45+321*col
        lab(c,x0,47,264,w['key']+'    '+title[w['category']]+'    ·    前缀最小 '+f"{w['prefix_m']*100:.2f} cm",9.7,BLUE,True)
        X=lambda t:x0+t*265/4.8
        Y=lambda g:197-8.1*g
        rect(c,x0,Y(15),X(.4)-x0,197-Y(15),'#EAF0F3')
        for j in [0,.4,1.2,2.2,3,4,4.8]:
            line(c,X(j),Y(15),X(j),197,GRAY if j in [.4,2.2] else LIGHT,.6,j in [.4,2.2])
            lab(c,X(j)-12,201,24,f'{j:g}',8.3,GRAY,False,1)
        for j in [0,5,10,15]:
            line(c,x0,Y(j),x0+265,Y(j),RUST if j==5 else LIGHT,.9 if j==5 else .5)
            lab(c,x0-25,Y(j)-6,20,str(j),8.4,GRAY,False,2)
        for arm in range(4):
            s,n=loc[128*arm+k];folder=R/'t970_early/measure'/f'slot{s}'/str(n)
            assert read(folder/'DONE.json')['key']==w['key']
            buf=(folder/'geometry.npy').read_bytes();off=10+int.from_bytes(buf[8:10],'little')
            z=[100*min(v[20:23]) for v in struct.iter_unpack('<30d',buf[off:])]
            assert min(z)==100*w['min_m'][arm]
            shade=['#355F99','#355F99',TEAL,TEAL][arm]
            c.save();c.rectangle(x0,Y(15),265,197-Y(15));c.clip()
            color(c,shade);c.set_line_width(1.8 if not arm%2 else 1.2)
            if arm%2:c.set_dash([4,2])
            for j,v in enumerate(z):
                pt=(X(j*.002),Y(max(0,v)))
                if j==0:c.move_to(*pt)
                else:c.line_to(*pt)
            c.stroke();c.restore()
            lo=z.index(min(z))
            if z[lo]<=15:dot(c,X(lo*.002),Y(max(0,z[lo])),shade,1.9)
    for j,caption in enumerate(names):
        x=16+85*j;shade='#355F99' if j<2 else TEAL
        line(c,x,233,x+16,233,shade,1.55,j%2==1);lab(c,x+21,226,60,caption,9.15,shade,True)
    lab(c,356,226,278,'横轴时间 (s)　纵轴净空 (cm)　红线为 5 cm',9.1,GRAY,False,2)
    line(c,15,248,634,248)
    lab(c,15,255,620,'灰区为共同动作前缀。0.4 s 开始固定干预，2.2 s 交还冻结策略。实点标出最低净空，接触后不补齐轨迹。',8.75,INK)
    lab(c,15,273,620,'依编号优先展示保持期和全窗均需相反驱动的首对，其次取全窗相反的首对。若没有相反需求，则展示首对。',8.7,GRAY)
    save(sf,'T970_TRAJECTORY');print(pairs[idx])
if __name__=='__main__':grid();trajectory()
