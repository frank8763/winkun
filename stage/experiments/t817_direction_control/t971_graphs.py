"""Plot the complete pair inventory and one deterministic example after audit."""
from t962_manuscript import D,R,start,text,line,rect,dot,color,BLUE,TEAL,GRAY,RUST,LIGHT,INK
import json,struct,os
assert os.sched_getaffinity(0)=={14}
def read(p):return json.loads(p.read_text())
r=read(R/'t971_report/CHECK.json')
cfg=read(D/'T971_RANK_AUTHORIZATION.json')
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
def trajectory():
    idx=next((i for i,p in enumerate(pairs) if i>=96 and p['opposite'] and p['during']),None)
    if idx is None:idx=next((i for i,p in enumerate(pairs) if i>=96 and p['opposite']),96)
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
            s,n=loc[256*arm+k];folder=R/'t971_rank/measure'/f'slot{s}'/str(n)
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
    lab(c,15,273,620,'检验区按编号取保持期和全窗均需相反驱动的首对，其次取全窗相反的首对。无相反时展示检验首对。',8.7,GRAY)
    save(sf,'T971_TRAJECTORY');print(pairs[idx])
if __name__=='__main__':trajectory()
