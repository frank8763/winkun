"""Plot the complete pair inventory and one deterministic example after audit."""
from t962_manuscript import D,R,start,text,line,rect,dot,color,BLUE,TEAL,GRAY,RUST,LIGHT,INK
import json,struct,os
assert os.sched_getaffinity(0)=={14}
def read(p):return json.loads(p.read_text())
r=read(R/'t973_report/CHECK.json')
cfg=read(D/'T973_MOTION_AUTHORIZATION.json')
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
    idx=next((i for i,p in enumerate(pairs) if i>=32 and p['opposite'] and p['during']),None)
    if idx is None:idx=next((i for i,p in enumerate(pairs) if i>=32 and p['opposite']),32)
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
            s,n=loc[128*arm+k];folder=R/'t973_motion/measure'/f'slot{s}'/str(n)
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
    save(sf,'T973_TRAJECTORY');print(pairs[idx])
def panel():
    p=read(R/'t973_motion/review/RESULT.json')
    if not p['fits']:return
    sf,c=start(650,353)
    g=p['groups'];m=p['metrics'];d=p['denom']
    lab(c,15,11,408,'同束距离变化能否改善安全判断？',15,BLUE,True)
    lab(c,426,15,208,'新检验区   /   32 对，256 个分支',9.5,GRAY,False,2)
    line(c,15,40,634,40)
    lab(c,15,50,618,'A    同一批几何下的可行起点保留',11,BLUE,True)
    for j,(caption,shade) in enumerate([('校准前','#8CA7BE'),('独立校准后',TEAL)]):
        x=203+95*j;rect(c,x,55,11,7,shade);lab(c,x+15,50,73,caption,8.7,GRAY)
    line(c,405,53,405,63,gold,2);lab(c,412,50,210,'固定分数零误放上限，事后计算',8.7,GRAY)
    for x,caption in [(377,'保留'),(435,'上限'),(498,'原误放'),(562,'校准后误放')]:
        lab(c,x,73,69,caption,9,GRAY,True,1)
    styles=[('base','原三包排序'),('motion','加入有序差值'),('sorted','加入无序差值')]
    for i,(tag,caption) in enumerate(styles):
        y=95+29*i;n=m[tag]['retained'];u=p['ceiling'][tag]['upper'];z=m[tag+'_raw']['retained']
        lab(c,15,y,98,caption,9.5,BLUE,True)
        dx=255/d['feasible']
        for j,(v,shade) in enumerate([(z,'#8CA7BE'),(n,TEAL)]):
            rect(c,113,y+j*8,255,6,'#E9EFF2')
            if v:rect(c,113,y+j*8,v*dx,6,shade)
        line(c,113+u*dx,y-2,113+u*dx,y+16,gold,2)
        for x,value in [(377,f"{z} → {n}"),(435,str(u)),(498,f"{m[tag+'_raw']['miss']}/{d['unsafe']}"),(562,f"{m[tag]['miss']}/{d['unsafe']}")]:
            lab(c,x,y,69,value,9.4,BLUE,True,1)
    line(c,15,180,634,180)
    lab(c,15,191,615,'B    分组保留数与相反需求整对判对数',11,BLUE,True)
    for i,cap in enumerate(['仅制动','仅推进','车侧','前横穿','后横穿','整对判对']):
        lab(c,114+i*87,215,82,cap,9,GRAY,True,1)
    for j,(key,caption) in enumerate(styles):
        y=235+20*j;lab(c,15,y,98,caption,9.2,TEAL if j==1 else BLUE,True)
        for i,tag in enumerate(['brake','drive','flank','cross_front','cross_back']):
            a=g[key][tag];lab(c,114+i*87,y,82,f"{a['retained']}/{a['feasible']}" if a['feasible'] else '—',9.4,TEAL if j==1 else INK,True,1)
        lab(c,549,y,82,f"{m[key]['pair_correct']}/{d['opposite']}",9.4,TEAL if j==1 else INK,True,1)
    line(c,15,302,634,302)
    lab(c,15,311,620,'分组保留要求至少一条真实达标分支通过扣减。整对判对只看两种驱动的相对分数。两项都不代表导航成功率。',8.7,GRAY)
    lab(c,15,328,620,'两种新增通道共享原三包输入。无序组仅将新增的同束两项差值排序，原三包仍有先后。误放按危险分支计。',8.7,GRAY)
    save(sf,'T973_MOTION')
if __name__=='__main__':trajectory();panel()

