"""T969 figures. Only after the raw receipt and independent review are complete."""
from t962_manuscript import start,text,line,rect,dot,D,R,BLUE,TEAL,GRAY,RUST,INK,LIGHT,color
import os,json,math,struct
assert os.sched_getaffinity(0)=={14}
raw=R/'t969_scale'
def read(p):return json.loads(p.read_text())
r=read(R/'t969_report/CHECK.json')
pr=read(raw/'review/RESULT.json')
auth=read(D/'T969_SCALE_AUTHORIZATION.json')
by_job={j:(s,i) for s,a in enumerate(auth['slots']) for i,j in enumerate(a)}
assert len(by_job)==1024
cols=[GRAY,'#365C98',TEAL]
tags=['raw','fixed','adaptive']
modes=['未经扣减','统一扣减','条件扣减']
gold='#9A6512'
def lab(c,x,y,w,s,n=10,shade=INK,bold=False,align=0):
    high=text(c,x,y,w,str(s),n,shade,bold,align)
    assert high<1.9*n,(s,high,n)
def save(sf,name):
    p=D/(name+'.png');assert not p.exists()
    sf.write_to_png(str(p))
def overview():
    sf,c=start(630,402)
    lab(c,17,10,380,'安全余量会拒绝哪些可行动作？',15.4,BLUE,True)
    lab(c,393,16,219,'训练场留出  ·  32 对  /  64 个方向起点',9.4,GRAY,False,2)
    line(c,17,40,612,40)
    lab(c,17,49,295,'A    保留下来的可行起点',11.5,BLUE,True)
    for i in range(3):
        x=337+96*i;rect(c,x,54,9,8,cols[i]);lab(c,x+14,50,76,modes[i],9,cols[i],True)
    for j,(tag,title) in enumerate([('all','全部可行'),('brake','仅制动可行'),('drive','仅推进可行'),('flank','车侧斜行'),('cross_front','前方横穿'),('cross_back','后方横穿')]):
        x=17+202*(j%3);y=76+84*(j//3)
        lab(c,x,y,145,title,9.6,INK,True)
        for i,method in enumerate(tags):
            a=r['groups'][method][tag];n=a['feasible'];v=a['retained'];yy=y+21+i*15
            rect(c,x,yy,134,8,'#E7EDF1')
            if v:rect(c,x,yy,134*v/n,8,cols[i])
            lab(c,x+137,yy-3,51,f'{v}/{n}' if n else '无可行',8.95,cols[i],True,2)
        if j<3:
            goal=.80 if j==0 else .75
            line(c,x+goal*134,y+17,x+goal*134,y+63,gold,.95,True)
    lab(c,17,231,590,'虚线标记保留要求。总保留率至少 80%，仅制动和仅推进各至少 75%。第二行按布局另分组。',8.8,GRAY)
    line(c,17,251,612,251)
    lab(c,17,259,335,'B    错误放行与整对覆盖',11.5,BLUE,True)
    den=r['denom']
    for i,head in enumerate(['不足 5 cm 漏警','其中接触漏警','全败起点误放','八臂同时覆盖']):
        x=133+119*i
        lab(c,x,281,116,head,9.45,BLUE,True,1)
    for j,tag in enumerate(tags):
        y=302+20*j;metrics=r['metrics'][tag]
        lab(c,17,y,110,modes[j],9.8,cols[j],True)
        for i,(key,n) in enumerate([('miss',den['unsafe']),('contact_miss',den['contacts']),('false_release',den['none']),('coverage',32)]):
            v=metrics[key]
            lab(c,133+119*i,y,116,f'{v}/{n}',10,RUST if i!=3 and v else INK,True,1)
    line(c,17,368,612,368)
    lab(c,17,377,593,'每个起点含四个干预。只要同一分支在实测和预测中均达到 5 cm，就记作保留。保留率不能当作导航成功率。',8.75,GRAY)
    save(sf,'T969_RETENTION')
def margins():
    sf,c=start(630,315)
    lab(c,17,9,420,'每个起点的达标余量与校准损失',14.5,BLUE,True)
    lab(c,418,15,193,'实测可行的动作  ·  单位 cm',9,GRAY,False,2)
    line(c,17,38,612,38)
    cases=r['cases']
    for i,(tag,title) in enumerate([('brake','仅制动可行'),('drive','仅推进可行')]):
        rows=[(j,w) for j,w in enumerate(cases) if w['demand']==tag]
        x0=54+304*i
        lab(c,x0,48,245,f'{title}   {len(rows)} 个起点',10.7,BLUE,True)
        traces=[]
        for j,w in rows:
            mask=[h for h,g in enumerate(w['measured_cm']) if g>=5]
            traces.append([max(pr['details'][t]['pred'][j][a] for a in mask)*100-5 for t in tags])
        if not traces:continue
        limit=max(1.,max(abs(x) for row in traces for x in row))
        unit=max(.5,math.ceil(2*limit/2)/2)
        def yy(t):return 154-t*39/unit
        for g in [-2,-1,0,1,2]:
            y=yy(g*unit);line(c,x0,y,x0+245,y,RUST if g==0 else LIGHT,.85 if g==0 else .5)
            lab(c,x0-37,y-6,32,f'{g*unit:g}',8.5,RUST if not g else GRAY,False,2)
        for j,tr in enumerate(traces):
            x=x0+(j+.5)*245/len(rows)
            line(c,x,yy(max(tr)),x,yy(min(tr)),LIGHT,1.1)
            for k in range(3):dot(c,x+(k-1)*1.8,yy(tr[k]),cols[k],1.95)
        lab(c,x0,237,245,'按检验编号排列，各列为一个起点',8.45,GRAY,False,1)
    for i in range(3):
        x=17+115*i;dot(c,x+4,269,cols[i],3)
        lab(c,x+13,262,100,modes[i],9.2,cols[i],True)
    lab(c,350,262,260,'红线以上（含线）仍有真实达标动作被保留',9.1,RUST,True,2)
    lab(c,17,288,595,'纵轴为真实达标动作中最高的预测净空减去 5 cm。原始点已在线下时，任何非负扣减均不能挽回该起点。',8.8,GRAY)
    save(sf,'T969_MARGINS')
def example():
    rows=r['cases']
    pairs=[i for i in range(0,64,2) if {w['demand'] for w in rows[i:i+2]}=={'drive','brake'}]
    ix=pairs[0] if pairs else 0
    sf,c=start(630,273)
    lab(c,17,8,427,'同一当拍观测下，改变干预会怎样？',14.4,BLUE,True)
    lab(c,454,13,158,'检验对  '+rows[ix]['key'][:4],10,GRAY,True,2)
    line(c,17,36,612,36)
    for col in range(2):
        i=ix+col;w=rows[i];x0=50+304*col
        title=dict(drive='仅推进达标',brake='仅制动达标',both='两种驱动均可',neither='四臂均不达标')[w['demand']]
        lab(c,x0,43,241,w['key']+'   '+title,10.8,BLUE,True)
        def X(t):return x0+(t-2)*244/4.4
        def Y(v):return 185-9.8*v
        for t in [2,3,3.8,5,6.4]:
            line(c,X(t),Y(12),X(t),185,GRAY if t==3.8 else LIGHT,.65,t==3.8)
            lab(c,X(t)-15,190,30,f'{t:g}',8.5,GRAY,False,1)
        for g in [0,5,10]:
            line(c,x0,Y(g),x0+244,Y(g),RUST if g==5 else LIGHT,.85 if g==5 else .65)
            lab(c,x0-28,Y(g)-6,22,str(g),8.4,GRAY,False,2)
        for a,shade in enumerate([BLUE,BLUE,TEAL,TEAL]):
            sl,k=by_job[192+i+256*a]
            folder=raw/'measure'/f'slot{sl}'/str(k)
            row=read(folder/'DONE.json')
            assert row['key']==w['key'] and row['arm']==list(auth['actions'])[a]
            buf=(folder/'geometry.npy').read_bytes();begin=10+int.from_bytes(buf[8:10],'little')
            gaps=[max(0,min(row[20:22])*100) for row in struct.iter_unpack('<30d',buf[begin:])]
            assert len(gaps)==row['steps']+1
            c.save();c.rectangle(x0,Y(12),244,118);c.clip();color(c,shade);c.set_line_width(1.6 if a%2==0 else 1.15)
            if a%2:c.set_dash([4,2])
            for j in range(1000,len(gaps)):
                xx,yy=X(j*.002),Y(gaps[j])
                if j==1000:c.move_to(xx,yy)
                else:c.line_to(xx,yy)
            c.stroke();c.restore()
            j=min(range(1000,len(gaps)),key=gaps.__getitem__)
            if gaps[j]<=12:dot(c,X(j*.002),Y(gaps[j]),shade,2)
        lab(c,x0,208,244,'时间 (s)   ·   3.8 s 交还冻结策略',8.45,GRAY,False,1)
    for a,title in enumerate(['制动 −','制动 +','推进 −','推进 +']):
        xx=17+a*100;shade=BLUE if a<2 else TEAL
        line(c,xx,236,xx+20,236,shade,1.6,a%2==1);lab(c,xx+27,229,60,title,9,shade,True)
    lab(c,400,229,211,'纵轴为实测净空 (cm)，红线为 5 cm',8.8,GRAY,False,2)
    lab(c,17,250,590,'按编号取首个真实相反需求对。曲线从干预时刻开始，实点标出最小净空。两条近乎重合的线可能相互遮盖。',8.6,GRAY)
    save(sf,'T969_TRAJECTORY')
    print('case',rows[ix]['key'])
if __name__=='__main__':
    overview();margins();example()

