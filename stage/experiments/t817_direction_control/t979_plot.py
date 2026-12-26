"""Render all held-out roots; sorting is fixed by root number, never by performance."""
import os,fcntl,json,math
from t979_tables import ARMS,NAMES
from t962_manuscript import start,line,text,rect,dot,BLUE,TEAL,RUST,INK,GRAY,LIGHT,R,D
assert os.sched_getaffinity(0)=={14}
def plot():
    d=json.loads((R/'t979_report/DETAIL.json').read_text())
    rows=d['rows'];roots=sorted(rows);assert roots==[f'H{i:02d}' for i in range(32)]
    arms=ARMS
    names=['A  初始','B  常规 / 回报','C  常规 / 安全','D  移位 / 回报','E  移位 / 安全']
    legend=[('G','安全到达',TEAL),('A','到达但净空不足','#A46A05'),('F','前侧碰撞',RUST),('R','后侧碰撞','#754A81'),('T','超时',GRAY),('X','越界',INK)]
    lookup={i:c for i,_,c in legend}
    sf,c=start(708,420)
    def lab(x,y,w,s,n=10,col=INK,bold=False,align=0):
        h=text(c,x,y,w,str(s),n,col,bold,align)
        assert h<1.9*n,(s,h)
    lab(20,10,480,'后方行人移位训练能提高安全到达率吗？',16,BLUE,True)
    lab(484,16,202,'T979   /   独立训练场 32 个起点',10,GRAY,True,2)
    line(c,20,44,688,44,LIGHT,.9)
    pos=lambda i:112+15.65*i
    lab(20,53,87,'起点编号 H',9,GRAY,True)
    lab(618,53,35,'到达',9,GRAY,True,1);lab(651,53,40,'安全',9,TEAL,True,1)
    for i,k in enumerate(roots):lab(pos(i),53,14.3,k[1:],7.7,GRAY,False,1)
    for a,arm in enumerate(arms):
        y=74+22*a
        lab(20,y+1,91,names[a],10,BLUE,True)
        codes=[rows[k]['arms'][arm]['code'] for k in roots]
        for i,g in enumerate(codes):
            rect(c,pos(i),y,14.25,18,lookup[g]);lab(pos(i),y+1.8,14.25,g,9,'#FFFFFF',True,1)
        count=d['metrics'][arm]
        assert codes.count('G')==count['clear'] and codes.count('G')+codes.count('A')==count['arrival']
        lab(618,y,35,count['arrival'],11,INK,True,1)
        lab(651,y,40,count['clear'],11,TEAL,True,1)
    for x,(key,title,tint) in zip([20,132,286,402,518,604],legend):
        rect(c,x,194,14.5,15,tint);lab(x,194.3,14.5,key,8.6,'#FFFFFF',True,1)
        lab(x+20,194,120,title,9.3,GRAY)
    line(c,20,222,688,222,LIGHT,.9)
    lab(20,231,360,'各起点的全程最低车身净空',12.2,BLUE,True)
    for x,j,shade in [(357,0,GRAY),(431,2,'#427BB8'),(523,3,'#95640B'),(615,4,TEAL)]:
        dot(c,x,241,shade,2.7);lab(x+7,231,87,names[j].replace('　',' '),9.3,shade,True)
    ceiling=max(10,math.ceil(max(t['minimum_cm'] for r in rows.values() for t in r['arms'].values())/5)*5)
    y=lambda gap:358-92*gap/ceiling
    lab(20,257,56,'厘米',9.3,GRAY)
    for value in range(0,ceiling+1,5):
        if value%10 and value!=5 and ceiling>25:continue
        lab(52,y(value)-7,47,value,8.8,RUST if value==5 else GRAY,False,2)
        line(c,106,y(value),620,y(value),RUST if value==5 else LIGHT,.9 if value==5 else .55,value==5)
    lab(626,y(5)-7,62,'5 cm 线',8.8,RUST,True)
    for i,k in enumerate(roots):
        for off,j,col in [(-5.1,0,GRAY),(-1.7,2,'#427BB8'),(1.7,3,'#95640B'),(5.1,4,TEAL)]:
            rec=rows[k]['arms'][arms[j]]
            dot(c,pos(i)+7+off,y(rec['minimum_cm']),col,1.6)
        lab(pos(i),365,14.3,k[1:],7.7,GRAY,False,1)
    lab(20,389,660,'每列对应同一起点。接触时净空记零。安全到达须进入目标圈，且全程采样净空至少 5 cm。',9.8,GRAY)
    target=D/'T979_MATCHED.png';assert not target.exists()
    sf.write_to_png(str(target))
    training(d,lookup)

def training(d,lookup):
    f=json.loads((R/'t979_policy/fit/RESULT.json').read_text())['labels']
    by={(r['key'],r['arm']):r for r in f};assert len(by)==96
    sf,c=start(708,370)
    def lab(x,y,w,s,n=10,col=INK,bold=False,align=0):
        h=text(c,x,y,w,str(s),n,col,bold,align)
        assert h<1.9*n,(s,h)
    lab(20,10,476,'同一探索噪声下，后侧风险如何变化？',16,BLUE,True)
    lab(490,16,196,'T979   /   训练区 8 个后紧起点',10,GRAY,True,2)
    line(c,20,44,688,44,LIGHT,.9)
    lab(20,53,670,'数字为该轨迹与后方行人的最低净空（厘米）。底色为全轨终局。白框标出后侧净空不足 5 厘米的轨迹。',10,INK)
    for x,name in [(20,'起点'),(70,'原始位置   F'),(350,'前移 15 厘米   P'),(618,'可用对比')]:
        lab(x,79,100,name,10,BLUE,True)
    for i in range(4):
        for x in (70,350):lab(x+65*i,96,62,'抽次 '+str(i+1),8.5,GRAY,True,1)
    lab(612,96,68,'F   →   P',8.5,GRAY,True,1)
    for j,i in enumerate([2,3,6,7,10,11,14,15]):
        y=115+j*23
        lab(20,y+1,35,f'{i:02d}',10,BLUE,True)
        solved=[]
        for x,pre,g in [(70,'F','ordinary'),(350,'P','paired')]:
            k=f'{pre}{i:02d}'
            rr=d['mechanism']['training'][g]['roots'][k]
            solved.append(rr['paired_solved'])
            for t in range(4):
                row=by[k,'draw'+str(t)];u=x+65*t;gap=row['gap'][1]*100
                assert gap==rr['rear_min_cm'][t]
                code='G' if row['clear'] else 'A' if row['goal'] else 'F' if row['contact']==0 else 'R' if row['contact']==1 else 'T' if row['outcome']=='timeout' else 'X'
                rect(c,u,y,62,20,lookup[code])
                if gap<5:
                    rect(c,u+1.4,y+1.4,59.2,17.2,'#FFFFFF')
                    rect(c,u+2.25,y+2.25,57.5,15.5,lookup[code])
                lab(u,y+2.2,62,f'{code}   {gap:.1f}',9.3,'#FFFFFF',True,1)
        lab(612,y+1,68,f'{solved[0]}   →   {solved[1]}',10,INK,True,1)
    for x,key,name in [(20,'G','安全到达'),(135,'A','到达但净空不足'),(294,'F','前侧碰撞'),(417,'R','后侧碰撞')]:
        rect(c,x,307,15,15,lookup[key]);lab(x,307,15,key,9,'#FFFFFF',True,1);lab(x+20,307,120,name,9.4,GRAY)
    lab(20,332,670,'可用对比计数只看训练实际相减的两对抽次（1 与 2、3 与 4）。一条后侧低于 5 厘米，另一条须安全到达。',9.6,GRAY)
    target=D/'T979_EXPOSURE.png';assert not target.exists()
    sf.write_to_png(str(target))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);plot()
