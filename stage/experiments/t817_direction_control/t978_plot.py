"""Render all held-out roots; sorting is fixed by root number, never by performance."""
import os,fcntl,json,math
from t962_manuscript import start,line,text,rect,dot,BLUE,TEAL,RUST,INK,GRAY,LIGHT,R,D
assert os.sched_getaffinity(0)=={14}
def plot():
    d=json.loads((R/'t978_report/DETAIL.json').read_text())
    rows=d['rows'];roots=sorted(rows);assert roots==[f'H{i:02d}' for i in range(32)]
    arms=['initial','reward','split','remaining']
    names=['A　初始策略','B　仅回报','C　整轨代价','D　剩余代价']
    legend=[('G','安全到达',TEAL),('A','到达但净空不足','#A46A05'),('F','前侧碰撞',RUST),('R','后侧碰撞','#754A81'),('T','超时',GRAY),('X','越界',INK)]
    lookup={i:c for i,_,c in legend}
    sf,c=start(708,397)
    def lab(x,y,w,s,n=10,col=INK,bold=False,align=0):
        h=text(c,x,y,w,str(s),n,col,bold,align)
        assert h<1.9*n,(s,h)
    lab(20,10,480,'实测安全代价如何影响闭环到达？',16,BLUE,True)
    lab(484,16,202,'T978   /   独立训练场 32 个起点',10,GRAY,True,2)
    line(c,20,44,688,44,LIGHT,.9)
    pos=lambda i:112+15.65*i
    lab(20,53,87,'起点编号 H',9,GRAY,True)
    lab(618,53,35,'到达',9,GRAY,True,1);lab(651,53,40,'安全',9,TEAL,True,1)
    for i,k in enumerate(roots):lab(pos(i),53,14.3,k[1:],7.7,GRAY,False,1)
    for a,arm in enumerate(arms):
        y=74+23*a
        lab(20,y+1,91,names[a],10,BLUE,True)
        codes=[rows[k]['arms'][arm]['code'] for k in roots]
        for i,g in enumerate(codes):
            rect(c,pos(i),y,14.25,18,lookup[g]);lab(pos(i),y+1.8,14.25,g,9,'#FFFFFF',True,1)
        count=d['metrics'][arm]
        assert codes.count('G')==count['clear'] and codes.count('G')+codes.count('A')==count['arrival']
        lab(618,y,35,count['arrival'],11,INK,True,1)
        lab(651,y,40,count['clear'],11,TEAL,True,1)
    for x,(key,title,tint) in zip([20,132,286,402,518,604],legend):
        rect(c,x,175,14.5,15,tint);lab(x,175.3,14.5,key,8.6,'#FFFFFF',True,1)
        lab(x+20,175,120,title,9.3,GRAY)
    line(c,20,202,688,202,LIGHT,.9)
    lab(20,211,420,'各起点的全程最低车身净空',12.2,BLUE,True)
    for x,j,shade in [(401,0,GRAY),(494,2,'#427BB8'),(593,3,TEAL)]:
        dot(c,x,221,shade,2.7);lab(x+7,211,92,names[j].replace('　',' '),9.3,shade,True)
    ceiling=max(10,math.ceil(max(t['minimum_cm'] for r in rows.values() for t in r['arms'].values())/5)*5)
    y=lambda gap:338-92*gap/ceiling
    lab(20,237,56,'厘米',9.3,GRAY)
    for value in range(0,ceiling+1,5):
        if value%10 and value!=5 and ceiling>25:continue
        lab(52,y(value)-7,47,value,8.8,RUST if value==5 else GRAY,False,2)
        line(c,106,y(value),620,y(value),RUST if value==5 else LIGHT,.9 if value==5 else .55,value==5)
    lab(626,y(5)-7,62,'5 cm 线',8.8,RUST,True)
    for i,k in enumerate(roots):
        for off,j,col in [(-3.3,0,GRAY),(0,2,'#427BB8'),(3.3,3,TEAL)]:
            rec=rows[k]['arms'][arms[j]]
            dot(c,pos(i)+7+off,y(rec['minimum_cm']),col,1.9)
        lab(pos(i),345,14.3,k[1:],7.7,GRAY,False,1)
    lab(20,369,660,'每列对应同一起点。接触时净空记零。安全到达须进入目标圈，且全程采样净空至少 5 cm。',9.8,GRAY)
    target=D/'T978_MATCHED.png';assert not target.exists()
    sf.write_to_png(str(target))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);plot()
