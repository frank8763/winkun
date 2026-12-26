"""Render all held-out roots; sorting is fixed by root number, never by performance."""
import os,fcntl,json,math
from t962_manuscript import start,line,text,rect,dot,BLUE,TEAL,RUST,INK,GRAY,LIGHT,R,D
assert os.sched_getaffinity(0)=={14}
def plot():
    d=json.loads((R/'t982_report/DETAIL.json').read_text())
    rows=d['rows'];roots=sorted(rows);assert roots==[f'V{i:02d}' for i in range(32)]
    arms=['frozen','reward','measured','centered']
    names=['A　冻结策略','B　仅回报','C　实测代价','D　约束偏移']
    legend=[('G','安全到达',TEAL),('A','到达但净空不足','#A46A05'),('F','前侧碰撞',RUST),('R','后侧碰撞','#754A81'),('T','超时',GRAY),('X','越界',INK)]
    lookup={i:c for i,_,c in legend}
    sf,c=start(708,397)
    def lab(x,y,w,s,n=10,col=INK,bold=False,align=0):
        h=text(c,x,y,w,str(s),n,col,bold,align)
        assert h<1.9*n,(s,h)
    lab(20,10,456,'限制安全更新的平均偏移，车能更安全地到达吗？',15,BLUE,True)
    lab(484,16,202,'T982   /   独立训练场 32 个起点',10,GRAY,True,2)
    line(c,20,44,688,44,LIGHT,.9)
    pos=lambda i:112+15.65*i
    lab(20,53,87,'起点编号 V',9,GRAY,True)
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
    target=D/'T982_MATCHED.png';assert not target.exists()
    sf.write_to_png(str(target))
    overview(d)

def overview(d):
    a=json.loads((R/'t980_local/audit/RESULT.json').read_text())['analysis']
    b=json.loads((R/'t981_contrast/audit/RESULT.json').read_text())['metrics']
    sf,c=start(738,338)
    def label(x,y,w,s,n=10,col=INK,bold=False,align=0):
        h=text(c,x,y,w,str(s),n,col,bold,align)
        assert h<1.9*n,(s,h)
    label(18,10,690,'从一拍动作到整车闭环，安全收益出现在哪一步？',16,BLUE,True)
    line(c,18,45,720,45)
    for j,(title,sub) in enumerate([('01　单拍能改变结果吗？','按起点配对，每层 48 对'),('02　预测能稳定梯度吗？','整网梯度离差，越低越好'),('03　安全到达能提高吗？','同一批新起点，每组 32 条')]):
        x=18+j*240
        if j:line(c,x-12,60,x-12,281)
        label(x,59,228,title,12,BLUE,True);label(x,83,223,sub,9.5,GRAY)
    for j,side in enumerate(['front','rear']):
        x=18;y=120+65*j;r=a['totals'][side]
        label(x,y,102,'前方更紧' if j==0 else '后方更紧',10,BLUE,True)
        label(x+105,y,104,str(r['switches'])+' / 48 对',10.4,TEAL,True,2)
        for k in range(48):
            rect(c,x+8.8*(k%24),y+22+9*(k//24),7.1,7.1,TEAL if k<r['switches'] else LIGHT)
    label(18,248,217,'深色表示安全到达结果不同。',9,GRAY)
    label(18,264,222,'每对只有一拍动作受干预。',9,GRAY)
    for j,(name,tag) in enumerate([('zero','直接实测'),('pooled','仅动作'),('current','当前帧'),('history','六帧历史')]):
        x=258;y=116+31*j;v=b[name]['energy']
        label(x,y,62,tag,9.5,INK,True)
        rect(c,x+62,y+3,115*v/3.2,10,TEAL if j==0 else RUST if j==3 else '#839BAB')
        label(x+175,y-1,40,f'{v:.3f}',9.4,BLUE,True,2)
    label(258,248,215,'六帧预测使梯度离差上升。',9,GRAY)
    label(258,264,215,'后续训练只用实测动作后果。',9,GRAY)
    for j,(arm,name) in enumerate(zip(['frozen','reward','measured','centered'],['冻结策略','仅回报','实测代价','约束偏移'])):
        x=498;y=116+31*j;v=d['metrics'][arm]
        label(x,y,62,name,9.5,INK,True)
        rect(c,x+60,y+3,131*v['arrival']/32,10,'#BCD1DC')
        rect(c,x+60,y+3,131*v['clear']/32,10,TEAL)
        label(x+177,y-1,43,f"{v['clear']}/{v['arrival']}",9.4,BLUE,True,2)
    label(498,248,222,'绿色为安全到达，浅色为其余到达。',9,GRAY)
    label(498,264,222,'右侧数字为安全到达数 / 到达数。',9,GRAY)
    line(c,18,292,720,292)
    label(18,303,707,'T980–T982　训练专用。安全到达要求全程最低车身净空至少 5 厘米。各阶段使用不同统计单位，不跨图比较成功率。',9.5,GRAY)
    target=D/'T982_OVERVIEW.png';assert not target.exists()
    sf.write_to_png(str(target))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);plot()
