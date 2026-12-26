"""Camera-ready plots from verified observations and labels, without model imports."""
from t962_manuscript import start,text,line,rect,arrow,dot,D,R,BLUE,TEAL,GRAY,RUST,INK,LIGHT,cairo,blocks,paint,M,W,H,B,color
import os,sys,json,struct,math
from pathlib import Path
assert os.sched_getaffinity(0)=={14}
P=R/'t968_report';raw=R/'t968_pair'
s=json.loads((P/'CHECK.json').read_text())
rows=s['rows'];den=s['denom'];pred=s['predicted_cm'];v=s['metrics']
MUSTARD='#AC6B11';LIGHTBLUE='#E8EEF4';PURPLE='#76558C'
def paired_grid():
    sf,c=start(508,222)
    text(c,0,0,260,'A   直接测得的最小净空',10.4,BLUE,True)
    text(c,232,0,276,'每列对应同一决策观测的两个方向',8.65,GRAY,False,2)
    def x(i):return 72+13.65*i
    for i in range(32):
        if i%4==0 or i==31:text(c,x(i)-7,18,24,str(96+i),7.7,GRAY,False,1)
        u,w=rows[2*i:2*i+2]
        flip={r['label']['category'] for r in [u,w]}=={'brake','drive'}
        if flip:line(c,x(i),31,x(i)+11.9,31,BLUE,1.6)
        for j,r in enumerate([u,w]):
            for a in range(4):
                col=TEAL if r['margin'][a]>=.05 else RUST if r['contact'][a] else '#DCA041'
                rect(c,x(i),35+12*a+54*j,12,10.5,col)
    for j,g in enumerate(['方向 a','方向 b']):
        text(c,0,50+54*j,35,g,8.3,BLUE,True)
        for k,t in enumerate(['制动 −','制动 +','推进 −','推进 +']):
            text(c,29,34+k*12+54*j,39,t,8,GRAY,False,2)
    for i,(xx,col,lab) in enumerate([(0,TEAL,'达到 5 cm'),(97,'#DCA041','未接触但不足 5 cm'),(237,RUST,'接触'),(308,BLUE,'上方横线标明相反驱动需求')]):
        if i==3:line(c,xx,152,xx+11,152,col,1.8)
        else:rect(c,xx,148,9,8,col)
        text(c,xx+15,145,172,lab,8.35,GRAY)
    line(c,0,165,508,165)
    text(c,0,171,190,'B   相反需求对的整对识别',10.3,BLUE,True)
    for j,(key,lab,col) in enumerate([('last','仅末包',GRAY),('history','历史',TEAL),('swapped','交换早期激光',PURPLE)]):
        x0=173*j;val=v[key]['pair_correct'];n=den['opposite']
        text(c,x0,193,104,lab,8.55,INK,True)
        text(c,x0+99,193,62,f'{val}/{n}' if n else '无翻转对',8.55,col,True,2)
        rect(c,x0,211,161,6,LIGHTBLUE)
        if n:rect(c,x0,211,161*val/n,6,col)
    sf.write_to_png(str(D/'T968_MATCHED.png'))

def calibration():
    sf,c=start(508,188)
    cats=[('miss',den['unsafe'],'低于 5 cm 的漏警',RUST),('false_alarm',den['safe'],'达标动作被拒绝',MUSTARD),('retained',den['feasible'],'可行起点保留',TEAL)]
    m=['last','last_cal','history','history_cal']
    for j,(name,n,title,col) in enumerate(cats):
        x=87+144*j
        text(c,x,1,129,title,9.6,BLUE,True,1)
        text(c,x,19,129,'分母 '+str(n)+(' 个起点' if j==2 else ' 个分支'),8,GRAY,False,1)
        for i,key in enumerate(m):
            y=43+30*i;u=v[key][name]
            rect(c,x,y+3,86,8,LIGHTBLUE)
            if n:rect(c,x,y+3,86*u/n,8,col)
            text(c,x+89,y-1,35,str(u),9.3,col,True,2)
            if j==0:text(c,0,y-2,83,['末包','末包校准后','历史','历史校准后'][i],9,INK,True)
    line(c,0,96,508,96)
    a=s['offset_cm']
    text(c,0,160,508,f"固定扣减量　末包 {a['last']:.2f} cm　　历史 {a['history']:.2f} cm　　按 32 个校准对中第 30 小的最大高估量确定",8.4,GRAY)
    sf.write_to_png(str(D/'T968_CALIBRATION.png'))

def example():
    # Fixed selection rule. Never used in fitting or ranking.
    choice=next((i for i in range(32) if {r['label']['category'] for r in rows[2*i:2*i+2]}=={'brake','drive'}),0)
    root=rows[choice*2]['key'][:4]
    sf,c=start(508,217)
    text(c,0,0,300,'实测案例   '+root+'   |   同一时刻的四种动作',10.15,BLUE,True)
    text(c,296,1,210,'车身与两名近处行人的最小净空',8.2,GRAY,False,2)
    for j in range(2):
        x0=27+257*j;idx=192+choice*2+j;r=rows[idx-192]
        label=dict(drive='仅推进达标',brake='仅制动达标',neither='四种均未达标',both='两种驱动均可')[r['label']['category']]
        text(c,x0,21,222,'方向 '+r['key'][-1]+'    '+label,9.65,BLUE,True)
        xx=lambda t:x0+(t-2)*211/4.4
        yy=lambda g:158-g*9.5
        for t in [2,3.8,5,6.4]:
            line(c,xx(t),yy(12),xx(t),yy(0),GRAY if t==3.8 else LIGHT,.6,t==3.8)
            text(c,xx(t)-15,161,30,str(t),7.8,GRAY,False,1)
        for g in [0,5,10]:
            line(c,xx(2),yy(g),xx(6.4),yy(g),RUST if g==5 else LIGHT,.65,g==5)
            text(c,x0-24,yy(g)-6,19,str(g),7.5,GRAY,False,2)
        for a,col in enumerate([BLUE,BLUE,TEAL,TEAL]):
            h=idx+256*a;file=raw/'measure'/f'slot{h%16}'/str(h//16)/'geometry.npy'
            b=file.read_bytes();off=10+int.from_bytes(b[8:10],'little')
            vals=[min(row[20:22])*100 for row in struct.iter_unpack('<30d',b[off:])]
            c.save();c.rectangle(x0,yy(12),211,114);c.clip()
            color(c,col);c.set_line_width(1.65 if a%2==0 else 1.15)
            if a%2:c.set_dash([4,2])
            for k in range(1000,len(vals)):
                px,py=xx(k/500),yy(max(0,vals[k]))
                if k==1000:c.move_to(px,py)
                else:c.line_to(px,py)
            c.stroke();c.restore()
            k=min(range(1000,len(vals)),key=vals.__getitem__)
            if vals[k]<=12:dot(c,xx(k/500),yy(max(0,vals[k])),col,2.1)
        text(c,x0,179,212,'时间 (s)　3.8 s 交还策略',8.1,GRAY,False,1)
    for j,(tag,col) in enumerate([('制动 −',BLUE),('制动 +',BLUE),('推进 −',TEAL),('推进 +',TEAL)]):
        x0=8+j*87;line(c,x0,206,x0+18,206,col,1.4,j%2==1)
        text(c,x0+24,199,58,tag,8.4,INK)
    text(c,348,199,160,'纵轴为净空 (cm)　红线为 5 cm',8.05,GRAY,False,2)
    sf.write_to_png(str(D/'T968_TRAJECTORY.png'))
    print('CASE',root)
if __name__=='__main__':
    paired_grid();calibration();example()
