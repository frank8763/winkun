"""Training-only exposure figure. Include every root, in original order within layout."""
import os,fcntl,json,math
from t962_manuscript import start,line,text,rect,dot,BLUE,TEAL,RUST,INK,GRAY,LIGHT,R,D
def plot():
    d=json.loads((R/'t983_report/DETAIL.json').read_text())
    sf,c=start(750,393)
    def lab(x,y,w,s,n=10,col=INK,bold=False,align=0):
        h=text(c,x,y,w,str(s),n,col,bold,align)
        assert h<1.9*n,(s,h)
    lab(21,11,680,'按车载距离接近趋势采样，哪些冲突会被遗漏？',16,BLUE,True)
    lab(624,17,104,'T983   /   训练场',10,GRAY,True,2)
    line(c,20,46,730,46)
    lab(20,54,226,'01　各组实际采到动作对的起点',11.7,BLUE,True)
    lab(20,80,196,'每层 24 个起点，未触发仍计入分母',9.1,GRAY)
    line(c,247,58,247,336)
    for j,(side,title) in enumerate([('front','前方冲突较紧'),('rear','后方冲突较紧')]):
        y=110+j*116;lab(20,y,178,title,10.5,BLUE,True)
        for z,(g,label,color) in enumerate([('fixed','固定 1 秒',GRAY),('yoked','错配时刻','#4476A0'),('event','本车触发',TEAL)]):
            n=d['metrics'][side]['groups'][g]['observed'];h=y+25+z*24
            lab(20,h,65,label,9.8)
            rect(c,83,h+3,98,9,'#EAF0F2')
            if n:rect(c,83,h+3,98*n/24,9,color)
            lab(183,h-1,50,str(n)+' / 24',10,RUST if n==0 else color,True,2)
    lab(266,54,454,'02　后方行人首次进入 10 cm 净空带时，激光还能看到他吗？',11.7,BLUE,True)
    lab(266,80,461,'每列一个后方较紧的起点。只看入带时刻以前的车载记录。',9.2,GRAY)
    rows=[v for k,v in sorted(d['table'].items()) if v['side']=='rear']
    assert len(rows)==24
    xs=lambda i:301+i*17.8
    top=math.ceil(max(v['vis'].get('time',0) for v in rows))+1
    yc=lambda t:292-173*t/top
    for val in range(0,top+1,2):
        line(c,292,yc(val),721,yc(val),LIGHT,.6)
        lab(255,yc(val)-7,34,str(val)+' s',8,GRAY,False,2)
    for i,v in enumerate(rows):
        x=xs(i);b=v['vis']
        if b['entered']:
            y=yc(b['time'])
            if b['last'] is not None:
                yl=yc(b['last']*.2);line(c,x,yl,x,y,'#93AEBB',1.45);dot(c,x,yl,TEAL,2.7)
            dot(c,x,y,RUST,3.)
        else:lab(x-8,198,16,'—',9,GRAY,False,1)
        lab(x-8,298,16,v['key'][1:],7.8,GRAY,False,1)
    dot(c,277,327,TEAL,2.8);lab(285,319,131,'入带前最后一次回波',9.2,INK)
    dot(c,424,327,RUST,3.);lab(432,319,104,'首次入带',9.2,INK)
    lab(514,319,212,'横线表示未入带。横轴为起点编号。',9.2,GRAY)
    line(c,20,346,730,346)
    lab(20,357,710,'固定组复用原训练记录。错配组沿用同一分层的触发时刻分布。右图行人身份仅用于事后审计，不输入策略。',9.6,GRAY)
    target=D/'T983_TIMING.png';assert not target.exists()
    sf.write_to_png(str(target))
if __name__=='__main__':
    assert os.sched_getaffinity(0)=={14}
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);plot()
