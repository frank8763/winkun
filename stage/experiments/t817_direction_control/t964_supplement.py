"""Build the paper supplement from sealed JSON files, on Stage logical CPU 14."""
import os,math,json,fcntl
from t962_manuscript import (cairo,TEAL,RUST,INK,BLUE,GRAY,LIGHT,W,H,M,B,D,R,
    color,text,rect,line,dot,start,blocks,paint,arrow)
read=lambda x:json.loads(x.read_bytes())
def pair():
    items=read(R/'t963_attribution/RESULT.json')['rows']
    s,c=start(500,205)
    text(c,0,0,256,'A   推进相对制动的净空差（mm）',9.7,BLUE,True)
    text(c,266,0,230,'B   H19 的四个动作（cm）',9.7,BLUE,True)
    x=lambda v:40+(v+30)*3.1
    y=lambda v:164-(v+30)*2.14
    rect(c,x(-5),y(30),x(5)-x(-5),y(-30)-y(30),'#EEF1F3')
    for val in [-30,-15,0,15,30]:
        line(c,x(-30),y(val),x(30),y(val),GRAY if not val else LIGHT,.6)
        line(c,x(val),y(-30),x(val),y(30),GRAY if not val else LIGHT,.6)
        text(c,x(val)-15,164,30,str(val),7.2,GRAY,False,1)
        text(c,13,y(val)-5.2,22,str(val),7.2,GRAY,False,2)
    line(c,x(-30),y(-30),x(30),y(30),'#7287A3',.7,True)
    text(c,0,16,60,'预测',8,GRAY)
    text(c,235,158,28,'实测',7.5,GRAY)
    for key,r in sorted(items.items()):
        if key[0]!='H':continue
        xp,yp=x(r['delta']*1000),y(r['pred_delta']*1000)
        col=GRAY if not r['direction'] else TEAL if r['direction']*r['pred_delta']>0 else RUST
        dot(c,xp,yp,col,2.38)
        if key=='H19':
            line(c,xp+2,yp-2,xp+12,yp-12,TEAL)
            text(c,xp+12,yp-19,41,'H19',7.8,TEAL,True)
    for xp,col,label in [(7,TEAL,'同向 21'),(85,RUST,'反向 7'),(152,GRAY,'不明确 4')]:
        dot(c,xp+4,193,col,2.5);text(c,xp+12,186,78,label,8.3,GRAY)
    a=items['H19'];cy=lambda v:164-v*14.4
    for v in [0,2,5,8]:
        line(c,288,cy(v),497,cy(v),RUST if v==5 else LIGHT,.8,v==5)
        text(c,264,cy(v)-6,20,str(v),7.8,GRAY,False,2)
    text(c,288,17,175,'虚线标出 5 cm 达标线',7.6,RUST)
    for k,label in enumerate(['制动 −','制动 +','推进 −','推进 +']):
        center=316+50*k
        for field,offset,col in [('observed',-9,BLUE),('conditioned',9,TEAL)]:
            z=100*(a[field][k] if field=='observed' else a['predictions'][field][k])
            cx=center+offset
            rect(c,cx-7,cy(z),14,max(1.2,cy(0)-cy(z)),col)
            text(c,cx-14,cy(z)-14,28,('接触' if z==0 else f'{z:.1f}'),7.5,col,True,1)
        text(c,center-25,165,50,label,7.65,GRAY,False,1)
    for xp,col,label in [(306,BLUE,'实际最小值'),(408,TEAL,'模型预测')]:
        rect(c,xp,189,8,8,col);text(c,xp+13,186,84,label,8.3,GRAY)
    s.write_to_png(str(D/'T963_PAIRED_EFFECT.png'))
def surface():
    s,c=start(500,180)
    t=read(R/'t964_surface/RESULT.json');z=read(R/'t964_diagnosis/RESULT.json')
    text(c,0,0,258,'A   同一圆上的两个交点',9.6,BLUE,True)
    text(c,263,0,236,'B   接触分支中的漏警比例',9.6,BLUE,True)
    cx=149;cy=82;r=45;y=100
    c.new_path();color(c,'#EDF5F4');c.arc(cx,cy,r,0,math.tau);c.fill_preserve();color(c,TEAL);c.set_line_width(.9);c.stroke()
    dx=math.sqrt(r*r-(y-cy)**2)
    for xp,col in [(cx-dx,TEAL),(cx+dx,RUST)]:
        line(c,cx,cy,xp,y,col,1.05,True)
    arrow(c,18,y,229,y,BLUE)
    for xp,col in [(18,BLUE),(cx-dx,TEAL),(cx+dx,RUST)]:dot(c,xp,y,col,3.1)
    dot(c,cx,cy,GRAY,1.9);text(c,136,63,40,'圆心',7.8,GRAY)
    text(c,0,105,40,'雷达',8,BLUE,True,1)
    text(c,63,109,60,'首次回波',8.4,TEAL,True,1)
    text(c,169,109,71,'背面交点',8.4,RUST,True,1)
    assert t['table']==dict(far0_wrong0=42,far0_wrong1=0,far1_wrong0=0,far1_wrong1=5)
    text(c,1,145,239,'5 个反向解各有 3 束落在背面。',8.6,BLUE,True)
    text(c,1,160,248,'42 个方向正确的解均未出现背面回波。',8.1,GRAY)
    for j,(g,label) in enumerate([('accepted','有估计'),('fallback','回退')]):
        y0=32+j*57;gg=z['groups'][g]
        text(c,254,y0+7,46,label,8.4,BLUE,True,2)
        for i,(m,col) in enumerate([('base','#687D94'),('motion',RUST)]):
            v=gg[m];count=v['miss_hit'];total=v['hit'];yy=y0+19*i
            rect(c,309,yy,139,12,'#EBF0F2');rect(c,309,yy,139*count/total,12,col)
            text(c,453,yy-1,44,f'{count} / {total}',8.2,col,True)
    for xp,col,label in [(269,'#687D94','距离摘要'),(376,RUST,'运动估计')]:
        rect(c,xp,153,9,9,col);text(c,xp+14,150,84,label,8.5,GRAY)
    s.write_to_png(str(D/'T964_RETURN_GEOMETRY.png'))
def main():
    assert os.sched_getaffinity(0)=={14}
    pair();surface()
    pages=(D/'T964_SUPPLEMENT.md').read_text().split('<!-- page -->')
    assert len(pages)==4
    sf=cairo.PDFSurface(str(D/'T964_SUPPLEMENT.pdf'),W,H)
    sf.set_metadata(cairo.PDF_METADATA_TITLE,'面向非全向车辆的动作条件动态风险预测与安全强化学习')
    sf.set_metadata(cairo.PDF_METADATA_AUTHOR,'Stage 研究稿')
    c=cairo.Context(sf)
    for page,raw in enumerate(pages,1):
        items=list(blocks(raw))
        if page==1:items[0]=('title',items[0][1].replace('预测与安全','预测\\n与安全').replace('\\n',chr(10)))
        text(c,M,24,300,'STAGE   /   非全向车辆导航',8.4,TEAL,True)
        text(c,M,24,B,'研究补充稿   ·   2026.12.15',8.4,GRAY,False,2)
        line(c,M,43,W-M,43,TEAL,1.1)
        size=11.5
        while paint(c,items,page,size,False)>786 and size>8.5:size-=.1
        end=paint(c,items,page,size,True)
        print(page,round(size,2),round(end,1))
        assert end<=790 and size>=8.6
        line(c,M,797,W-M,797)
        text(c,M,805,380,'动作条件净空预测与侧后方感知　 /　T963 · T964',8,GRAY)
        text(c,M,804,B,f'{page:02d}    /    {len(pages):02d}',9,BLUE,True,2)
        sf.add_outline(cairo.PDF_OUTLINE_ROOT,items[0][1],f'page={page}',cairo.PDF_OUTLINE_FLAG_OPEN)
        c.show_page()
    sf.finish()
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
