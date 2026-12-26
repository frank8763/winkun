"""Original 2 ms gap traces for the gained arrival and all lost safe arrivals."""
import os,fcntl,math,hashlib,struct,json
from t962_manuscript import start,line,text,rect,dot,BLUE,GRAY,TEAL,INK,RUST,LIGHT,R,D,ROOT
assert os.sched_getaffinity(0)=={14}

def run():
    data=json.loads((R/'t978_report/DETAIL.json').read_text())
    own=data['paired']['initial'];ids=own['goal']['new']+own['clear']['lost']
    assert ids==['H25','H14','H15','H23']
    sf,c=start(678,434)
    def label(x,y,w,s,n=9,col=INK,bold=False,align=0):
        h=text(c,x,y,w,s,n,col,bold,align)
        assert h<1.9*n,(s,h)
    label(18,11,382,'多到达一次，哪些起点失去了安全余量？',14,BLUE,True)
    for x,col,title in [(409,GRAY,'初始策略'),(500,TEAL,'剩余代价'),(594,RUST,'5 cm')]:
        line(c,x,24,x+15,24,col,1.5,col==RUST);label(x+19,16,74,title,9,col,True)
    line(c,18,42,660,42)
    curves={}
    for i,k in enumerate(ids):
        left=18+(i%2)*329;top=52+(i//2)*164;column=0 if i==0 else 1
        lo=5.5 if not i else 3.;hi=lo+2
        x=lambda v:left+26+265*(v-lo)/2
        y=lambda v:top+123-v*6
        case=data['rows'][k]['arms']
        for a in ('initial','remaining'):
            r=case[a];src=ROOT/r['source'];buf=(src/'geometry.npy').read_bytes()
            assert hashlib.sha256(buf).hexdigest()==json.loads((src/'DONE.json').read_text())['hashes']['geometry.npy']
            assert buf[:8]==b'\x93NUMPY\x01\x00'
            n=10+int.from_bytes(buf[8:10],'little')
            assert len(buf)-n==8*30*(r['steps']+1)
            vals=[100*struct.unpack_from('<d',buf,n+8*(30*j+20+column))[0] for j in range(r['steps']+1)]
            if r['code'] in ('F','R'):vals=[max(0.,v) for v in vals[:-1]]+[0.]
            assert abs(min(vals)-r['minimum_cm'])<1e-9
            curves[a]=vals
        title='前侧，由碰撞变为到达' if i==0 else '后侧，仍到达但低于安全线'
        label(left,top,208,k+'   '+title,9.6,BLUE,True)
        label(left+187,top,117,f"{min(curves['initial']):.2f} → {min(curves['remaining']):.2f} cm",9.3,INK,True,2)
        for v in (0,5,10,15):
            label(left-1,y(v)-6,20,str(v),8,RUST if v==5 else GRAY,False,2)
            line(c,x(lo),y(v),x(hi),y(v),RUST if v==5 else LIGHT,.85 if v==5 else .5,v==5)
        for j in range(5):
            tick=lo+.5*j;label(x(tick)-18,top+128,36,f'{tick:.1f}',8,GRAY,False,1)
        for a,col in [('initial',GRAY),('remaining',TEAL)]:
            vals=curves[a]
            c.save();c.rectangle(x(lo)-2,y(15),x(hi)-x(lo)+4,94);c.clip()
            for j in range(round(lo*500),min(round(hi*500),len(vals)-1)):
                line(c,x(j*.002),y(vals[j]),x((j+1)*.002),y(vals[j+1]),col,1.6)
            c.restore()
            j=vals.index(min(vals));assert lo<=j*.002<=hi
            dot(c,x(j*.002),y(vals[j]),col,2.35)
    line(c,18,375,660,375)
    label(18,383,648,'横轴为重置后的时间（秒），纵轴为车身与对应行人的净空（厘米）。圆点标出最低值，负间隙及接触按零计。',9.1,GRAY)
    label(18,402,646,'只展示相对初始策略新增的到达和丢失的安全到达。曲线每 2 毫秒采样，超过 15 厘米的部分未显示。',9.1,GRAY)
    file=D/'T978_CLEARANCE.png';assert not file.exists()
    sf.write_to_png(str(file))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run()
