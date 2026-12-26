"""All roots with differing arrival or lost safe arrival versus A, C or D."""
import os,fcntl,math,hashlib,struct,json
from t962_manuscript import start,line,text,rect,dot,BLUE,GRAY,TEAL,INK,RUST,LIGHT,R,D,ROOT
assert os.sched_getaffinity(0)=={14}

def run():
    data=json.loads((R/'t979_report/DETAIL.json').read_text())
    selected=['initial','ordinary_remaining','paired_reward']
    items=[('H00',0,'A → E   前侧'),('H16',1,'C → E   前侧'),('H25',2,'D → E   前侧'),('H30',1,'C → E   后侧')]
    changes={k for arm in selected for key in ['new','lost'] for k in data['paired'][arm]['goal'][key]}
    changes.update(k for arm in selected for k in data['paired'][arm]['clear']['lost'])
    assert changes=={v[0] for v in items}
    sf,c=start(678,434)
    def label(x,y,w,s,n=9,col=INK,bold=False,align=0):
        h=text(c,x,y,w,s,n,col,bold,align)
        assert h<1.9*n,(s,h)
    label(18,11,382,'到达变化和安全余量损失发生在哪里？',14,BLUE,True)
    for x,col,title in [(409,GRAY,'图中对照组'),(500,TEAL,'候选 E'),(594,RUST,'5 cm')]:
        line(c,x,24,x+15,24,col,1.5,col==RUST);label(x+19,16,74,title,9,col,True)
    line(c,18,42,660,42)
    curves={}
    for i,(k,which,title) in enumerate(items):
        ref=selected[which];target="paired_remaining"
        left=18+(i%2)*329;top=52+(i//2)*164;column=0 if i<3 else 1
        case=data['rows'][k]['arms']
        times=[case[a]['at_s'][column] for a in (ref,target)]
        lo=round(sum(times)-2)/2;hi=lo+2
        x=lambda v:left+26+265*(v-lo)/2
        y=lambda v:top+123-v*6
        case=data['rows'][k]['arms']
        for a in (ref,target):
            r=case[a];src=ROOT/r['source'];buf=(src/'geometry.npy').read_bytes()
            assert hashlib.sha256(buf).hexdigest()==json.loads((src/'DONE.json').read_text())['hashes']['geometry.npy']
            assert buf[:8]==b'\x93NUMPY\x01\x00'
            n=10+int.from_bytes(buf[8:10],'little')
            assert len(buf)-n==8*30*(r['steps']+1)
            vals=[100*struct.unpack_from('<d',buf,n+8*(30*j+20+column))[0] for j in range(r['steps']+1)]
            if r['code'] in ('F','R'):vals=[max(0.,v) for v in vals[:-1]]+[0.]
            assert abs(min(vals)-r['minimum_cm'])<1e-9
            curves[a]=vals

        label(left,top,208,k+'   '+title,9.6,BLUE,True)
        label(left+187,top,117,f"{min(curves[ref]):.2f} → {min(curves[target]):.2f} cm",9.3,INK,True,2)
        for v in (0,5,10,15):
            label(left-1,y(v)-6,20,str(v),8,RUST if v==5 else GRAY,False,2)
            line(c,x(lo),y(v),x(hi),y(v),RUST if v==5 else LIGHT,.85 if v==5 else .5,v==5)
        for j in range(5):
            tick=lo+.5*j;label(x(tick)-18,top+128,36,f'{tick:.1f}',8,GRAY,False,1)
        for a,col in [(ref,GRAY),(target,TEAL)]:
            vals=curves[a]
            c.save();c.rectangle(x(lo)-2,y(15),x(hi)-x(lo)+4,94);c.clip()
            for j in range(round(lo*500),min(round(hi*500),len(vals)-1)):
                line(c,x(j*.002),y(vals[j]),x((j+1)*.002),y(vals[j+1]),col,1.6)
            c.restore()
            j=vals.index(min(vals));assert lo<=j*.002<=hi
            dot(c,x(j*.002),y(vals[j]),col,2.35)
    line(c,18,375,660,375)
    label(18,383,648,'横轴为重置后的时间（秒），纵轴为车身与对应行人的净空（厘米）。圆点标出最低值，负间隙及接触按零计。',9.1,GRAY)
    label(18,402,646,'A 初始策略，C 常规安全组，D 移位仅回报组，E 移位安全组。曲线每 2 毫秒采样，只展示最低点附近的 2 秒。',9.1,GRAY)
    file=D/'T979_CLEARANCE.png';assert not file.exists()
    sf.write_to_png(str(file))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run()
