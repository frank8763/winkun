"""Zero-step, post hoc analysis of the sealed T956 train set. No learned parameters."""
import fcntl,math,sys
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import t956_trial as m
from t956_trial import fixed,guard,OUT,DOC,AUTH,t,read,write,end
DEST=fixed.RUNS/'t956_report'
HERE=Path(__file__).resolve()
def data():
    m.cal.resource()
    assert m.exited(OUT,AUTH)==39
    t.check_receipt(OUT/'LOCAL_READBACK.json')
    a=end('audit_recovery');d=read(AUTH)
    assert a['state']=='AUDIT_PASS' and not a['eligible'] and not a['test'] and not a['missing']
    records={};lines={};groups={}
    for j,r in enumerate(a['train']):
        guard()
        key=r['key'];arm=r['arm'];ep=OUT/f'train/slot{j%16}/{j//16}'
        with np.load(ep/'trace.npz') as z:
            goal=z['goal'];origin=z['poses'][0];actions=z['actions']
        q=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
        assert len(q)==r['steps'] and not q[:-1,3:7].any()
        dist=np.linalg.norm(q[:,:2]-goal,axis=1);i=int(dist.argmin())
        assert (dist[i]<=.2)==(r['outcome']=='arrival')
        label=key+'_'+arm
        rec=dict(outcome=r['outcome'],nearest=float(dist[i]),nearest_s=(i+1)/500,
                 terminal=float(dist[-1]),steps=len(q),contacts=r['contacts'],surface=r['min_gap'],
                 max_abs_y=float(np.max(abs(q[:,1]-origin[1]))),stopped_hit=r['stopped_hit'],
                 stopped_s=r['stopped_s'],body=r['body'],saturated_steer=int(sum(abs(actions[:,1])==1)))
        if key.startswith('TW'):rec['lateral_20']=r['lateral_20']
        records[label]=rec
        name=key[:2]+('_ref' if arm=='ref' else '_noise')
        row=groups.setdefault(name,Counter())
        row.update([r['outcome']]);row['steps']+=len(q);row['n']+=1;row['stopped']+=int(r['stopped_hit'])
        row['gap5']+=int(r['outcome']=='arrival' and r['min_gap']>=.05)
        if r['contacts']:row[r['contacts'][0]]+=1
        if key=='TP6':lines[arm]=np.vstack([np.zeros(2),q[:,:2]-origin[:2]])
    assert len(records)==112 and sum(r['steps'] for r in records.values())==611827
    corridors={}
    for k in sorted(v for v in d['cards'] if v.startswith('TP')):
        c=d['cards'][k]
        h,centers=m.motion(c)
        w=centers[:,:2]-c['pose'][:2]
        desc={}
        for padding in [0.,.05]:
            radius=h[0,:2,4]+padding
            dy=np.maximum(abs(w[:,:,1])-.27,0.)
            mask=(dy<=radius).all(axis=1)
            dx=np.sqrt(np.maximum(0,radius**2-dy**2))
            margin=w[:,0,0]-w[:,1,0]-.86-dx.sum(axis=1)
            i=int(np.argmin(np.where(mask,margin,np.inf)))
            # Independent check via intersection of the two longitudinal intervals.
            gap=w[i,0,0]-.43-math.sqrt(radius[0]**2-dy[i,0]**2)
            gap-=w[i,1,0]+.43+math.sqrt(radius[1]**2-dy[i,1]**2)
            assert abs(gap-margin[i])<1.e-12
            desc[str(padding)]=dict(width_m=float(margin[i]),time=i/500,negative_seconds=float(sum(mask&(margin<0))/500))
        corridors[k]=desc
    for i in range(0,8,2):
        for pad,desc in corridors['TP'+str(i)].items():
            for k,v in desc.items():assert abs(v-corridors['TP'+str(i+1)][pad][k])<1.e-11
    return dict(groups=groups,rows=records,centerline=corridors,extra_physics=0,updates=0),lines,d

def chart(a,lines,d):
    W,H=1560,1080
    im=Image.new('RGB',(W,H),'#f2f5f7');draw=ImageDraw.Draw(im)
    ink='#112c40';muted='#466077';gray='#d5e0e6';red='#b33639';blue='#125d9d';teal='#007661';gold='#bc6800'
    def label(x,y,s,size=24,color=ink,anchor='lm'):
        font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size,index=2)
        b=draw.textbbox((x,y),s,font=font,anchor=anchor)
        assert b[0]>=0 and b[1]>=0 and b[2]<W and b[3]<H,(b,s)
        draw.text((x,y),s,font=font,anchor=anchor,fill=color)
    label(56,56,'T956   /   三人横穿训练场',38)
    label(1504,57,'112 条训练轨迹已独审  ·  无策略更新',24,muted,'rm')
    draw.rounded_rectangle((40,110,1520,603),23,fill='white')
    label(75,157,'同一起点 TP6 的三种结局',30)
    label(1482,157,'纵横等比例，单位为米。仅画车心轨迹，未画行人。',21,muted,'rm')
    def xy(x,y):return (151+412*x,432-412*y)
    for tick in [0,.5,1,1.5,2,2.5,3]:
        x,y=xy(tick,0)
        draw.line((x,209,x,529),gray,2);label(x,555,f'{tick:g}',19,muted,'mm')
    for tick in [-.2,0,.2,.4]:
        x,y=xy(0,tick)
        draw.line((x,y,xy(3,0)[0],y),gray,2);label(x-18,y,f'{tick:g}',19,muted,'rm')
    c=d['cards']['TP6'];tx=c['goal'][0]-c['pose'][0]
    x,y=xy(tx,0);r=.2*412
    draw.ellipse((x-r,y-r,x+r,y+r),fill='#def1e9',outline=teal,width=2)
    label(x,y,'目标圈',19,teal,'mm')
    for arm,color in [('ref',red),('-0',blue),('-2',teal)]:
        v=lines[arm]
        pts=[xy(*p) for p in v[::10]]+[xy(*v[-1])]
        draw.line(pts,color,6,joint='curve')
        u,w=pts[-1];draw.ellipse((u-8,w-8,u+8,w+8),fill=color)
    label(580,382,'冻结组碰撞',21,red)
    label(1070,220,'扰动 −0 绕行后错过目标',22,blue)
    label(736,494,'扰动 −2 到达，最小采样净空 1.96 cm',21,teal)
    draw.rounded_rectangle((40,628,1520,1047),23,fill='white')
    label(75,674,'两名行人同时横穿时，直行车身可停放的最窄纵向区间',28)
    label(1477,676,'车身居中、航向固定，每侧留 5 cm',21,muted,'rm')
    for j in range(4):
        y=740+j*66
        v=a['centerline']['TP'+str(2*j)]['0.05']['width_m']*100
        label(80,y,'TP%d / TP%d'%(2*j,2*j+1),22)
        x=1110+v*14
        draw.line((285,y,1420,y),'#eef3f6',2)
        draw.rounded_rectangle((min(x,1110),y-12,max(x,1110),y+12),5,fill=teal if v>0 else gold)
        label(x-13 if v<0 else x+13,y,f'{v:+.1f} cm',22,ink,'rm' if v<0 else 'lm')
    draw.line((1110,714,1110,972),ink,2)
    label(76,1004,'负值表示在这些假设下空间不足。未包含车轮、横移或改变航向，不能据此判定场景无解。',22,muted)
    return im

def run():
    a,lines,d=data()
    if sys.argv[1]=='report':
        DEST.mkdir()
        write(DEST/'RECOUNT.json',a)
        with (DEST/'TRAJECTORY.png').open('xb') as f:chart(a,lines,d).save(f,format='PNG')
    else:
        assert sys.argv[1]=='check' and read(DEST/'RECOUNT.json')==a
        with Image.open(DEST/'TRAJECTORY.png') as im:assert im.tobytes()==chart(a,lines,d).tobytes()
        t.receipt([HERE,DEST/'RECOUNT.json',DEST/'TRAJECTORY.png',OUT/'LOCAL_READBACK.json',
                   DOC/'T956_JOINT_RESULTS.md',DOC/'OVERNIGHT_20261215.md'],DEST/'LOCAL_READBACK.json')
    print('REPORT',a['groups'],flush=True)
if __name__=='__main__':
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
