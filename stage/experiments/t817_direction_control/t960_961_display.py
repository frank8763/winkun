"""Offline paper figures. Pair by task ID, never infer second rollouts from a reference."""
import fcntl,math,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from t954_failure_recount import RUN,DOC,guard,check_files,read
from t905_panel import receipt,write
HERE=Path(__file__).resolve()
OUT=RUN/'t960_961_display'
A=RUN/'t953_panel'
B=RUN/'t960_xiong'
C=RUN/'t961_original'
ink='#152B40';gray='#557083';green='#067668';red='#BD4935';blue='#235C9C';gold='#D08500'
bg='#F0F5F8'
fonts={}
def text(p,x,y,s,n=24,color=ink,b=False,anchor='lm'):
    key=n,b
    if key not in fonts:
        face='Bold' if b else 'Regular'
        fonts[key]=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+face+'.ttc',n,index=2)
    p.text((x,y),s,font=fonts[key],anchor=anchor,fill=color)
def marker(p,x,y,r,c,fill):
    p.ellipse((x-r,y-r,x+r,y+r),fill=fill,outline=c,width=3)
def path(p,z,xy,color,width):
    pts=[xy(x,y) for x,y in z]
    if len(pts)>1:p.line(pts,fill=color,width=width,joint='curve')
    return pts[-1]

def panel(env):
    data=read(B/'audit/RESULT.json')
    field='静态' if env=='static' else '动态'
    im=Image.new('RGB',(2320,1320),'white');p=ImageDraw.Draw(im)
    text(p,64,70,field+'全场  ·  同起点、同目标的 24 组车心轨迹',49,ink,True)
    text(p,65,154,'Stage 冻结策略',30,green,True);text(p,367,154,'Xiong 等 SAC 移植',30,blue,True)
    text(p,753,154,'● 起点       ○ 目标       每格 15 m × 15 m，按扇区与距离排布，标注移植版终局。',26,gray)
    for j in range(8):text(p,312+258*j,240,f'扇区 {j}',24,gray,True,'mm')
    diagnostic={}
    for i,dist in enumerate(['5.204','9.617','12.565']):
        y=278+308*i
        text(p,92,y+104,dist,26,ink,True,'mm');text(p,92,y+143,'米',23,gray,False,'mm')
        for j in range(8):
            guard()
            label=f't502_field_sector{j}_offset{i+1}_{env}'
            a,b=[next((k/'measure').glob(f'slot*/{label}')) for k in (A,B)]
            row=data['rows'][label]
            x=191+j*258
            p.rounded_rectangle((x,y,x+242,y+242),radius=11,fill=bg)
            def xy(u,v):return x+121+u*15,y+121-v*15
            records=[]
            for folder in (a,b):
                meta=read(folder/'DONE.json')
                z=np.fromfile(folder/'physics.f64','<f8').reshape(-1,9)
                assert len(z)==meta['steps'] and not z[:-1,3:7].any()
                with np.load(folder/'trace.npz',allow_pickle=False) as f:
                    start=f['poses'][0].copy();goal=f['goal'].copy()
                    local=goal-start[:2]
                    angle=math.atan2(local[1],local[0])-start[2]
                    np.testing.assert_allclose(np.linalg.norm(local)*np.array([math.cos(angle),math.sin(angle)]),
                        f['states'][0,51:53].astype(float)*10,rtol=0,atol=1.e-6)
                    if folder==b:
                        assert np.array_equal(np.clip(f['raw'],-1,1).astype('f4'),f['actions'])
                        assert np.count_nonzero(abs(f['raw'][:,1])>1)==row['clip_steer']
                        diagnostic[label]=dict(first_steer=float(f['raw'][0,1]),clip_fraction=row['clip_steer']/row['decisions'])
                    coords=np.vstack((start[:2],z[::35,:2],z[-1,:2]))
                records.append((start,goal,coords,meta['outcome']))
            for k in (0,1):np.testing.assert_array_equal(records[0][k],records[1][k])
            assert (records[0][-1],records[1][-1])==(row['stage'],row['port'])
            end1=path(p,records[0][2],xy,green,5)
            end2=path(p,records[1][2],xy,blue,4)
            marker(p,*end2,4,blue,blue)
            if row['stage']!='arrival':marker(p,*end1,6,red,green)
            marker(p,*xy(*start[:2]),5,ink,ink);marker(p,*xy(*goal),8,green,'white')
            verdict={'collision':'碰撞','boundary':'越界','timeout':'超时','arrival':'到达'}[row['port']]
            text(p,x+121,y+268,verdict+('  ·  本车碰撞' if row['stage']=='collision' else ''),22,red if row['port']=='collision' or row['stage']=='collision' else gray,False,'mm')
    text(p,66,1256,'未画障碍物和车身轮廓。移植改变了雷达视野、转弯能力及控制时钟，图中差异不能归因于策略学习方法。',27,gray)
    im.save(OUT/(env.upper()+'.png'))
    return diagnostic

def crowd():
    im=Image.new('RGB',(1860,1910),'white');p=ImageDraw.Draw(im)
    text(p,64,68,'Liu 等  ·  20 人全向导航作者接口复核',45,ink,True)
    text(p,65,137,'16 个独立编号，按作者动作前的判定时刻截取。浅灰为行人轨迹，黑点为起点，空心圆为目标。',27,gray)
    info=read(C/'audit/RESULT.json')
    for i,r in enumerate(info['rows']):
        guard()
        f=C/'measure'/f'slot{i}'/'trace.npz'
        with np.load(f,allow_pickle=False) as z:
            v=z['states'][:-1]
            assert len(v)==r['steps'] and r['case']==i
        x=69+(i%4)*438;y=199+(i//4)*407
        ok=r['terminal']=='ReachGoal'
        col=green if ok else red
        text(p,x,y+16,f'{i:02}    '+('到达' if ok else '碰撞')+f"    {r['last_check']:.2f} s",25,col,True)
        p.rounded_rectangle((x,y+46,x+398,y+388),12,fill='#F4F7F9')
        def xy(u,w):return x+199+u*19,y+217-w*19
        for j in range(1,21):
            pts=v[:,j,:2]
            splits=np.flatnonzero(np.linalg.norm(np.diff(pts,axis=0),axis=1)>.5)+1
            for seg in np.split(pts,splits):
                if len(seg):path(p,seg,xy,'#C8D3DD',2)
        last=path(p,v[:,0,:2],xy,col,6)
        marker(p,*xy(*v[0,0,:2]),6,ink,ink)
        marker(p,*xy(*v[0,0,5:7]),8,col,'white')
        if not ok:marker(p,*last,7,col,col)
    text(p,65,1859,'GST 与策略均使用作者公开权重。每步 0.25 秒，行人换人时断开轨迹。该环境没有 Stage 的车辆约束。',26,gray)
    im.save(OUT/'GST.png')

def main():
    guard()
    if sys.argv[1]=='report':
        counts=[check_files(k) for k in (A,B,C)]
        OUT.mkdir()
        rows={env:panel(env) for env in ['static','dynamic']}
        crowd();write(OUT/'DETAIL.json',dict(counts=counts,rows=rows))
        for e,r in rows.items():
            print(e,len(r),min(j['clip_fraction'] for j in r.values()),sum(abs(j['first_steer'])>1 for j in r.values()))
        return
    assert sys.argv[1]=='seal'
    items=[HERE,*sorted(f for f in OUT.iterdir() if f.is_file()),
         *[k/'LOCAL_READBACK.json' for k in (A,B,C,RUN/'t959_display',RUN/'t960_source',RUN/'t961_gst_source',RUN/'t961_prepare_error')],
         *[DOC/f for f in ['T959_PAIRED_RESULTS.md','T960_XIONG_RESULTS.md','T961_GST_RESULTS.md','PAPER_ARGUMENT_20261215.md',
         'COMPARISON_CROWD_SOURCES_20261215.md','COMPARISON_CONSTRAINED_SOURCES_20261215.md']]]
    receipt(items,OUT/'LOCAL_READBACK.json')
    print('READBACK',len(items))
if __name__=='__main__':
    with (RUN/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
