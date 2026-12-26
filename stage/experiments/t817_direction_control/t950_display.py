"""Zero-physics readback of the paired panel and the independent cross test."""
import fcntl
import os
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from t951_cross import fixed, base, t, guard, read, write, OUT, PANEL, PANEL_AUTH, repair, LAST

DEST = fixed.RUNS/'t950_report'
SCENE = base.BASE/'training_geometry_inventory/main_result.json'
INK, MUTED, PAPER = '#112d43','#47637a','#f0f5f8'
BLUE, ORANGE, TEAL, RED, PURPLE = '#136bb1','#f39a28','#007764','#c03739','#803baa'
GREY, GRID = '#b6c4ce','#e5edf2'

@lru_cache(None)
def font(size):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size,index=2)


class Page:
    def __init__(self,w,h):
        self.img=Image.new('RGB',(w,h),PAPER)
        self.d=ImageDraw.Draw(self.img)

    def text(self,x,y,label,size=22,c=INK,anchor='lm'):
        self.d.text((x,y),str(label),fill=c,anchor=anchor,font=font(size))

    def dot(self,point,r,c,edge='white',w=2):
        x,y=point
        self.d.ellipse((x-r,y-r,x+r,y+r),fill=c,outline=edge,width=w)

    def cross(self,p,r=10):
        x,y=p
        for w,c in [(9,'white'),(5,RED)]:
            for i in (1,-1):
                self.d.line((x-r,y-r*i,x+r,y+r*i),fill=c,width=w)

    def save(self,name):
        guard()
        with (DEST/name).open('xb') as out:
            self.img.save(out,format='PNG')


def getpair(s,o,audit,motion):
    key=f't502_field_sector{s}_offset{o}'
    info=motion[key]
    pair={}
    for env in ('static','dynamic'):
        guard()
        label=key+'_'+env
        row=audit['rows'][label]
        ep,=(PANEL/'measure').glob('slot*/'+label)
        v=read(ep/'DONE.json')
        a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,9)
        with np.load(ep/'trace.npz',allow_pickle=False) as f:
            z=dict(f)
        assert not a[:-1,3:7].any() and a[-1,3:7].any()
        tag=next(n for n,j in [('collision',3),('boundary',6),('arrival',4),('timeout',5)] if a[-1,j])
        assert tag==row['new']==v['outcome'] and len(a)==row['steps']==v['steps']
        assert z['contacts'].tolist()==row['contacts'] and np.array_equal(a[-1,:3],z['last_pose'])
        count=int(z['hits'].any(1).sum()) if env=='dynamic' else 0
        assert count==row['hits']
        pair[env]=(a,z,row)
    a,x,rs=pair['static']
    b,y,rd=pair['dynamic']
    assert np.array_equal(x['poses'][0],y['poses'][0]) and np.array_equal(x['goal'],y['goal'])
    assert abs(np.linalg.norm(x['poses'][0,:2]-x['goal'])-info['distance_m'])<1e-6
    meta=dict(task=key,static_steps=len(a),dynamic_steps=len(b),static=rs['new'],dynamic=rd['new'],
              same_actions=np.array_equal(x['actions'],y['actions']),same_inputs=np.array_equal(x['states'],y['states']),
              same_vehicle=np.array_equal(a[:,:7],b[:,:7]),packets=len(y['actions']),echo_packets=rd['hits'],
              echoes=int(y['hits'].sum()),moving=info['moving_geom'],contacts=rd['contacts'],
              min_center_distance_m=float(np.linalg.norm(b[:,:2]-b[:,7:],axis=1).min()),
              start=x['poses'][0].tolist(),end_dynamic=b[-1,:3].tolist(),
              displacement_m=float(np.linalg.norm(b[-1,:2]-y['poses'][0,:2])),
              yaw_change_deg=float(np.degrees(b[-1,2]-y['poses'][0,2])),
              first_vs_t934=[rs['first_action_change'],rd['first_action_change']])
    return pair,meta


def path(page,xy,data,color,width):
    hop=max(1,len(data)//1100)
    points=[xy(p) for p in data[::hop]]
    points.append(xy(data[-1]))
    page.d.line(points,color,width=width,joint='curve')


def mapcard(page,x,y,pair,meta,scene,sector):
    a,z,r=pair['static']
    b,u,q=pair['dynamic']
    d=page.d
    d.rounded_rectangle((x,y,x+460,y+556),radius=18,fill='white')
    page.text(x+20,y+31,f'扇区 {sector}',25)
    subtitle=' / '.join('到达' if v=='arrival' else '碰撞' for v in (r['new'],q['new']))
    page.text(x+440,y+31,subtitle,21,TEAL if r['new']==q['new']=='arrival' else RED,'rm')
    def xy(p):
        return round(x+230+27*p[0]),round(y+272-27*p[1])
    for i in range(-6,7,3):
        d.line([xy((i,-7.5)),xy((i,7.5))],GRID,1)
        d.line([xy((-7.5,i)),xy((7.5,i))],GRID,1)
    d.rectangle([xy((-7.5,7.5)),xy((7.5,-7.5))],outline='#ccdae3',width=2)
    for name,g in scene.items():
        px,py=g['position'][:2]
        w,h=g['size'][:2]
        if g['kind']=='box':
            d.rectangle([xy((px-w,py+h)),xy((px+w,py-h))],fill=GREY if name not in q['contacts'] else '#dc9391')
        else:
            page.dot(xy((px,py)),round(w*27),GREY if name!=meta['moving'] else '#e7d7f6',None)
    path(page,xy,b[:,7:],PURPLE,5)
    path(page,xy,a,BLUE,8)
    path(page,xy,b,ORANGE,4)
    page.dot(xy(z['poses'][0]),8,INK)
    page.dot(xy(z['goal']),10,'white',TEAL,4)
    if r['new']=='collision':page.cross(xy(a[-1]))
    if q['new']=='collision':page.cross(xy(b[-1]))
    page.text(x+20,y+502,f'静态 {len(a)/500:.3f} 秒',19,BLUE)
    page.text(x+440,y+502,f'动态 {len(b)/500:.3f} 秒',19,'#995600','rm')
    page.text(x+20,y+535,f"移动柱回波   {meta['echo_packets']} / {meta['packets']} 包",18,MUTED)


def wall(pair,meta,scene):
    a,z,_=pair['dynamic']
    assert meta['same_actions'] and meta['same_inputs'] and meta['same_vehicle']
    p=Page(1590,910)
    p.text(48,56,'12.565 米 · 扇区 7    起步后静动态轨迹重合',38)
    p.text(48,116,'静态与动态均接触固定墙 7。红叉标记接触时的车心，轮廓仅示意车身平面投影。',24,MUTED)
    d=p.d
    d.rounded_rectangle((46,164,781,854),20,'white')
    def xy(v):return round(402+(v[0]-4.52)*360),round(478-(v[1]+4.46)*360)
    for i in np.arange(3.8,5.301,.25):
        d.line([xy((i,-5.2)),xy((i,-3.7))],GRID,2)
    for i in np.arange(-5.2,-3.69,.25):
        d.line([xy((3.8,i)),xy((5.3,i))],GRID,2)
    g=scene[meta['contacts'][0]]
    corner=np.array(g['position'][:2])+np.array(g['size'][:2])*[1,-1]
    d.rectangle([xy((3.70,-3.7)),xy(corner)],fill='#e7b6b2')
    p.text(214,276,'固定墙 7',25,'#8e3233','mm')
    p.dot(xy(corner),6,RED)
    p.text(378,339,'墙角',19,RED)
    for v,c in [(z['poses'][0],'#97abb9'),(a[-1],INK)]:
        co,si=np.cos(v[2]),np.sin(v[2])
        rot=np.array([[co,si],[-si,co]])
        hull=np.array([[-.43,-.27],[.43,-.27],[.43,.27],[-.43,.27],[-.43,-.27]])@rot+v[:2]
        d.line([xy(q) for q in hull],c,4)
        d.line([xy(v),xy(v[:2]+.36*rot[0])],c,4)
    path(p,xy,a,BLUE,11)
    path(p,xy,a,ORANGE,5)
    p.dot(xy(z['poses'][0]),10,INK)
    p.cross(xy(a[-1]),13)
    p.text(527,621,'起点',19)
    p.text(459,509,'终局车心',18,RED,'rm')
    d.line([(96,819),(186,819)],INK,4)
    p.text(202,818,'0.25 米',19)
    p.text(740,819,'浅色为起步，深色为终局',18,MUTED,'rm')
    p.text(843,226,f"第 {len(a):,} 步  /  {len(a)/500:.3f} 秒",35,RED)
    p.text(843,298,f"车心位移 {meta['displacement_m']*100:.1f} 厘米，航向变化 {meta['yaw_change_deg']:.2f}°",26)
    p.text(843,384,f"{len(z['actions'])} 包输入、动作和逐步车身位姿一致",26)
    p.text(843,444,'两种环境都没有补入稀疏目标轨迹。',23,MUTED)
    p.text(843,541,f"移动柱回波  {meta['echo_packets']} / {meta['packets']} 包",26,PURPLE)
    p.text(843,598,f"车心到移动柱中心最近 {meta['min_center_distance_m']:.3f} 米。",23,MUTED)
    p.text(843,703,'下一步在独立训练场检验起步转向与车身扫掠。',24)
    p.text(843,764,'仅凭这一次接触不能判断哪种转向一定安全。',22,MUTED)
    p.save('WALL.png')


def panel():
    scene=read(SCENE)['obstacles']
    audit=read(PANEL/'audit/RESULT.json')
    motion=read(PANEL_AUTH)['motion']
    rows=[]
    for o in (1,2,3):
        p=Page(1970,1365)
        d=p.d
        dist=motion[f't502_field_sector0_offset{o}']['distance_m']
        p.text(40,53,f'T950  /  {dist:.3f} 米     静态与动态全场轨迹',38)
        for j,(name,c) in enumerate([('静态车心',BLUE),('动态车心',ORANGE),('移动柱中心',PURPLE)]):
            x=43+208*j
            d.line((x,118,x+48,118),c,7)
            p.text(x+63,117,name,21)
        p.dot((705,118),9,INK)
        p.text(725,117,'起点',21)
        p.dot((836,118),10,'white',TEAL,4)
        p.text(857,117,'目标',21)
        p.cross((978,118))
        p.text(1000,117,'碰撞时车心',21)
        p.text(1928,117,'每格 3 米，静态宽线与动态细线可重合。',21,MUTED,'rm')
        for s in range(8):
            pair,meta=getpair(s,o,audit,motion)
            rows.append(meta)
            mapcard(p,36+(s%4)*480,168+(s//4)*574,pair,meta,scene,s)
            if s==7 and o==3:wall(pair,meta,scene)
        tail=rows[-8:]
        a,b=[sum(r[k]=='arrival' for r in tail) for k in ('static','dynamic')]
        p.text(1928,55,f'到达     静态  {a}/8       动态  {b}/8',29,TEAL,'rm')
        p.text(40,1335,'时间从起步计至首次终局。回波包要求至少一束雷达命中指定移动柱，未命中仍计入动态分母。',20,MUTED)
        p.save(['SHORT.png','MEDIUM.png','LONG.png'][o-1])
    assert sum(r['static_steps']+r['dynamic_steps'] for r in rows)==audit['physics']
    return rows

def recount():
    result=read(OUT/'score/RESULT.json')
    audit=read(OUT/'audit/RESULT.json')
    assert fixed.sha(OUT/'score/RESULT.json')==audit['score_sha']
    counts={}
    for part,folder,packetdir in [('new',OUT,'new'),('known',LAST,'regression')]:
        items=[]
        for j,v in enumerate(result[part]['items']):
            guard()
            loc=folder/'test'/f'slot{j%16}'/str(j//16)
            done=read(loc/'DONE.json')
            a=np.fromfile(loc/'physics.f64','<f8').reshape(-1,17)
            end=next(k for k,i in [('collision',3),('boundary',6),('arrival',4),('timeout',5)] if a[-1,i])
            assert not a[:-1,3:7].any() and len(a)==done['steps']==v['steps']
            assert end==v['outcome']==done['outcome'] and done['key']==v['key'] and v['arm']==done['arm']
            gap=float(np.load(loc/'geometry.npy',mmap_mode='r')[:,20:23].min())
            stopped=end=='collision' and np.linalg.norm(a[-1,:2]-a[-501,:2])<.025
            assert gap==v['min_gap'] and stopped==v['stopped_hit']
            record=dict(key=v['key'],arm=v['arm'],outcome=end,stopped=bool(stopped),gap=gap,
                        seconds=len(a)/500,contacts=done['contacts'])
            if part=='new':
                with np.load(loc/'trace.npz') as z:
                    record['x_at_8s_m']=float(a[3999,0]-z['poses'][0,0])
                    record['last_second_motion_m']=float(np.linalg.norm(a[-1,:2]-a[-501,:2]))
                    record['last_8_drive']=z['actions'][-8:,0].tolist()
                    if done['contacts']:
                        targets=[int(name.rsplit('_',1)[1]) for name in done['contacts']]
                        seen=np.flatnonzero(np.isin(z['ids'],targets).any(1))
                        record['last_echo_to_contact_s']=(len(a)-100*int(seen[-1]))/500 if len(seen) else None
                if v['arm']=='T950':
                    i=j-72
                    ref=folder/'test'/f'slot{i%16}'/str(i//16)
                    before=read(ref/'DONE.json')
                    assert before['key']==done['key'] and before['arm']=='T934'
                    other=np.fromfile(ref/'physics.f64','<f8').reshape(-1,17)
                    step=min(len(a),len(other))
                    record['xy_delta_at_first_end_m']=(a[step-1,:2]-other[step-1,:2]).tolist()
                    record['retained']=before['outcome']==end=='arrival'
                    record['gained']=before['outcome']!='arrival' and end=='arrival'
            with np.load(OUT/'score'/packetdir/f'packet{j:02d}.npz') as z:
                for kind in ('original','repaired'):
                    prob=z[kind+'400']
                    assert len(prob)==(len(a)+99)//100
                    times=len(a)-100*np.arange(len(prob))
                    window=(times>=200)&(times<=400)
                    leads=times[window&(prob>=.5)]
                    first=int(max(leads)) if len(leads) and end=='collision' else None
                    assert first==v[kind]['lead_steps']
                    false=bool(end=='arrival' and max(prob)>=.5)
                    assert false==v[kind]['false_arrival']
                    record[kind]=dict(lead=None if first is None else first/500,false=false,
                        window_peak=float(prob[window].max()) if window.any() else None,
                        any_alarm=bool(max(prob)>=.5))
            items.append(record)
        assert len(items)==len(set((z['key'],z['arm']) for z in items))==96
        for kind in ('original','repaired'):
            for arm,arms in [('regular',{'T934','T945'}),('brake',{'brake'}),('all',{'T934','T945','brake'})]:
                q=[x for x in items if x['arm'] in arms]
                ok=audit[part][kind][arm]
                assert sum(x['stopped'] for x in q)==ok['events']
                assert sum(x['stopped'] and x[kind]['lead'] is not None for x in q)==ok['timely']
                assert sum(x[kind]['false'] for x in q)==ok['false_arrival']
        counts[part]=items
    return counts


def grid(items):
    p=Page(1670,1170)
    p.text(48,55,'T951  /  新三人场     8 个起点，96 条闭环轨迹',38)
    p.text(48,117,'每格代表一条轨迹。停车碰撞格内的秒数为修复后预警提前量，窗口为接触前 0.4–0.8 秒。',24,MUTED)
    p.text(48,181,'控制组',22)
    p.text(287,181,'后方行人',22)
    for i in range(8):
        p.text(549+115*i,181,f'起点 {i}',21,MUTED,'mm')
    p.text(1517,181,'及时 / 停车撞',21,MUTED,'mm')
    for j,arm in enumerate(('T934','T945','brake','T950')):
        top=211+j*215
        p.d.rounded_rectangle((36,top,1634,top+201),18,'white')
        rr=[x for x in items if x['arm']==arm]
        p.text(58,top+47,('T934','T945','制动探针','T950')[j],28)
        p.text(58,top+102,f"到达  {sum(x['outcome']=='arrival' for x in rr)}/24",22,MUTED)
        p.text(58,top+154,f"碰撞  {sum(x['outcome']=='collision' for x in rr)}/24",22,MUTED)
        for k,mode in enumerate('BCD'):
            y=top+39+61*k
            p.text(285,y,('B   恒速','C   变速','D   折返')[k],23)
            qq=sorted((x for x in rr if x['key'][1]==mode),key=lambda x:x['key'])
            assert len(qq)==8
            for i,x in enumerate(qq):
                cx=549+115*i
                lead=x['repaired']['lead']
                if x['stopped']:
                    label,bg,fg=('未及时',RED,'white') if lead is None else (f'{lead:.3f}',TEAL,'white')
                elif x['outcome']=='arrival':
                    label,bg,fg=('到达*' if x['repaired']['false'] else '到达','#d5eafb',INK)
                elif x['outcome']=='collision':label,bg,fg='行进撞','#f5e3cf','#803c17'
                else:label,bg,fg=x['outcome'],MUTED,'white'
                p.d.rounded_rectangle((cx-51,y-25,cx+51,y+25),7,bg)
                p.text(cx,y-1,label,21,fg,'mm')
            n=sum(x['stopped'] for x in qq)
            k=sum(x['stopped'] and x['repaired']['lead'] is not None for x in qq)
            p.text(1517,y,f'{k} / {n}' if n else '无事件',22,INK,'mm')
    p.text(49,1091,'* 到达但曾报警。停车后碰撞指接触前 1 秒车心位移小于 2.5 厘米。行进撞单列，不进入停车预警分母。',21,MUTED)
    p.text(49,1136,'前三组在同一批雷达记录上比较新旧记忆。T950 为单独闭环对照，四组均未用离线报警概率覆写动作。',21,MUTED)
    p.save('CROSS.png')


def contrasts(items):
    # Three explicitly post hoc illustrations. No inference past first termination.
    p=Page(1780,1100)
    d=p.d
    p.text(46,50,'三人场 · 相同起点下，车辆何时拉开距离？',37)
    p.text(47,111,'上图是沿目标方向的位移，下图是全车与最近行人的表面净空。仅画前 14 秒或至首次终局。',23,MUTED)
    for j,(name,c) in enumerate([('T934 原控制',BLUE),('T950 新记忆','#c26907')]):
        x=48+265*j
        d.line((x,165,x+46,165),c,6)
        p.text(x+58,165,name,22)
    p.cross((627,165),9)
    p.text(652,165,'碰撞',22)
    p.text(785,165,'竖虚线标记第 8 秒     ·     净空超过 60 厘米时显示在上边界',21,MUTED)
    for col,(key,title) in enumerate([('0B','新增到达'),('2C','停车后接触'),('4B','行进中接触')]):
        left=36+576*col
        d.rounded_rectangle((left,218,left+552,1004),18,'white')
        p.text(left+23,263,f'{key}   /   {title}',28)
        x0,x1=left+72,left+518
        def xp(sec):return round(x0+(x1-x0)*sec/14)
        for row,(name,hi) in enumerate([('向前位移（米）',1.6),('最小净空（厘米）',60)]):
            y0=345+row*308
            y1=y0+205
            def yp(v):return round(y1-np.clip(v,0,hi)*(y1-y0)/hi)
            p.text(left+23,y0-31,name,20,MUTED)
            for val in (0,hi/2,hi):
                d.line((x0,yp(val),x1,yp(val)),'#d5e2ea',2)
                p.text(x0-12,yp(val),f'{val:g}',18,MUTED,'rm')
            for sec in (0,4,8,12,14):
                p.text(xp(sec),y1+25,sec,18,MUTED,'mm')
            for y in range(y0,y1,12):
                d.line((xp(8),y,xp(8),y+6),'#8b9fae',2)
            for arm,c in [('T934',BLUE),('T950','#c26907')]:
                guard()
                i,=[j for j,v in enumerate(items) if v['arm']==arm and v['key']==key]
                ep=OUT/'test'/f'slot{i%16}'/str(i//16)
                g=np.load(ep/'geometry.npy',mmap_mode='r')
                h=g[:7001]
                values=h[:,0]-h[0,0] if row==0 else h[:,20:23].min(1)*100
                pts=[(xp(k/500),yp(values[k])) for k in range(0,len(h),8)]
                pts.append((xp((len(h)-1)/500),yp(values[-1])))
                d.line(pts,c,5,joint='curve')
                if len(g)==len(h) and items[i]['outcome']=='collision':
                    p.cross(pts[-1],8)
        for j,arm in enumerate(['T934','T950']):
            v,=[r for r in items if r['arm']==arm and r['key']==key]
            outcome='到达' if v['outcome']=='arrival' else '碰撞'
            p.text(left+24,928+j*41,f"{arm}    {v['seconds']:.3f} 秒{outcome}",21,BLUE if not j else '#995600')
    p.text(44,1050,'横轴为起步后的秒数。三例按终局事后选取，完整 96 条结果另见总图。相近曲线会重叠，碰撞后不延长记录。',22,MUTED)
    p.save('CONTRASTS.png')


def main():
    assert os.sched_getaffinity(0)=={14}
    for root in (PANEL,OUT,LAST):
        guard()
        t.check_receipt(root/'LOCAL_READBACK.json')
        assert read(root/'audit/RESULT.json')['state']=='AUDIT_PASS'
        for file in root.rglob('START.json'):
            v=read(file)
            assert fixed.base.service.startticks(v['pid'])!=v['ticks']
    assert not DEST.exists()
    DEST.mkdir()
    rows=panel()
    cross=recount()
    grid(cross['new'])
    contrasts(cross['new'])
    write(DEST/'PAIRS.json',dict(state='RECOUNT_PASS',panel=rows,cross=cross,
        physics_added=0,updates=0,remote_readback=False))
    files=[Path(__file__).resolve(),Path(repair.__file__),SCENE,PANEL_AUTH,
           PANEL/'LOCAL_READBACK.json',OUT/'LOCAL_READBACK.json',LAST/'LOCAL_READBACK.json',
           *sorted(DEST.iterdir())]
    t.receipt(files,DEST/'LOCAL_READBACK.json')
    print('RECOUNT_PASS',len(files),len(rows),len(cross['new']),len(cross['known']))


if __name__=='__main__':
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
