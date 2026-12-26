"""Read only closed publications. Produce fixed-panel maps, paired outcomes and crowd tracks."""
from pathlib import Path
import fcntl
import os
import numpy as np
import t950_display as plot
from t950_display import (Page,BLUE,ORANGE,TEAL,PURPLE,GREY,RED,INK,MUTED,GRID,SCENE,
                          read,write,t,fixed,base,guard,getpair,path)
from PIL import Image

TRIAL=fixed.RUNS/'t952_trial'
PANEL=plot.PANEL=fixed.RUNS/'t953_panel'
PANEL_AUTH=plot.PANEL_AUTH=base.DOC/'T953_PANEL_AUTHORIZATION.json'
CROWD=fixed.RUNS/'t954_crowd'
DEST=plot.DEST=fixed.RUNS/'t954_report'
LABEL={'arrival':'到达','collision':'碰撞','boundary':'越界','timeout':'超时'}
def mapcard(page,x,y,pair,meta,scene,sector):
    a,z,r=pair['static']
    b,u,q=pair['dynamic']
    d=page.d
    d.rounded_rectangle((x,y,x+460,y+556),radius=18,fill='white')
    page.text(x+20,y+31,f'扇区 {sector}',25)
    subtitle=' / '.join(LABEL[v] for v in (r['new'],q['new']))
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


def panel():
    scene=read(SCENE)['obstacles']
    audit=read(PANEL/'audit/RESULT.json')
    motion=read(PANEL_AUTH)['motion']
    rows=[]
    for o in (1,2,3):
        p=Page(1970,1365)
        d=p.d
        dist=motion[f't502_field_sector0_offset{o}']['distance_m']
        p.text(40,53,f'T953  /  {dist:.3f} 米     静态与动态全场轨迹',38)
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

        tail=rows[-8:]
        a,b=[sum(r[k]=='arrival' for r in tail) for k in ('static','dynamic')]
        p.text(1928,55,f'到达     静态  {a}/8       动态  {b}/8',29,TEAL,'rm')
        p.text(40,1335,'时间从起步计至首次终局。回波包要求至少一束雷达命中指定移动柱，未命中仍计入动态分母。',20,MUTED)
        p.save(['SHORT.png','MEDIUM.png','LONG.png'][o-1])
    assert sum(r['static_steps']+r['dynamic_steps'] for r in rows)==audit['physics']
    return rows

def evidence():
    audits={}
    for root in (TRIAL,PANEL,CROWD):
        guard()
        receipt=root/'LOCAL_READBACK.json'
        t.check_receipt(receipt)
        failures=list(root.rglob('FAILED.json'))
        assert failures==([TRIAL/'fit/FAILED.json'] if root==TRIAL else [])
        if failures:
            assert (TRIAL/'fit_recovered/RESULT.json').read_bytes().startswith((TRIAL/'fit/RESULT.json').read_bytes())
        event=read(root/'audit/RESULT.json')
        assert event['state']=='AUDIT_PASS' and not event['missing']
        dead=0
        for f in root.rglob('START.json'):
            j=read(f)
            assert fixed.base.service.startticks(j['pid'])!=j['ticks']
            assert j['cpu'] in [*range(8,16),*range(24,32)]
            dead+=1
        workers={}
        for role in ['train','test','measure']:
            folder=root/role
            if not folder.exists():continue
            slots=sorted(folder.glob('slot*/START.json'))
            cpus=sorted(read(f)['cpu'] for f in slots)
            assert cpus==(list(range(8,12)) if root==CROWD else [*range(8,16),*range(24,32)])
            waits=[read(f.parent/'END.json')['wait'] for f in slots]
            workers[role]=dict(cpus=cpus,waits=waits,
                scans=read(folder/'SAMPLING.json') if (folder/'SAMPLING.json').exists() else None)
        audits[root.name]=dict(physics=event['physics'],members=len(read(receipt)['members']),recovered_writes=len(failures),
                      cleared=dead,workers=workers,remote_readback=False,sha256=fixed.sha(receipt))
    return audits

def crossing():
    audit=read(TRIAL/'audit/RESULT.json')
    score=read(TRIAL/'score/RESULT.json')
    new=score['new']
    assert audit['groups']==new['groups']
    page=Page(1910,1090)
    page.text(46,56,'T952   /   三人横穿留出场地',38)
    page.text(46,113,'每组 24 项，按相同起点逐列比较。格内为全程最小净空（厘米），碰撞格标出是否已经停车。',23,MUTED)
    groups=['T934','T945','brake','T950','T952']
    for i in range(8):
        x=240+i*202
        page.text(x+90,181,'起点 '+str(i),23,INK,'mm')
        for k,m in enumerate(['恒速','变速','折返']):page.text(x+30+63*k,223,m,18,MUTED,'mm')
    details=[]
    for j,arm in enumerate(groups):
        y=247+119*j
        part=new['items'][j*24:(j+1)*24]
        page.d.rounded_rectangle((38,y,1870,y+106),radius=14,fill='white')
        page.text(62,y+35,'制动探针' if arm=='brake' else arm,26)
        page.text(62,y+73,f"到达 {audit['groups'][arm]['arrival']} / 24",20,MUTED)
        for n,r in enumerate(part):
            guard()
            idx=24*j+n
            assert r['key']==str(n//3)+'BCD'[n%3] and r['arm']==arm
            ep=TRIAL/'test'/f'slot{idx%16}'/str(idx//16)
            done=read(ep/'DONE.json')
            a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
            with np.load(ep/'trace.npz') as z:
                ids=z['ids']
            assert done['outcome']==r['outcome'] and len(a)==r['steps']
            with np.load(TRIAL/'score'/f'packet{idx:02d}.npz') as f:
                for name in ['original','repaired']:
                    leads=len(a)-100*np.flatnonzero(f[name+'400']>=.5)
                    ok=bool(a[-1,3] and any(200<=u<=400 for u in leads))
                    assert ok==r[name]['timely']
            hit={int(t.rsplit('_',1)[1]) for t in done['contacts']}
            last=max((k for k,v in enumerate(ids) if hit.intersection(v)),default=None)
            i8=min(3999,len(a)-1)
            details.append(dict(arm=arm,key=r['key'],outcome=r['outcome'],seconds=len(a)/500,
              early_s=r['early_s'],clearance=r['min_gap'],shift8_m=float(np.linalg.norm(a[i8,:2]-a[0,:2])),
              stopped_hit=r['stopped_hit'],tail_m=float(np.linalg.norm(a[-1,:2]-a[-501,:2])),
              contacts=done['contacts'],unseen_s=None if last is None else len(a)/500-.2*last,
              commit=r['commit'],old_lead=r['original']['lead_steps'],new_lead=r['repaired']['lead_steps']))
            x=240+(n//3)*202+(n%3)*63
            passed=r['outcome']=='arrival'
            bg,fg=('#dbf2ed',TEAL) if r['min_gap']>=.05 else ('#fff0d8','#8e5505')
            if not passed:bg,fg='#fce1e0',RED
            tag=f"{100*r['min_gap']:.1f}" if passed else '停撞' if r['stopped_hit'] else LABEL[r['outcome']]
            page.d.rounded_rectangle((x,y+17,x+59,y+88),radius=9,fill=bg)
            page.text(x+30,y+51,tag,19,fg,'mm')
    for i,(c,s) in enumerate([(TEAL,'到达且净空 ≥ 5 厘米'),('#8e5505','到达但净空 < 5 厘米'),(RED,'碰撞或其他未到达')]):
        page.dot((65+385*i,886),9,c)
        page.text(86+385*i,886,s,21,c)
    for i,arm in enumerate(['T950','T952']):
        v=audit['groups'][arm]
        page.text(48,952+i*55,f"{arm}      前 8 秒累计停车 {v['early_s']:.1f} 秒       5 厘米净空到达 {v['retained_gap']}/24       停车后碰撞 {v['stopped']} 次",25,INK)
    page.save('CROSS.png')
    return details

def crowd():
    page=Page(1850,1110)
    page.text(45,56,'T954   /   DS-RNN 五人固定回放',38)
    page.text(45,117,'橙线为 T952，蓝线为 T936，灰线为五人行迹，红线为致碰者。两版轨迹可能完全重合。',23,MUTED)
    rows=read(CROWD/'audit/RESULT.json')['rows']
    for j,r in enumerate(rows):
        guard()
        x=38+446*j
        page.d.rounded_rectangle((x,173,x+430,982),15,'white')
        page.text(x+23,216,f'案例 {j}',27)
        page.text(x+401,216,LABEL[r['new']],27,TEAL if r['new']=='arrival' else RED,'rm')
        ep=CROWD/'measure'/f'slot{j}'/str(j)
        a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
        old=np.fromfile(fixed.RUNS/'t936_crowd/measure'/f'slot{j}'/str(j)/'physics.f64','<f8').reshape(-1,17)
        with np.load(ep/'trace.npz') as z:
            start=z['poses'][0,:2];goal=z['goal']
        def xy(v):return round(x+215+25*v[0]),round(465-25*v[1])
        for i in (-6,-3,0,3,6):
            page.d.line([xy((i,-7.5)),xy((i,7.5))],GRID,1)
            page.d.line([xy((-7.5,i)),xy((7.5,i))],GRID,1)
        page.d.rectangle([xy((-7.5,7.5)),xy((7.5,-7.5))],outline=GREY,width=1)
        for h in range(5):
            pos=a[:,7+2*h:9+2*h]
            col=RED if 'real_circle_obs_'+str(h) in r['contacts'] else GREY
            path(page,xy,pos,col,3)
            page.dot(xy(pos[-1]),6,col)
        path(page,xy,old,BLUE,9)
        path(page,xy,a,ORANGE,4)
        page.dot(xy(start),8,INK)
        page.dot(xy(goal),10,'white',TEAL,4)
        if r['new']=='collision':page.cross(xy(a[-1]))
        page.text(x+23,712,f"用时 {len(a)/500:.3f} 秒",24)
        page.text(x+23,773,f"距目标 {r['end_m']:.3f} 米",22,MUTED)
        page.text(x+23,834,'与 T936 逐步一致' if r['same936'] else '与 T936 的物理轨迹不同',21,MUTED)
        page.text(x+23,896,f"双向横穿触发 {r['pair_packets']} 包",21,MUTED)
        page.text(x+23,940,f"见到 {r['seen']} 人",20,MUTED)
    page.text(45,1043,'行人按 0.12 倍时钟回放，不对本车重新反应。黑点为起点，绿圈为目标，红叉为碰撞时车心。',23,MUTED)
    page.save('CROWD.png')

if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)=={14}
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        checks=evidence()
        DEST.mkdir()
        write(DEST/'CHECKS.json',checks)
        write(DEST/'TASKS.json',panel())
        write(DEST/'CROSS.json',crossing())
        crowd()
        for f in DEST.glob('*.png'):
            with Image.open(f) as im:im.verify()
        files=[Path(__file__).resolve(),Path(plot.__file__),SCENE,*sorted(DEST.iterdir())]
        t.receipt(files,DEST/'LOCAL_READBACK.json')
        print('READBACK',len(files))
