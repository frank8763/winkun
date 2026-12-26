"""Read saved native evidence, without producer or scoring imports, no simulation."""
import sys,os,gzip,json,time,traceback,math,collections,itertools
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
P=x.RUNS/'t1104_decompose'
S=x.RUNS/'t1105_release'
B=x.RUNS/'t1102_coordination'
A=x.RUNS/'t1100_timing'
O=x.RUNS/'t1106_audit'
def bounds(card,t):
    # At each car end choose the closest point on the projected transverse mid-height segment.
    w,u,v,z=t['qpos'][3:7]
    ex=np.array([1-2*(v*v+z*z),2*(u*v+w*z),2*(u*z-w*v)])
    ey=np.array([2*(u*v-w*z),1-2*(u*u+z*z),2*(v*z+w*u)])
    center=np.array(t['qpos'][:3]);side=ey[:2]/np.linalg.norm(ey[:2])
    axis=np.array([side[1],-side[0]])
    pts=np.asarray(card['origin'])[:2]+t['step']*.002*np.asarray(card['velocity'])[:2]
    out=[]
    for j,p in enumerate(pts):
        sign=1-2*j
        corner=center+sign*.43*ex
        d=p-corner[:2]
        lateral=(d@ey[:2])/(ey[:2]@ey[:2])
        pt=corner+lateral*ey
        if not (abs(lateral)<=.27 and 0<=pt[2]<=.5 and sign*(d@axis)>.22):return None
        out.append(1000*(math.dist(pt[:2],p)-.22))
    upper=1000*((pts[0]-pts[1])@axis-.86*(ex[:2]@axis)-.44)/2
    assert abs(sum(out)/2-upper)<1.e-8 and all(t['gap'][j]*1000<=out[j]+.01 for j in (0,1))
    return float(upper)
def verify(d,g):
    for k,h in d.items():
        g.check()
        assert x.sha(x.ROOT/k)==h,k
def read(src,ep,card,pins,g):
    g.check()
    fn=ep/'ticks.jsonl.gz'
    assert x.sha(fn)==pins[str(fn.relative_to(x.ROOT))]
    with gzip.open(fn,'rt') as f:t=[json.loads(l) for l in f]
    assert 500<len(t)<=1800
    y=t[-1]
    who={('real_circle_obs_1',):'rear',('real_circle_obs_0',):'front',():'timeout'}[tuple(y['contact'])]
    assert (who=='timeout')==(y['status']=='timeout' and len(t)==1800)
    gap=np.array([s['gap'] for s in t])
    mg=gap.min(0)*1000
    full=who=='timeout'
    ys=[p[1] for p in card['origin']]; vs=[p[1] for p in card['velocity']]
    at=round((ys[1]-ys[0])/(vs[0]-vs[1])*500)
    joint=bounds(card,t[at-1]) if len(t)>=at else None
    cross=full and all((ys[i]+len(t)/500*vs[i]-y['qpos'][1])*np.sign(vs[i])>.305 and gap[-1,i]>gap[-51,i] for i in (0,1))
    info=dict(outcome=who,steps=len(t),safe=bool(full and min(mg)>=50),min_mm=mg.tolist(),group=card['group'],
              crossed=bool(cross),upper=joint,evaluated=len(t)>=at,at=at,returned=float(math.fsum(s['reward'] for s in t[400:])))
    assert abs(info['returned']-x.read(ep/'DONE.json')['rows'][3 if src==S else 0]['rtg'])<1e-9
    return info,np.array([z['terms'] for z in t[400:]])
def count(a):
    return [sum(v>1e-10 for v in a),sum(abs(v)<=1e-10 for v in a),sum(v< -1e-10 for v in a)]
def audit(role,g):
    src={'one':A,'multi':B,'release':S}[role]
    reg=x.read(src/'REGISTRATION.json')
    assert x.read(src/'cold/RESULT.json')['status']=='PASS'
    verify(reg['sources'],g)
    pins=x.read(src/'cold/AUTH.json')['pins']
    old=x.read(P/'RESULT.json')
    recorded=x.read(P/'PAIRS.json')
    qa=x.read(S/'score/RESULT.json')
    olddata=x.read(x.RUNS/'t1103d_coordination_contrast/CASES.json')
    comp=collections.defaultdict(list)
    save={};evaluated=0;maxerr=0.
    if src==A:groups=dict(one_early=range(1,5),one_late=range(5,9),five_early=range(9,12),five_late=range(12,15))
    elif src==B:groups={str(i+2):range(4*i+1,4*i+5) for i in range(3)}
    else:groups={}
    for n,c in enumerate(sorted(reg['cards'])):
        data={}; rec={}
        for b in (range(15) if src==A else range(13) if src==B else range(1,9)):
            lab=f'{c}-B{b}'
            r,values=read(src,src/'physical'/f'slot{n%16}'/lab,reg['cards'][c],pins,g)
            if src!=A:
                q=olddata[lab] if src==B else qa['rows'][lab]
                assert all(r[k]==q[k] for k in ('min_mm','safe','steps','outcome'))
            save[lab]=rec[b]=r;data[b]=values
            if b==0:
                assert r['at']==old['geometry'][c]['tick']
                if src==B:assert qa['rows'][lab]['outcome']==r['outcome'] and qa['rows'][lab]['safe']==r['safe']
        for group,arms in groups.items():
            for a in arms:
                if rec[a]['outcome']=='timeout':continue
                for b in arms:
                    if rec[b]['outcome']!='timeout':continue
                    expected=next(r for r in recorded[group] if r['name']==c and r['arms']==[a,b])
                    stop=len(data[a])
                    assert expected['extra']==len(data[b])-stop and expected['hit']==rec[a]['outcome']
                    def sums(arr):return np.array([math.fsum(col) for col in arr.T])
                    diff=sums(data[a])-sums(data[b])
                    prefix=sums(data[a]-data[b][:stop])
                    tail=-sums(data[b][stop:])
                    for key,t in [('delta',diff),('common',prefix),('suffix',tail)]:
                        maxerr=max(maxerr,float(np.max(abs(expected[key]-t))))
                    assert maxerr<1e-8
                    real=rec[a]['returned']-rec[b]['returned']
                    assert abs(diff.sum()-real)<1.e-8
                    comp[group].append([real,real-diff[6],real-tail[6],prefix.sum(),real-diff[5],rec[a]['outcome']])
                    evaluated+=1
    for group,pairs in comp.items():
        for who in ['both','front','rear']:
            z=[v for v in pairs if who=='both' or v[-1]==who]
            ref=old['groups'][group][who]
            assert len(z)==ref['n']
            for j,k in enumerate(['actual','no_proximity','no_tail_proximity','common','omit_collision']):
                if z:assert count([r[j] for r in z])==ref[k]
    assert len(save)==x.read(src/'cold/RESULT.json')['episodes']
    x.write(O/f'{role}.json',dict(rows=save,pairs=evaluated,error=maxerr,resources=g.stats(),**x.identity()))
def main(role,g):
    if role=='one':
        O.mkdir()
        files=[Path(__file__).resolve(),P/'REGISTRATION.json',P/'RESULT.json',P/'PAIRS.json',S/'score/RESULT.json',x.HERE/'t1105_score3.py',
               x.RUNS/'t1103d_coordination_contrast/CASES.json',x.DOC/'T1105_RELEASE_PROTOCOL.md',x.DOC/'T1104_REWARD_PROTOCOL.md']
        for src in [A,B,S]:files.extend([src/'REGISTRATION.json',src/'cold/RESULT.json',src/'cold/AUTH.json'])
        x.write(O/'REGISTRATION.json',dict(inputs={str(f.relative_to(x.ROOT)):x.sha(f) for f in files},**x.identity(),**x.BASE))
        x.write(O/'ENGINEERING.json',dict(phase='offline summary only',first='T1105 score initially searched for B0 inside new files. Existing T1102 B0 must be used. Exclusive directory creation also rejected an attempt.',second='duplicate actor_updates keyword at serialization',recovery='score3 then independent reaggregation with original B0',extra_physics=0))
    verify(x.read(O/'REGISTRATION.json')['inputs'],g);verify(x.read(P/'REGISTRATION.json')['inputs'],g)
    audit(role,g)
if __name__=='__main__':
    with x.locked():
        try:main(sys.argv[1],x.Guard())
        except Exception:
            if O.is_dir():x.write(O/f'FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc()))
            raise
