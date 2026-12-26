"""Independent static bounds and scalar event reconstruction for T1123. No producer imports."""
from pathlib import Path
import math
import hashlib
import json
import gzip
from contextlib import ExitStack
from unittest.mock import patch
import traceback
import numpy as np
import t1091_r1_exporter as x

O=x.RUNS/'t1123_entry'
S=x.RUNS/'t1111_early'
U=x.RUNS/'t1122_local_action_preflight'
V=x.RUNS/'t1122_local_action_preflight_v2'


def shell(m,d,part):
    # Half-extents in the world frame. The box contains every point on the primitive.
    size=m.geom_size[part]
    axes=np.abs(d.geom_xmat[part].reshape(3,3))
    kind=int(m.geom_type[part])
    if kind==6:
        return axes@size
    if kind==2:
        return np.ones(3)*size[0]
    if kind==3:
        return size[0]+size[1]*axes[:,2]
    assert kind==5
    return size[0]*np.hypot(axes[:,0],axes[:,1])+size[1]*axes[:,2]


def check_world(w,c,q):
    w.reset(c)
    w.position(q,0,True)
    m,d=w.m,w.d
    assert len(w.parts)==26 and len(w.g)==5 and d.time==0
    contact={frozenset([int(z.geom1),int(z.geom2)]) for z in d.contact}
    results=[]
    for j in w.g:
        lower=math.inf
        direct=[]
        for i in w.parts:
            delta=np.abs(d.geom_xpos[j]-d.geom_xpos[i])-shell(m,d,i)
            lower=min(lower,math.hypot(max(delta[0],0.),max(delta[1],0.))-m.geom_size[j,0])
            if frozenset([i,j]) in contact:
                direct.append(i)
        # A direct contact or an explicit wheel point suffices to reject.
        high=math.inf
        for wheel in [25,27,29,31]:
            assert wheel in w.parts
            for sign in (-1,1):
                point=d.geom_xpos[wheel]+sign*m.geom_size[wheel,1]*d.geom_xmat[wheel].reshape(3,3)[:,2]
                assert 0<=point[2]<=.50
                high=min(high,math.dist(point[:2],d.geom_xpos[j,:2])-m.geom_size[j,0])
        assert lower<=high+1e-9
        if direct:
            assert lower<=0
            status='contact'
        elif lower>=.05:
            status='clear'
        elif high<.05:
            status='wheel_below'
        else:
            raise AssertionError(('undecided interval',lower,high))
        results.append(dict(state=status,contacts=sorted(direct),lower_mm=float(lower*1000),wheel_upper_mm=float(high*1000)))
    return results


def planned(c):
    p0,p1=c['origin'][:2]
    v0,v1=c['velocity'][:2]
    assert c['pose'][2]==v0[0]==v1[0]==0
    y=c['pose'][1]
    assert (p0[1]-y)*(p1[1]-y)<0 and v0[1]*v1[1]<0
    def root(a,b):
        lo=0.
        hi=32.
        assert (a(lo)-b(lo))*(a(hi)-b(hi))<0
        for _ in range(58):
            mid=(lo+hi)/2
            if (a(mid)-b(mid))*(a(0.)-b(0.))>0:
                lo=mid
            else:
                hi=mid
        return (lo+hi)/2
    f=lambda t:p0[1]+v0[1]*t
    r=lambda t:p1[1]+v1[1]*t
    m=lambda t:y
    times=[root(f,r),root(f,m),root(r,m)]
    return times, p1[0]<c['pose'][0]<p0[0],min(times)>=1 and max(times)*500+300<=c['limit']


def body(c,q,n,p):
    # Dot product using quaternion-rotated basis, evaluated at the recorded time.
    a,b,h,k=q[3:7]
    px,py=c['origin'][p]
    u,v=c['velocity'][p]
    return (px+n*u/500-q[0])*(a*a+b*b-h*h-k*k)+(py+n*v/500-q[1])*2*(a*k+b*h)


def scan(c,name,b,src,meet,train,g,raw):
    dec=src/'decisions.jsonl'
    path=src/'ticks.jsonl.gz'
    for p in (dec,path):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==raw[str(p.relative_to(x.ROOT))]
    prefix=hashlib.sha256()
    queries=[]
    prior=None
    with dec.open() as f:
        for k,line in enumerate(f):
            obs=json.loads(line)
            assert obs['k']==k and abs(obs['frame']['time']-k/5)<1e-10
            if k==0:
                prior=obs['frame']['qpos']
            if k<4:
                prefix.update(line.encode())
            if k==4:
                prefix.update(json.dumps(obs['frame'],sort_keys=True).encode())
            queries.append([obs['command']['a'],obs['query']])
    low=[math.inf,math.inf]
    first=[None,None]
    position=None
    hit=None
    hit_x=None
    with gzip.open(path,'rb') as f:
        for n,line in enumerate(f,1):
            if n%256==1:
                g.check()
            if n<=400:
                prefix.update(line)
            z=json.loads(line)
            assert n==z['step'] and z['entered']==queries[(n-1)//100][0] and abs(z['time']-n/500)<1e-10
            for j in range(2):
                r=z['gap'][j]
                if r<low[j]:
                    low[j]=r
                if r<.05 and first[j] is None:
                    first[j]=n
            if n==meet:
                position=[body(c,z['qpos'],n,j) for j in (0,1)]
            if z['contact']:
                assert len(z['contact'])==1 and hit is None and z['status']=='collision'
                hit=int(z['contact'][0].split('_')[-1])
                hit_x=body(c,prior,n,hit)
            prior=z['qpos']
    assert n<=1800 and (z['status']=='timeout' and n==1800 if hit is None else z['status']=='collision')
    distances=[[min(math.dist(u,t) for t in train) for u in pair] for pair in queries]
    return dict(steps=n,hit=hit,hit_x=hit_x,align_x=position,aligned=position is not None,
                first=first,observed_to_tail=n-meet>=300,mins=[v*1000 for v in low],
                full50=hit is None and n==1800 and min(low)>=.05,meeting_step=meet),prefix.hexdigest(),distances


def audit(g,log):
    from t1091_r1_export_audit import World
    reg=x.read(O/'REGISTRATION.json')
    for p,h in reg['pins'].items():
        g.check()
        assert x.sha(x.ROOT/p)==h
    assert len(reg['raw'])==320
    archive=x.read(S/'REGISTRATION.json')['cards']
    assert len(archive)==32 and all(c['split']=='TRAIN' for c in archive.values())
    controls=[archive,x.read(U/'RESULT.json')['cards'],x.read(V/'FAILURE_RECEIPT.json')['cards']]
    records={**controls[0],**controls[1],**controls[2],'wheel':reg['fixture']}
    assert len(records)==49
    w=World()
    with np.load(x.V1/'assets/phase10_original_scene_state.npz',allow_pickle=False) as f:
        neutral=f['qpos'].tolist()
    planned_rows={};geom={};tested={}
    for name,c in sorted(records.items()):
        g.check()
        if name in archive:
            with (S/'physical'/f'slot{sorted(archive).index(name)%16}'/f'{name}-B0'/'decisions.jsonl').open() as f:
                q=json.loads(next(f))['frame']['qpos']
        else:
            q=c['pose'][:2]+[neutral[2],1.,0.,0.,0.]+neutral[7:]
        assert q[:2]==c['pose'][:2] and q[3:7]==[1.,0.,0.,0.]
        stamp=json.dumps([q,c['origin'],c['radius']])
        if stamp not in tested:
            assert len(log)<49
            log.append(name)
            tested[stamp]=check_world(w,c,q)
        proof=tested[stamp]
        geom[name]=proof
        t,r,h=planned(c)
        passed=r and h and all(z['state']=='clear' for z in proof)
        planned_rows[name]=dict(times=t,roles=r,window=h,passed=passed,meeting_step=round(500*t[0]))
    pair_decisions={}
    for ds in controls:
        for n in ds:
            if n.endswith('-V1'):
                continue
            second=n[:-1]+'1'
            slow,fast=ds[n],ds[second]
            assert slow['speed']==0 and fast['speed']==1 and slow.keys()==fast.keys()
            assert [k for k in sorted(slow) if slow[k]!=fast[k]]==['speed','velocity']
            assert [j for j in range(5) if slow['velocity'][j]!=fast['velocity'][j]]==[1]
            assert fast['velocity'][1][1]/slow['velocity'][1][1]>1
            pair_decisions[n[:-3]]=planned_rows[n]['passed'] and planned_rows[second]['passed']
    entry=x.read(O/'ENTRY.json')
    assert set(entry['cards'])==set(planned_rows)
    for n,d in planned_rows.items():
        r=entry['cards'][n]
        assert all(r[k]==d[k] for k in ['roles','window','passed','meeting_step'])
        assert max(abs(a-b) for a,b in zip(r['times'],d['times']))<1e-11
        static=entry['static'][r['static_id']]
        assert len(static['obstacles'])==5 and static['pairs']==130
        for z,a in zip(geom[n],static['obstacles']):
            assert z['contacts']==a['contacts'] and (z['state']=='clear')==a['passed']
    assert all(entry['pairs'][n]['paired'] and entry['pairs'][n]['admit']==p for n,p in pair_decisions.items())
    assert len(pair_decisions)==len(entry['pairs'])==24
    assert all(entry['tests'].values()) and len(entry['tests'])==6
    assert all(all(v['state']=='clear' for v in geom[n]) for n in archive)
    assert all(not planned_rows[n]['window'] and not planned_rows[n]['passed'] for n in controls[1])
    assert all(not planned_rows[n]['window'] and not planned_rows[n]['roles'] and geom[n][1]['state']=='contact' for n in controls[2])
    assert geom['wheel'][0]['state']=='wheel_below' and entry['static'][entry['cards']['wheel']['static_id']]['obstacles'][0]['box_mm']>=50
    train=x.read(x.RUNS/'t1098_readout/preflight/support_contract.json')['train_actions']
    vals={};ds=[]
    for i,n in enumerate(sorted(archive)):
        hashes=set()
        for b in range(5):
            tag=f'{n}-B{b}'
            root=S/'physical'/f'slot{i%16}'/tag
            r,h,q=scan(archive[n],n,b,root,planned_rows[n]['meeting_step'],train,g,reg['raw'])
            vals[tag]=r
            hashes.add(h)
            ds.extend(q)
        assert len(hashes)==1
    result=x.read(O/'EVENTS.json')
    assert result['entry_sha']==x.sha(O/'ENTRY.json') and set(vals)==set(result['records'])
    assert len(ds)==result['decisions']==2200 and sum(q['steps'] for q in vals.values())==result['saved_ticks']==216545
    err=0.
    for tag,r in vals.items():
        main=result['records'][tag]
        for k,y in r.items():
            if y is None or k not in ('mins','align_x','hit_x'):
                assert main[k]==y,(tag,k)
            else:
                err=max(err,float(np.max(np.abs(np.asarray(main[k])-y))))
    diff=float(np.max(np.abs(np.asarray(ds)-result['distances'])))
    assert err<1e-9 and diff<1e-12 and np.max(ds)<=.0618029965255788
    funnel={}
    for b in range(5):
        rows=[vals[f'{n}-B{b}'] for n in archive]
        funnel[str(b)]=dict(before_alignment=sum(not r['aligned'] for r in rows),
            alignment=sum(r['aligned'] for r in rows),tail=sum(r['observed_to_tail'] for r in rows),
            contacts=[sum(r['hit']==p for r in rows) for p in (0,1)],full50=sum(r['full50'] for r in rows),
            aligned_roles=sum(r['aligned'] and r['align_x'][0]>0>r['align_x'][1] for r in rows),
            contact_roles=sum(r['hit'] is not None and r['hit_x']*(1-2*r['hit'])>0 for r in rows))
    sub={n:vals[n+'-B4'] for n in archive if vals[n+'-B0']['hit']==1}
    assert len(sub)==14
    counts={k:sum((''.join('FR'[j] for j in range(2) if r['mins'][j]<50) or 'none')==k for r in sub.values()) for k in ['F','R','FR','none']}
    out=dict(status='PASS_INDEPENDENT_CHECKER_AUDIT',actor_gate='NO-GO',data_role='seen TRAIN and software controls',
            pair_decisions=pair_decisions,certificates=geom,static_calls=len(log),physics=0,
            static_cards=len(geom),episodes=len(vals),controls=len(ds),cold_records=vals,
            summary=funnel,rear_to_b4_breaches=counts,projection_or_gap_max_abs=err,support_max_abs=diff,
            raw_hashes=len(reg['raw']),entry_sha=x.sha(O/'ENTRY.json'),events_sha=x.sha(O/'EVENTS.json'),
            resources=g.stats(),**x.identity(),**x.BASE)
    x.write(O/'INDEPENDENT.json',out)
    print(json.dumps([funnel,counts,err,diff,g.stats()]))


if __name__=='__main__':
    with x.locked(),ExitStack() as stack:
        g=x.Guard()
        r=x.read(O/'EVENTS.json')
        proc=Path('/proc')/str(r['pid'])/'stat'
        assert not proc.exists() or int(proc.read_text().rsplit(')',1)[1].split()[19])!=r['ticks']
        x.write(O/'COLD_START.json',dict(**x.identity(),events=x.sha(O/'EVENTS.json')))
        log=[]
        try:
            import mujoco
            def blocked(*a,**kw):
                raise RuntimeError('integration disabled')
            for fn in ('mj_step','mj_step1','mj_step2'):
                stack.enter_context(patch.object(mujoco,fn,blocked))
            audit(g,log)
        except Exception:
            x.write(O/'FAILED_cold.json',dict(trace=traceback.format_exc(),static_attempts=log,**x.identity(),**x.BASE))
            raise
