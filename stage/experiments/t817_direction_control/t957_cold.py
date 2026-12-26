"""Reverse-order cold ledger check with a second constructor for the frozen mean."""
from contextlib import ExitStack
import sys,math
import numpy as np

def episode(m,L,d,j,row,proof):
    key,arm=d['jobs'][j];c=d['cards'][key]
    slot='measure/slot'+str(j%16)
    ep=m.OUT/slot/str(j//16)
    assert row==m.end(slot)[str(j//16)]==m.read(ep/'DONE.json')
    assert (row['key'],row['arm'])==(key,arm)
    assert m.read(ep/'ATTEMPT.json')==dict(key=key,arm=arm,cap=c['limit'])
    assert set(row['hashes'])=={'trace.npz','steps.u8','physics.f64','ATTEMPT.json'}
    for name,h in row['hashes'].items():assert m.fixed.sha(ep/name)==h
    with np.load(ep/'trace.npz',allow_pickle=False) as f:z=dict(f)
    a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17);n=len(a)
    assert 0<n<=15000 and n==row['steps'] and n*.002==row['seconds']
    assert (ep/'steps.u8').read_bytes()==b'1'*n and np.isfinite(a).all()
    assert not a[:-1,3:7].any() and np.array_equal(a[-1,3:7],z['flags'])
    assert np.array_equal(a[:,6],np.abs(a[:,:2]).max(axis=1)>7.5) and bool(a[-1,5])==(n==15000)
    delta=a[:,:2]-z['goal']
    dist=np.hypot(*delta.T)
    assert np.array_equal(a[:,4],dist<=.2) and bool(a[-1,3])==bool(row['contacts'])
    assert np.array_equal(z['goal'],c['goal'])
    assert np.array_equal(a[-1,:3],z['last']) and np.array_equal(z['poses'][1:],a[99:-1:100,:3])
    x,u,pos=z['states'],z['actions'],z['poses']
    assert len(x)==len(u)==len(pos)==row['decisions']==(n+99)//100
    assert np.all(x[:,:48]==1.) and np.all(z['ids']==-1) and not row['seen']
    assert np.isfinite(x).all() and np.max(abs(u))<=1. and np.array_equal(u[:-1],x[1:,117:119])
    v=proof[key]
    assert pos[0].tolist()==v['reset']['actual_execution_pose']
    for k,val in m.fixed.reset_values(x[0],z['initial'],v['reset']['scene_sha256'],z['goal']).items():
        assert v['reset'][k]==val
    expected=next(v for v,k in [('collision',3),('boundary',6),('arrival',4),('timeout',5)] if a[-1,k])
    assert row['outcome']==expected
    assert np.all(a[:,7:]==np.array([[34+3*i,37] for i in range(5)]).reshape(10))
    goal=(z['goal']-pos[:,:2])@np.array([1,1j])*np.exp(-1j*pos[:,2])
    err=np.abs(goal-10.*(x[:,51].astype(float)+1j*x[:,52].astype(float)))
    assert err.max()<1.e-6 and abs(abs(goal[0])-c['radius'])<1.e-10
    assert abs(np.angle(goal[0])-math.radians(c['sign']*c['bearing']))<1.e-10
    if arm=='lock':
        assert np.all(u==np.array([1.,c['sign']]))
    else:
        assert v['first']==u[0].tolist()
        actor=m.prev.old.Actor(L,'ref',None,None,d)
        for k,packet in enumerate(x):
            m.guard()
            assert np.array_equal(actor.command(k,packet,None,None),u[k]),(key,k)
    i=int(dist.argmin())
    assert abs(math.dist(a[i,:2],c['goal'])-dist[i])<1e-10
    margin=float(dist[-1]-dist[i])
    r={k:row[k] for k in ('key','arm','outcome','decisions','steps','contacts')}
    r.update(slot=c['slot'],family=c['family'],sign=c['sign'],radius=c['radius'],
        straight_miss=abs(float(goal[0].imag)),closest=float(dist[i]),closest_s=(i+1)*.002,
        terminal=float(dist[-1]),away=bool(expected=='timeout' and margin>=.05),
        packet_error=float(err.max()),first=u[0].tolist(),toward90=int((c['sign']*u[:,1]>=.9).sum()),
        first5_mean=float(c['sign']*u[:25,1].mean()),near_saturation=int((np.abs(u[:,1])>=.9).sum()))
    return r,z

def audit(m,work,d):
    proof=m.end('verify');meta=m.end('measure')
    assert proof==m.end('zero') and len(proof)==32 and len(meta)==len(d['jobs'])==48
    assert len(list((m.OUT/'measure').rglob('ATTEMPT.json')))==48
    rows={};pairs={};inputs={}
    with ExitStack() as stack:
        L,_=m.l.bind(stack,work,14);sys.argv[1]='audit'
        for j in range(47,-1,-1):
            m.guard()
            r,z=episode(m,L,d,j,meta[j],proof)
            rows[j]=r;inputs[j]=z
    for i in range(16):
        m.guard()
        a,b,c=[inputs[i+offset] for offset in [0,16,32]]
        assert np.array_equal(a['poses'][0,:2],b['poses'][0,:2]) and np.array_equal(a['goal'],b['goal'])
        assert abs(abs(a['poses'][0,2]-b['poses'][0,2])-math.radians(28.))<1e-11
        assert np.array_equal(b['initial'],c['initial']) and np.array_equal(b['goal'],c['goal'])
        n=min(len(b['actions']),len(c['actions']))
        ix=np.flatnonzero((b['actions'][:n]!=c['actions'][:n]).any(axis=1))
        k=int(ix[0]) if len(ix) else n
        assert np.array_equal(b['states'][:k+1],c['states'][:k+1])
        win=[rows[i+offset]['outcome']=='arrival' for offset in [0,16,32]]
        pairs[str(i)]=dict(small=win[0],large=win[1],lock=win[2],first_difference=k if len(ix) else None)
    groups={}
    for arm in ('small','large','lock'):
        s=[r for r in rows.values() if r['arm']==arm]
        assert len(s)==16
        groups[arm]=dict(n=len(s),steps=sum(r['steps'] for r in s),away=sum(r['away'] for r in s),
            **{q:sum(r['outcome']==q for r in s) for q in ('arrival','collision','timeout','boundary')})
    loss=[i for i,r in pairs.items() if r['small'] and not r['large']]
    gain=[i for i,r in pairs.items() if not r['small'] and r['large']]
    recovered=[i for i,r in pairs.items() if not r['large'] and r['lock']]
    clean=all(not v['collision'] and not v['boundary'] for v in groups.values())
    replicated=clean and groups['small']['arrival']>=14 and len(loss)>=6 and not gain and len({int(i)//2 for i in loss})>=3
    branch='inconclusive'
    if replicated:
        branch='command_gap' if len(recovered)>=2 else 'early_alignment'
    elif clean and groups['large']['arrival']>=14:branch='history_or_encounter'
    assert sum(g['steps'] for g in groups.values())<=d['maximum']
    return dict(state='AUDIT_PASS',missing=0,physics=sum(g['steps'] for g in groups.values()),
        actor_updates=0,optimizer=0,global_panel=False,crowd_case=False,eligible=False,
        decision_checks=sum(r['decisions'] for r in rows.values()),
        actor_replays=sum(r['decisions'] for r in rows.values() if r['arm']!='lock'),
        groups=groups,pairs=pairs,loss=loss,gain=gain,recovered=recovered,branch=branch,
        rows=[rows[j] for j in range(48)])
