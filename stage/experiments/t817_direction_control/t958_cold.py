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
    assert v[arm]==u[0].tolist()
    actor=m.prev.old.Actor(L,'ref',None,None,d)
    for k,packet in enumerate(x):
        m.guard()
        orig=actor.command(k,packet,None,None)
        assert u[k,1]==orig[1]
        expected_drive=float(orig[0])
        if arm=='slow' and orig[0]>0:
            alpha=math.atan2(float(packet[52]),float(packet[51]))
            expected_drive*=1.-.5*abs(math.sin(alpha))
        assert abs(float(u[k,0])-expected_drive)<2e-7,(key,arm,k)
    travel=np.cumsum(np.linalg.norm(np.diff(np.vstack((pos[0,:2],a[:,:2])),axis=0),axis=1))
    idx=np.flatnonzero(travel>=.5)
    turn=None;half=None;offset=None
    if len(idx):
        b=int(idx[0]);half=(b+1)*.002
        turn=c['sign']*math.remainder(float(a[b,2]-pos[0,2]),math.tau)
        offset=abs(float((complex(*(z['goal']-a[b,:2]))*np.exp(-1j*a[b,2])).imag))
    i=int(dist.argmin())
    assert abs(math.dist(a[i,:2],c['goal'])-dist[i])<1e-10
    margin=float(dist[-1]-dist[i])
    r={k:row[k] for k in ('key','arm','outcome','decisions','steps','contacts')}
    r.update(slot=c['slot'],family=c['family'],sign=c['sign'],radius=c['radius'],
        straight_miss=abs(float(goal[0].imag)),closest=float(dist[i]),closest_s=(i+1)*.002,
        terminal=float(dist[-1]),away=bool(expected=='timeout' and margin>=.05),
        packet_error=float(err.max()),first=u[0].tolist(),toward90=int((c['sign']*u[:,1]>=.9).sum()),
        first5_mean=float(c['sign']*u[:25,1].mean()),near_saturation=int((np.abs(u[:,1])>=.9).sum()))
    r.update(at_half_s=half,turn_rad=turn,side_m=offset,travel=float(travel[-1]))
    return r,z

def audit(m,work,d):
    proof=m.end('verify');meta=m.end('measure')
    assert proof==m.end('zero') and len(proof)==32 and len(meta)==len(d['jobs'])==64
    assert len(list((m.OUT/'measure').rglob('ATTEMPT.json')))==64
    rows={};pairs={};inputs={}
    with ExitStack() as stack:
        L,_=m.l.bind(stack,work,14);sys.argv[1]='audit'
        for j in range(63,-1,-1):
            m.guard()
            r,z=episode(m,L,d,j,meta[j],proof)
            rows[j]=r;inputs[j]=z
    groups={}
    for tag,base in [('A',0),('B',32)]:
        for j in range(base,base+16):
            p,q=inputs[j],inputs[j+16]
            assert np.array_equal(p['initial'],q['initial']) and np.array_equal(p['states'][0],q['states'][0])
            assert p['actions'][0,1]==q['actions'][0,1] and p['actions'][0,0]>q['actions'][0,0]
            r,s=rows[j],rows[j+16]
            assert r['key']==s['key']
            ok=r['at_half_s'] is not None and s['at_half_s'] is not None
            pairs[r['key']]=dict(gain=r['outcome']!='arrival' and s['outcome']=='arrival',
                loss=r['outcome']=='arrival' and s['outcome']!='arrival',
                approach_gain=r['closest']-s['closest'],half_delay=s['at_half_s']-r['at_half_s'] if ok else None,
                turn_gain=s['turn_rad']-r['turn_rad'] if ok else None,side_gain=r['side_m']-s['side_m'] if ok else None)
        for arm in ('ref','slow'):
            subset=[r for r in rows.values() if r['arm']==arm and r['key'][0]==tag]
            assert len(subset)==16
            groups[tag+'_'+arm]=dict(n=16,steps=sum(r['steps'] for r in subset),away=sum(r['away'] for r in subset),
              **{q:sum(r['outcome']==q for r in subset) for q in ('arrival','collision','timeout','boundary')})
    good=[k for k,r in pairs.items() if k.startswith('B') and r['gain']]
    bad=[k for k,r in pairs.items() if r['loss']]
    slow=[v for k,v in pairs.items() if k[0]=='B' and v['half_delay'] is not None and v['half_delay']>=.2]
    clean=not any(g['collision']+g['boundary'] for g in groups.values())
    passed=clean and len(slow)>=12 and len(set(int(k[1:])//2 for k in good))>=2 and not bad and groups['A_slow']['arrival']==16
    assert sum(g['steps'] for g in groups.values())<=d['maximum']
    return dict(state='AUDIT_PASS',missing=0,physics=sum(g['steps'] for g in groups.values()),
        actor_updates=0,optimizer=0,global_panel=False,crowd_case=False,eligible=False,
        decision_checks=sum(r['decisions'] for r in rows.values()),groups=groups,pairs=pairs,
        gained_large=good,lost=bad,slower_large=len(slow),mechanism=passed,rows=[rows[j] for j in range(64)])
