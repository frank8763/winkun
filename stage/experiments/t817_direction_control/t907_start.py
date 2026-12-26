"""Test steering headroom during an initially obstructed interval, once."""
from pathlib import Path
from unittest.mock import patch
import fcntl, hashlib, json, os, sys, time
import numpy as np
import t905_panel as chain
from t905_panel import eq, base, core, side, leases, fixed, read, write

ENTRY=Path(__file__).resolve()
PROTOCOL=base.DOC/'T907_START_PROTOCOL.md'
PRE=base.DOC/'T907_START_PREFLIGHT.json'
DESIGN=base.DOC/'T907_START_DESIGN.json'
OUT=fixed.RUNS/'t907_start'
R=side.RADIUS
ARM='start907'
assert __debug__

def policy():
    return hashlib.sha256(json.dumps(dict(parent=read(side.DESIGN)['policy'],code=fixed.sha(ENTRY),
            radius=R,arm=ARM),sort_keys=True).encode()).hexdigest()

def register():
    assert not PRE.exists() and not DESIGN.exists() and not OUT.exists()
    assert not list(base.BASE.glob('t907_start_panel_*')) and not list(base.DOC.glob('T907_START_PANEL*AUTHORIZATION*'))
    actor=read(side.DESIGN)
    files=[ENTRY,PROTOCOL,side.DESIGN,side.ENTRY,chain.ENTRY,Path(eq.__file__),eq.loader.DESIGN]
    for folder in ('t905_report','t906_author'):
        index=fixed.RUNS/folder/'LOCAL_READBACK.json'
        chain.check_receipt(index)
        files.append(index)
    pins=side.pins_for(actor,side.OUT,files)
    rows=[]
    for n in actor['order']:
        folder=base.BASE/n
        audit,_=side.checked(folder)
        for i,j in enumerate(actor['blocks'][n]):
            trace=folder/f'roll_{i}/ep_00/trace.npz'
            p=folder/f'READY_{8+i}.json'
            pins[base.pin(trace)]=fixed.sha(trace)
            pins[base.pin(p)]=fixed.sha(p)
            r=audit['rows'][i]
            assert r['task']==j['task'] and r['environment']==j['environment'] and r['policy']==actor['policy']
            rows.append(dict(job=dict(j,arm=ARM),trace=base.pin(trace),reset=read(p)['resets'][str(i)],
                             old=r['outcome'],steps=r['steps']))
    assert len(rows)==48 and len({(r['job']['environment'],r['job']['task']) for r in rows})==48
    assert sum(r['job']['limit'] for r in rows)==2921200
    leases.verify_inputs(dict(inputs=pins))
    write(PRE,dict(inputs=pins,policy=policy(),parent=actor['policy'],rows=rows,physics=0,optimizer=0))
    OUT.mkdir()

def active(prev,ranges):
    return prev and float(ranges.min())<R

def attach(L,q):
    previous,reset=q.location,q.reset_noise
    enabled=True
    history=[]
    def clear():
        nonlocal enabled
        reset()
        enabled=True
        history.clear()
    def location(h,n):
        nonlocal enabled
        mu=previous(h,n)
        obs=n*q.scale+q.mean
        rays=6*obs[0,8:40].clamp(0.,1.)
        enabled=active(enabled,rays)
        out=mu.clone() if enabled else mu
        if enabled:out[0,1]=L.torch.sign(mu[0,1])
        if sys.argv[1]=='audit':
            x=obs[0].detach().numpy()
            expected=(not history or history[-1]) and all(6*min(1.,max(0.,float(a)))<R for a in x[8:40])
            assert enabled==expected and float(out[0,0])==float(mu[0,0])
            assert float(out[0,1])==(np.sign(float(mu[0,1])) if expected else float(mu[0,1]))
        history.append(enabled)
        return out
    q.location,q.reset_noise,q.start_history=location,clear,history
    ident=policy()
    q.phash=lambda:ident
    return q

def actor(L):
    q=eq.restored_model(L,'initial')
    assert q.phash()==read(PRE)['parent']
    return attach(L,q)

def verify_packet(L,q,r):
    base.set_stream(q,None)
    with np.load(fixed.ROOT/r['trace']) as z,L.torch.no_grad():
        x=z['states'][0]
        on=bool(np.min(np.clip(x[8:40].astype(float),0,1))*6<R)
        a=q.step(L.torch.from_numpy(x[None]),None)[0][0].numpy()
        expect=z['actions'][0].copy()
        if on:expect[1]=np.sign(z['location'][0,1])
        base.equal(a,expect)
        assert q.start_history==[on]
    base.set_stream(q,None)
    assert not q.start_history
    return dict(on=on,first=a.tolist(),policy=q.phash())

def preflight(role):
    start=time.monotonic()
    spec=read(PRE)
    leases.verify_inputs(spec)
    sys.path.insert(0,str(base.ref.GEOMETRY.parent))
    sys.path.insert(0,str(ENTRY.parent.parent/'t786_ppo_retention_baseline'))
    import t786_learner as L
    chain.guard()
    assert not active(True,np.array([R])) and not active(False,np.array([0.]))
    assert active(True,np.array([R/2]))
    checked=[]
    with patch.object(sys,'argv',[str(ENTRY),'worker' if role=='first' else 'audit']),L.torch.no_grad():
        from types import SimpleNamespace
        stub=SimpleNamespace(location=lambda h,n:h,reset_noise=lambda:None,scale=1.,mean=0.)
        test=attach(L,stub)
        for angle in [-.2,0.,.2]:
            test.reset_noise()
            mu=L.torch.tensor([[.4,angle]],dtype=L.torch.float64)
            for d,target in ((.1,np.sign(angle)),(1.,angle),(.1,angle)):
                out=test.location(mu,L.torch.full((1,120),d/6,dtype=L.torch.float64))
                assert float(out[0,1])==target and float(out[0,0])==.4
        q=actor(L)
        for r in spec['rows']:
            chain.guard()
            rec=verify_packet(L,q,r)
            assert rec['policy']==spec['policy']
            count=0
            if not rec['on']:
                h=None
                with np.load(fixed.ROOT/r['trace']) as z:
                    states,actions,loc,raw=(z[k] for k in ('states','actions','location','raw'))
                    for i,x in enumerate(states):
                        if i%64==0:chain.guard()
                        a,_,h,_=q.step(L.torch.from_numpy(x[None]),h)
                        base.equal(a[0].numpy(),actions[i])
                        base.equal(q.tape[-1]['locations'],loc[i])
                        base.equal(q.tape[-1]['raw_actions'],raw[i])
                        assert not q.start_history[-1]
                        count+=1
            checked.append(dict(rec,decisions=count))
    assert time.monotonic()-start<300 and sum(r['decisions'] for r in checked)<=48*838
    result=dict(state='PASS',rows=checked,physics=0,optimizer=0,source=fixed.sha(PRE))
    write(OUT/f'{role}.json',result)
    if role=='cold':
        assert result==read(OUT/'first.json')
        chain.receipt([ENTRY,PROTOCOL,PRE,OUT/'first.json',OUT/'cold.json'],OUT/'PREFLIGHT_READBACK.json')
    print(role,'verified',sum(x['decisions'] for x in checked),'new native needed',sum(x['on'] for x in checked),flush=True)

def design():
    spec=read(PRE)
    leases.verify_inputs(spec)
    receipt=OUT/'PREFLIGHT_READBACK.json'
    chain.check_receipt(receipt)
    cold=read(OUT/'cold.json')
    selected=[r['job'] for r,x in zip(spec['rows'],cold['rows'],strict=True) if x['on']]
    assert selected and len(selected)%2==0
    for a,b in zip(selected[::2],selected[1::2],strict=True):
        assert a['task']==b['task'] and (a['environment'],b['environment'])==chain.ENVS
    pins=dict(spec['inputs'])
    for f in (PRE,receipt,OUT/'first.json',OUT/'cold.json'):pins[base.pin(f)]=fixed.sha(f)
    blocks={f't907_start_panel_{i//6:02d}':selected[i:i+6] for i in range(0,len(selected),6)}
    cards=read(side.DESIGN)['cards']
    write(DESIGN,dict(roots={},cards=cards,inputs=pins,blocks=blocks,order=list(blocks),policy=policy(),
                       max_physics=sum(j['limit'] for j in selected)))
    print('registered',len(selected),'selected',flush=True)

def reference(j):
    return next((r,p) for r,p in zip(read(PRE)['rows'],read(OUT/'cold.json')['rows'],strict=True) if j==r['job'])

def model(L,j,full=False):
    assert not full
    q=actor(L)
    r,p=reference(j)
    assert p['on'] and dict(verify_packet(L,q,r),decisions=0)==p
    if sys.argv[1]=='worker':
        n,slot=sys.argv[2],int(sys.argv[3])
        assert read(DESIGN)['blocks'][n][slot-8]==j
        write(base.BASE/n/f'PROOF_{slot}.json',dict(pid=os.getpid(),job=j,proof=p))
    return (q,)

def paired(n):
    d=read(DESIGN)
    cfg=read(fixed.authorization(n))
    folder=base.BASE/n
    for i,j in enumerate(d['blocks'][n]):
        r,p=reference(j)
        ready=read(folder/f'READY_{8+i}.json')
        assert ready['resets'][str(i)]==r['reset'] and r['reset']['native_steps']==0
        assert read(folder/f'PROOF_{8+i}.json')==dict(pid=ready['pid'],job=j,proof=p)
        assert cfg['row_ids'][i]==chain.row_id(n,i,j)

def run(mode,args):
    d=read(DESIGN)
    names=d['order']
    core.NAMES=names
    core.configure()
    base.ENTRY=leases.ENTRY=ENTRY
    base.DESIGN=DESIGN
    leases.checked_mask=side.recovery.mask_snapshot
    if mode=='execute':
        for n in names:
            chain.guard()
            assert not (base.BASE/n).exists() and not fixed.authorization(n).exists()
            base.execute(n)
            a,p=side.checked(base.BASE/n)
            paired(n)
            chain.complete(a,p,d['blocks'][n])
            for i,row in enumerate(a['rows']):
                j=d['blocks'][n][i]
                spec=read(base.BASE/n/f'ATTEMPT_{i:02d}.json')
                assert spec==dict(id=chain.row_id(n,i,j),policy=d['policy'],spec=j)
                assert row['policy']==d['policy']
            print(n,'checked',a['physics'],[r['outcome'] for r in a['rows']],flush=True)
        return
    n=args[0]
    assert n in names
    if mode=='supervise':
        original=fixed.base.write
        def checked(path,data):
            if path.name=='GO.json':paired(n)
            original(path,data)
        with patch.object(fixed.base,'write',checked):sys.exit(leases.supervise(n))
    base.model=model
    base.source_model=lambda n,j:j
    if mode=='worker':
        slot,cpu,end=args[1:]
        j=d['blocks'][n][int(slot)-8]
        with patch.object(base,'DYNAMIC',[n] if j['environment']=='dynamic' else []):
            base.worker(n,int(slot),int(cpu),float(end))
    elif mode=='audit':
        paired(n)
        with patch.object(base,'review_episode',core.trial.evaluation_review):base.audit(n,int(args[1]))
    else:raise ValueError(mode)

def report():
    d=read(DESIGN)
    leases.verify_inputs(d)
    rows=[]
    files=[PRE,DESIGN,ENTRY,PROTOCOL,OUT/'PREFLIGHT_READBACK.json']
    fresh={}
    for n in d['order']:
        a,p=side.checked(base.BASE/n)
        chain.complete(a,p,d['blocks'][n])
        files.append(base.BASE/n/'LOCAL_READBACK.json')
        for i,r in enumerate(a['rows']):
            assert r['policy']==policy()
            fresh[r['task'],r['environment']]=dict(outcome=r['outcome'],steps=r['steps'],trace=base.pin(base.BASE/n/f'roll_{i}/ep_00/trace.npz'))
    for r,x in zip(read(PRE)['rows'],read(OUT/'cold.json')['rows'],strict=True):
        j=r['job']
        data=fresh.pop((j['task'],j['environment'])) if x['on'] else dict(outcome=r['old'],trace=r['trace'],steps=r['steps'])
        rows.append(dict(data,task=j['task'],environment=j['environment'],old=r['old'],new_native=x['on']))
    assert not fresh and len(rows)==48
    summary={}
    for e in chain.ENVS:
        b=[r for r in rows if r['environment']==e]
        assert len(b)==24 and sum(r['old']=='arrival' for r in b)==23
        summary[e]=dict(counts={s:sum(r['outcome']==s for r in b) for s in ('arrival','collision','timeout','boundary')},
                        gain=[r['task'] for r in b if r['old']!='arrival' and r['outcome']=='arrival'],
                        loss=[r['task'] for r in b if r['old']=='arrival' and r['outcome']!='arrival'])
    passed=all(not s['loss'] and s['counts']['collision']<=1 and not s['counts']['boundary'] for s in summary.values()) and any(s['gain'] for s in summary.values())
    steps=sum(r['steps'] for r in rows if r['new_native'])
    assert steps<=d['max_physics']
    write(OUT/'CHECKED_RESULTS.json',dict(state='CHECKED',rows=rows,summary=summary,passed=passed,steps=steps,missing=0,
          new_native=sum(r['new_native'] for r in rows),remote_readback=False))
    chain.receipt(files+[OUT/'CHECKED_RESULTS.json'],OUT/'LOCAL_READBACK.json')
    print(summary,flush=True)

if __name__=='__main__':
    mode,*args=sys.argv[1:]
    if mode in ('register','first','cold','design','report'):
        with (fixed.RUNS/'.stage_writer.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            chain.guard()
            if mode in ('first','cold'):preflight(mode)
            else:dict(register=register,design=design,report=report)[mode]()
    else:run(mode,args)
