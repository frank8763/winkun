"""Registered Stage-only single-actor training pilot. Separate native, optimizer and audit roles."""
from pathlib import Path
import os,sys,time,math,shutil,fcntl,traceback,hashlib,json
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t905_panel as t
import t899_mit as scene
import t913_policy as net
from t905_panel import base,core,fixed,side,leases,read,write
HERE=Path(__file__).resolve()
PROTO=base.DOC/'T913_DYNAMIC_PILOT_PROTOCOL.md'
AUTH=base.DOC/'T913_DYNAMIC_PILOT_AUTHORIZATION.json'
OUT=fixed.RUNS/'t913_dynamic'
SIGNAL=fixed.RUNS/'t912_signal'
ROLES=['prepare','zero','verify','train','fit','test','audit','close']
CPU=14
start=time.monotonic()
last=wait=0.
def guard(*args,**kwargs):
    global last,wait
    assert time.monotonic()-start<1800 and not (OUT/'STOP').exists()
    if time.monotonic()-last<.05:return
    assert os.sched_getaffinity(0)=={CPU}
    while CPU not in leases.resource_sample()[0]:
        assert wait<1200 and time.monotonic()-start<1800
        time.sleep(.5);wait+=.5
    last=time.monotonic()
    assert shutil.disk_usage(fixed.ROOT).free>40*2**30

def cards():
    out={}
    for group,(x,y,sign) in enumerate([(-2.71,-2.14,1),(-3.31,2.14,-1),(-1.83,.67,1)]):
        for i,kind in enumerate(['head','away','cross','follow' if group<2 else 'cross_other']):
            k=('train' if group<2 else 'hold')+str(group)+'_'+kind
            ox,oy,dx,dy,speed={
              'head':(2.03,.10*sign,-1.,.10*sign,.15),'away':(2.03,.10*sign,5.,.10*sign,.15),
              'cross':(1.,1.32*sign,1.,-1.32*sign,.16),'follow':(1.,.32*sign,3.,.32*sign,.073),
              'cross_other':(1.24,-1.38,1.24,1.38,.14)}[kind]
            if group==2:ox+=.11;dx+=.11
            motion=dict(moving_geom=scene.POST,radius_m=.235,origin_xy=[x+ox,y+oy],dest=[x+dx,y+dy],speed=speed)
            out[k]=dict(pose=[x,y,0.],goal=[x+1.67,y],motion=motion,limit=10000,
                        seed=7314100+group*10+max(1,i) if group<2 else None)
    return out

def register():
    assert not OUT.exists() and not AUTH.exists()
    t.check_receipt(SIGNAL/'LOCAL_READBACK.json')
    assert read(SIGNAL/'cold.json')['state']=='COLD_PASS'
    for f in SIGNAL.glob('*_START.json'):
        q=read(f);assert fixed.base.service.startticks(q['pid'])!=q['ticks']
    c=cards()
    pins=dict(read(scene.DESIGN)['inputs'])
    files=[HERE,Path(net.__file__),PROTO,scene.ENTRY,scene.DESIGN,scene.OBS,side.ENTRY,side.DESIGN,core.ENTRY,
           core.PARENT,core.trial.DESIGN,t.ENTRY,Path(t.eq.__file__),Path(base.ref.__file__),Path(base.__file__),
           Path(leases.__file__),SIGNAL/'LOCAL_READBACK.json',SIGNAL/'cold.json']
    for f in files:
        key=base.pin(f)
        if key in pins:assert pins[key]==fixed.sha(f)
        pins[key]=fixed.sha(f)
    endpoints=[]
    for src in [side.DESIGN,scene.DESIGN]:
        for v in read(src)['cards'].values():
            if 'job' in v:endpoints.extend([v['job']['fullfield_start_pose'][:2],v['job']['fullfield_goal_xy']])
            else:endpoints.extend([v['pose'][:2],v['goal']])
    for v in read(core.trial.DESIGN)['roots'].values():endpoints.extend([v['reset']['actual_execution_pose'][:2],v['reset']['goal_xy']])
    gap=min(math.dist(a,b) for v in c.values() for a in [v['pose'][:2],v['goal']] for b in endpoints)
    assert gap>1e-6 and len(c)==12
    d=dict(inputs=pins,cards=c,roles=ROLES,baseline=read(side.DESIGN)['policy'],min_endpoint_gap=gap,
           maximum=280000,limit=28,arms=net.ARMS,updates=[80,128,16],candidate='history_safe')
    leases.verify_inputs(d);guard()
    write(AUTH,d);OUT.mkdir()
    print('registered',gap,flush=True)

def end(role):
    p=OUT/role
    a=read(p/'START.json')
    assert a['auth']==fixed.sha(AUTH) and fixed.base.service.startticks(a['pid'])!=a['ticks']
    assert read(p/'END.json')['state']=='PASS'
    return read(p/'RESULT.json')

def jobs(d,role):
    if role in ('zero','verify'):return [('T895',k) for k in d['cards']]
    if role=='train':return [('T895',k) for k in d['cards'] if k.startswith('train')]
    assert role=='test'
    return [(a,k) for a in ['T895',*net.ARMS] for k in d['cards'] if k.startswith('hold')]

def loadrows(role):
    meta=end(role)
    traces=[]
    for row in meta:
        p=OUT/role/row['id']
        assert read(p/'DONE.json')==row
        for f,h in row['hashes'].items():assert fixed.sha(p/f)==h
        with np.load(p/'trace.npz',allow_pickle=False) as z:traces.append(dict(z))
    return traces

def outcome(flags):
    assert any(flags)
    return next(k for k,f in zip(('collision','boundary','arrival','timeout'),[flags[0],flags[3],flags[1],flags[2]]) if f)

def native(work,d,role,L,N,stack):
    import mujoco as mj
    probe=role in ('zero','verify')
    if probe:
        for f in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,f,base.core.forbid))
    stack.enter_context(patch.object(base.ref,'motion_xy',scene.xy))
    guard()
    N.start(6,time.time()+1790);stack.callback(N.close)
    guard()
    data=[];w=None
    if role=='test':
        assert fixed.sha(OUT/'fit/weights.npz')==end('fit')['weights']
        with np.load(OUT/'fit/weights.npz',allow_pickle=False) as a:w=dict(a)
    proof={} if probe else end('zero')
    if not probe:assert proof==end('verify')
    resets={}
    q=net.make(L,'T895',None)
    for i,(arm,k) in enumerate(jobs(d,role)):
        guard()
        folder=work/str(i);folder.mkdir()
        c=d['cards'][k]
        write(folder/'ATTEMPT.json',dict(arm=arm,key=k,seed=c['seed'],limit=0 if probe else 10000))
        s,v=scene.opened(d,k,N.worker,guard,folder)
        try:
            post=base.ref.MovingCylinder(s.env,c['motion'],mj)
            post.check_readback(s.env.data,0)
            a,hits=base.ref.exposure(post);base.equal(a,s.packet()[:48])
            assert hits.any() and not s.steps
            if probe:
                base.set_stream(q,None)
                with L.torch.no_grad():u=q.step(L.torch.from_numpy(s.packet()[None]),None)[0][0].tolist()
                resets[k]=dict(reset=v,first=u)
                continue
            assert v==proof[k]['reset']
            actor=q if arm=='T895' else net.make(L,arm,w)
            with (folder/'steps.u8').open('xb',buffering=0) as ledger,(folder/'physics.f64').open('xb') as phys:
                z=base.collect(s,actor,L,c['seed'],10000,guard,ledger,phys,c['motion'],([-7.5]*2,[7.5]*2))
            with (folder/'trace.npz').open('xb') as f:np.savez_compressed(f,**z)
            rec=dict(id=str(i),key=k,arm=arm,steps=s.steps,outcome=outcome(z['flags']),clock=s.env.data.time,
                     hashes={n:fixed.sha(folder/n) for n in ('trace.npz','physics.f64','steps.u8','ATTEMPT.json')})
            write(folder/'DONE.json',rec);data.append(rec)
            print(role,i,arm,k,s.steps,rec['outcome'],flush=True)
            assert rec['outcome']!='boundary' and abs(s.steps*.002-s.env.data.time)<1e-8
        finally:s.close()
    if probe:
        for k in resets:
            if k.endswith('_head'):assert resets[k]==resets[k.replace('_head','_away')]
        if role=='verify':assert resets==end('zero')
        return resets
    return data

def train(work,L):
    rows=loadrows('train')
    assert len(rows)==8
    for i in [0,4]:
        assert np.array_equal(rows[i]['actions'][0],rows[i+1]['actions'][0])
    w,info=net.fit(L,rows,guard)
    with (work/'weights.npz').open('xb') as f:np.savez(f,**w)
    return dict(weights=fixed.sha(work/'weights.npz'),info=info)

def audit(d,L):
    trainrows=loadrows('train')
    test=loadrows('test')
    assert len(trainrows)==8 and len(test)==20
    w,info=net.fit(L,trainrows,guard,True)
    old=end('fit')
    assert fixed.sha(OUT/'fit/weights.npz')==old['weights']
    with np.load(OUT/'fit/weights.npz') as weights:
        for k in w:np.testing.assert_allclose(weights[k],w[k],rtol=0,atol=1e-10)
        w=dict(weights)
    stats={};total=0
    proofs=end('verify')
    for role,records in [('train',trainrows),('test',test)]:
        for i,((arm,k),z,row) in enumerate(zip(jobs(d,role),records,end(role),strict=True)):
            guard()
            c=d['cards'][k];ep=OUT/role/str(i)
            assert (row['id'],row['arm'],row['key'])==(str(i),arm,k)
            a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,9)
            n=len(a);total+=n
            assert 0<n<=10000 and n==row['steps']==z['counts'].sum()
            assert (ep/'steps.u8').read_bytes()==bytes([1])*n and np.isfinite(a).all()
            assert not a[:-1,3:7].any() and np.array_equal(a[-1,3:7],z['flags'])
            assert np.abs(a[:,:2]).max()<7.5
            assert np.array_equal(a[99:-1:100,:3],z['poses'][1:]) and np.array_equal(a[-1,:3],z['last_pose'])
            assert np.allclose(z['poses'][0],c['pose']) and np.array_equal(z['goal'],c['goal'])
            np.testing.assert_allclose(a[:,7:],scene.positions(c['motion'],np.arange(1,n+1)),rtol=0,atol=1e-11)
            col,arr,to,bound=map(bool,a[-1,3:7])
            assert not bound and (col or arr or to) and (not to or n==10000)
            assert col==bool(z['contacts'].size) and (not col or scene.POST in z['contacts'])
            assert arr==(np.linalg.norm(a[-1,:2]-c['goal'])<=.20)
            verdict='collision' if col else 'arrival' if arr else 'timeout'
            assert verdict==row['outcome']
            rs=proofs[k]['reset']
            for fld,vec in [('integration_sha256',z['initial']),('initial120_sha256',z['states'][0])]:
                assert hashlib.sha256(vec.tobytes()).hexdigest()==rs[fld]
            assert str(z['scene'])==rs['scene_sha256']
            assert np.array_equal(z['states'][1:,117:119],z['actions'][:-1])
            q=net.make(L,arm,w);base.set_stream(q,c['seed']);h=None
            with L.torch.no_grad():
                for j,x in enumerate(z['states']):
                    guard()
                    u,_,h,_=q.step(L.torch.from_numpy(x[None]),h)
                    assert np.array_equal(u[0].numpy(),z['actions'][j])
                    for f,g in [('location','locations'),('raw','raw_actions')]:
                        assert np.array_equal(q.tape[-1][g],z[f][j])
            if c['seed'] is not None:
                expected=z['location']+.05*np.random.default_rng(c['seed']).normal(size=z['raw'].shape)
                np.testing.assert_allclose(expected,z['raw'],atol=1e-12,rtol=0)
            else:stats.setdefault(arm,[]).append(verdict)
    assert total<=d['maximum']
    measure=net.metrics(test[:4],w,True)
    baseout,proposed=stats['T895'],stats[d['candidate']]
    risk_ok=0<measure['positive']<measure['valid'] and measure['history']<measure['frame']
    accepted=risk_ok and info['history_safe']['multiplier']>0 and info['cost_effect']>0 and proposed.count('arrival')>baseout.count('arrival') and proposed.count('collision')<baseout.count('collision') and proposed.count('timeout')<=baseout.count('timeout') and all(v!='arrival' or u=='arrival' for v,u in zip(baseout,proposed))
    return dict(state='AUDIT_PASS',physics=total,holdout=stats,missing=0,risk=measure,eligible=bool(accepted),training=info)

def run(role):
    guard()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d);guard()
    assert d['cards']==cards() and d['roles']==ROLES
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        t.receipt([AUTH,PROTO,HERE,Path(net.__file__),*sorted(f for f in OUT.rglob('*') if f.is_file())],OUT/'LOCAL_READBACK.json')
        print(end('audit'));return
    work=OUT/role;work.mkdir()
    write(work/'START.json',dict(pid=os.getpid(),ticks=fixed.base.service.startticks(os.getpid()),auth=fixed.sha(AUTH)))
    try:
        with ExitStack() as stack:
            write(work/'INPUT_CONTRACT.json',dict(tasks={}))
            sys.path.insert(0,str(base.ref.GEOMETRY.parent))
            sys.argv[:]=[str(HERE),'worker',work.name,str(CPU)]
            (work/'LEASE_14.u8').write_bytes(bytes([CPU]))
            core.rr.folder=lambda n:work
            C,L,N,_=core.rr.live_bind(stack,CPU)
            C.OUT=C.DOC=work
            guard()
            if role in ['fit','audit']:
                if role=='audit':sys.argv[1]='audit'
                result=train(work,L) if role=='fit' else audit(d,L)
            else:
                fixed.base.frozen_native_setup.install(None)
                result=native(work,d,role,L,N,stack)
            guard()
        assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<127*2**20
        write(work/'RESULT.json',result)
        write(work/'END.json',dict(state='PASS',seconds=time.monotonic()-start,wait=wait))
        print(role,'PASS',flush=True)
    except BaseException:
        write(work/'FAILED.json',dict(error=traceback.format_exc(),recorded_steps=sum(p.stat().st_size for p in work.rglob('steps.u8'))))
        raise

if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ROLES
    guard()
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(sys.argv[1])
