"""Six fixed actuator traces on two new training-only reset cards."""
import fcntl, hashlib, math, os, shutil, sys, time, traceback
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import numpy as np
import t905_panel as t
import t899_mit as mit
import t909_motion as previous
import t904_reverse_native_zero as zero
from t905_panel import fixed, base, core, leases, read, write, side

HERE=Path(__file__).resolve()
DOC=base.DOC
PROTOCOL=DOC/'T910_DIRECT_PROTOCOL.md'
AUTH=DOC/'T910_DIRECT_AUTHORIZATION.json'
OUT=fixed.RUNS/'t910_direct'
ROLES={'prepare':14,'zero':14,'verify':15,'measure':14,'audit':15,'close':14}
JOBS=[(k,u) for k in 'AB' for u in (0,-1,1)]
START=time.monotonic()
last=paused=0.
assert __debug__

def guard(*args,**kwargs):
    global last,paused
    now=time.monotonic()
    assert now-START<180 and not (OUT/'STOP').exists()
    if kwargs.get('physical') and now-last<.05:return
    assert os.sched_getaffinity(0)=={cpu}
    while cpu not in leases.resource_sample()[0]:
        assert paused<60 and time.monotonic()-START<180
        time.sleep(.25)
        paused+=.25
    last=time.monotonic()
    assert shutil.disk_usage(fixed.ROOT).free>40*2**30
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<16*2**20

def prepare():
    assert not AUTH.exists() and not OUT.exists()
    t.check_receipt(previous.OUT/'LOCAL_READBACK.json')
    assert not read(previous.OUT/'main.json')['qualified']
    sources=sorted(p for p in DOC.glob('T*DESIGN.json') if '889'<=p.name[1:4]<='908')
    pins=dict(read(mit.DESIGN)['inputs'])
    for p in [*sources,HERE,PROTOCOL,previous.OUT/'LOCAL_READBACK.json',previous.OUT/'main.json',
              DOC/'T909_MOTION_RESULTS.md',mit.ENTRY,mit.OBS,zero.ENTRY,t.ENTRY,previous.HERE,base.ref.GEOMETRY,
              *[Path(m.__file__) for m in (base,base.ref,base.core,core.rr,leases,fixed,fixed.base.frozen_native_setup)]]:
        key=base.pin(p)
        if key in pins:assert pins[key]==fixed.sha(p)
        pins[key]=fixed.sha(p)
    points=[];resets=[];motions=[];counts={}
    for name,n in [('t899_mit_reset_recovery',48),('t902_factor_reset_recovery',12)]:
        proof=base.BASE/name/'RESULT.json'
        rec=read(proof)
        assert rec['steps']==0 and len(rec['checks'])==n
        resets.extend(rec['checks'].values())
        pins[base.pin(proof)]=fixed.sha(proof)
    for p in sources:
        d=read(p)
        counts[p.name]=len(d['cards'])
        for c in d['cards'].values():
            if 'job' in c:
                j=c['job']
                points.extend([j['fullfield_start_pose'][:2],j['fullfield_goal_xy']])
            else:points.extend([c['pose'][:2],c['goal']])
            if c.get('reset'):resets.append(c['reset'])
            if c.get('motion'):motions.append(c['motion'])
    assert len(read(side.DESIGN)['cards'])==24 and len(read(mit.DESIGN)['cards'])==48
    assert len(read(t.DESIGN)['cards'])==8
    for v in read(core.trial.DESIGN)['roots'].values():
        r=v['reset']
        resets.append(r)
        points.extend([r['actual_execution_pose'][:2],r['goal_xy']])
    cards={}
    for k,x,y,h,d in [('A',-math.e,-math.sqrt(2),0.,1),('B',math.sqrt(3),math.e,math.pi,-1)]:
        motion=dict(moving_geom=mit.POST,radius_m=.25,origin_xy=[-6.4*d,6.4*d],dest=[-5.4*d,6.4*d],speed=.12)
        goal=[x+3.5*d,y]
        gap=min(math.dist(p,q) for p in ([x,y],goal) for q in points)
        assert gap>1e-6 and all(m.get('origin_xy')!=motion['origin_xy'] for m in motions)
        cards[k]=dict(pose=[x,y,h],goal=goal,motion=motion,limit=2500,min_design_distance=gap)
    cfg=dict(inputs=pins,cards=cards,counts=counts,jobs=JOBS,roles=ROLES,limit=15000,optimizer=0,
             old_hashes={f:sorted({r[f] for r in resets if f in r}) for f in ('integration_sha256','scene_sha256')})
    leases.verify_inputs(cfg)
    guard()
    write(AUTH,cfg)
    OUT.mkdir()
    print('registered',sum(counts.values()),len(pins),[v['min_design_distance'] for v in cards.values()])

def endcheck(role):
    a=read(OUT/role/'START.json')
    assert fixed.base.service.startticks(a['pid'])!=a['startticks'] and a['authorization']==fixed.sha(AUTH)
    assert read(OUT/role/'END.json')['state']=='PASS'
    return read(OUT/role/'RESULT.json')

class Command:
    def __init__(self,L,u):
        self.L=L
        self.action=np.array([1,u],dtype=np.float32)
        self.tape=[]
    def reset_noise(self):pass
    def step(self,x,h):
        assert tuple(x.shape)==(1,120) and len(self.tape)<25
        self.tape.append(dict(raw_actions=self.action.copy(),locations=self.action.copy()))
        return self.L.torch.from_numpy(self.action[None].copy()),None,None,None

def identity(s,card,v,d,mj,probe):
    env=s.env
    assert not env.data.qvel.any() and not s.steps and not env.step_count and not env.data.time
    assert not env._collision() and v['native_steps']==0
    for f,old in d['old_hashes'].items():assert v[f] not in old
    bounds=zero.body_bounds(env)
    assert bounds['inside']
    packet=s.packet().copy()
    assert packet.shape==(120,) and np.isfinite(packet).all()
    post=base.ref.MovingCylinder(env,card['motion'],mj)
    names=sorted(read(mit.OBS)['obstacles'])
    assert len(names)==21 and all(env.model.geom(n).pos[0]>=30 for n in names if n!=mit.POST)
    if probe:
        q=mit.checks(post)
        for a in q:
            np.testing.assert_allclose(a['cylinder'][:2],mit.positions(card['motion'],np.array([a['sample_step']]))[0],rtol=0,atol=1e-12)
    post.check_readback(env.data,0)
    ranges,hits=base.ref.exposure(post)
    base.equal(ranges,packet[:48])
    assert not hits.any() and np.array_equal(s.packet(),packet)
    assert np.array_equal(s.initial,base.ref_integration(s)) and base.core.inspect_reset(s)==v
    return dict(identity=v,bounds=bounds,clock=q if probe else None)

def endpoint(p,c):
    h=c['pose'][2]
    local=np.array([[np.cos(h),np.sin(h)],[-np.sin(h),np.cos(h)]])@(p[:2]-c['pose'][:2])
    return [*local,np.arctan2(np.sin(p[2]-h),np.cos(p[2]-h))]

def run_native(work,d,probe):
    if not probe:
        proof=endcheck('zero')
        assert proof==endcheck('verify')
    with ExitStack() as stack:
        write(work/'INPUT_CONTRACT.json',dict(tasks={}))
        sys.path.insert(0,str(base.ref.GEOMETRY.parent))
        sys.argv[:]=[str(HERE),'worker',work.name,str(cpu)]
        (work/f'LEASE_{cpu}.u8').write_bytes(bytes([cpu]))
        core.rr.folder=lambda n:work
        C,L,N,_=core.rr.live_bind(stack,cpu)
        C.OUT=C.DOC=work
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        if probe:
            for name in ('mj_step','mj_step1','mj_step2'):
                stack.enter_context(patch.object(mj,name,base.core.forbid))
        stack.enter_context(patch.object(L.torch.nn.Module,'_call_impl',base.core.forbid))
        stack.enter_context(patch.object(L.torch.optim.Adam,'step',base.core.forbid))
        stack.enter_context(patch.object(base.ref,'motion_xy',mit.xy))
        guard()
        N.start(cpu-8,time.time()+170)
        stack.callback(N.close)
        rows={}
        for i,(k,u) in enumerate([('A',0),('B',0)] if probe else JOBS):
            guard()
            folder=work/str(i)
            folder.mkdir()
            c=d['cards'][k]
            write(folder/'ATTEMPT.json',dict(key=k,drive=1,steer=u,limit=0 if probe else 2500))
            s,v=mit.opened(d,k,N.worker,guard,folder)
            try:
                check=identity(s,c,v,d,mj,probe)
                if probe:
                    rows[k]=check
                    continue
                assert check==dict(proof[k],clock=None)
                with (folder/'steps.u8').open('xb',buffering=0) as ledger,(folder/'physics.f64').open('xb') as phys:
                    z=base.collect(s,Command(L,u),L,None,2500,guard,ledger,phys,c['motion'],([-7.5]*2,[7.5]*2))
                with (folder/'trace.npz').open('xb') as f:np.savez_compressed(f,**z)
                assert s.steps==2500 and abs(s.env.data.time-5)<1e-9 and list(z['flags'])==[False,False,True,False]
                assert not z['hits'].any() and np.all(z['actions']==[1,u]) and np.all(z['counts']==100)
                a=np.fromfile(folder/'physics.f64','<f8').reshape(2500,9)
                assert np.linalg.norm(a[:,:2]-a[:,7:],axis=1).min()>6.75
                rows[str(i)]=dict(key=k,steer=u,reset=v,steps=s.steps,clock=s.env.data.time,
                    hashes={n:fixed.sha(folder/n) for n in ('steps.u8','physics.f64','trace.npz','ATTEMPT.json')},
                    readings=[endpoint(p,c) for p in (z['poses'][5],z['poses'][15],z['last_pose'])])
                write(folder/'DONE.json',rows[str(i)])
            finally:s.close()
        if probe:assert rows['A']['identity']['scene_sha256']!=rows['B']['identity']['scene_sha256']
        return rows

def audit(d):
    proof=endcheck('zero')
    assert proof==endcheck('verify')
    rows=endcheck('measure')
    assert len(rows)==6
    observed={}
    for i,(k,u) in enumerate(JOBS):
        guard()
        folder=OUT/'measure'/str(i)
        c=d['cards'][k]
        row=rows[str(i)]
        assert row==read(folder/'DONE.json') and row['reset']==proof[k]['identity']
        assert (row['key'],row['steer'],row['steps'])==(k,u,2500) and abs(row['clock']-5)<1e-9
        assert read(folder/'ATTEMPT.json')==dict(key=k,drive=1,steer=u,limit=2500)
        assert (folder/'steps.u8').read_bytes()==bytes([1])*2500
        for fn,digest in row['hashes'].items():assert fixed.sha(folder/fn)==digest
        a=np.fromfile(folder/'physics.f64','<f8').reshape(2500,9)
        assert np.isfinite(a).all() and not a[:2499,3:7].any() and list(a[-1,3:7])==[0,0,1,0]
        sign=1 if k=='A' else -1
        x,y,h=c['pose']
        samples=[]
        gap=math.inf
        for j,(px,py,yaw,*flags,ox,oy) in enumerate(a,1):
            assert max(abs(px),abs(py))<7.5 and abs(ox-sign*(-6.4+j*.00024))<1e-12 and oy==sign*6.4
            gap=min(gap,math.hypot(px-ox,py-oy))
            if j in (500,1500,2500):samples.append([sign*(px-x),sign*(py-y),math.remainder(yaw-h,2*math.pi)])
        assert gap>6.75
        np.testing.assert_allclose(samples,row['readings'],rtol=0,atol=1e-8)
        with np.load(folder/'trace.npz',allow_pickle=False) as z:
            assert z['states'].shape==(25,120) and np.isfinite(z['states']).all()
            assert np.array_equal(z['counts'],np.full(25,100))
            assert np.array_equal(z['actions'],np.tile([1,u],(25,1)))
            assert not z['hits'].any() and not z['contacts'].size and not z['walls'].size
            assert np.array_equal(z['flags'],a[-1,3:7]) and np.array_equal(z['goal'],c['goal'])
            assert str(z['scene'])==row['reset']['scene_sha256']
            assert np.array_equal(z['poses'][1:],a[99:-1:100,:3]) and np.array_equal(z['last_pose'],a[-1,:3])
            np.testing.assert_allclose(z['poses'][0],c['pose'],rtol=0,atol=1e-12)
            for key,arr in [('initial120_sha256',z['states'][0]),('integration_sha256',z['initial'])]:
                assert hashlib.sha256(arr.tobytes()).hexdigest()==row['reset'][key]
        observed[str(i)]=dict(key=k,steer=u,readings=samples,min_center_distance=gap)
    passed=True
    for i,(_,u) in enumerate(JOBS):
        row=observed[str(i)]
        baseline=observed[str(i-i%3)]
        rel=[b[1]-a[1] for a,b in zip(baseline['readings'],row['readings'])]
        row['relative_y']=rel
        if u:passed=passed and u*rel[2]>u*rel[1]>0
    return dict(state='AUDIT_PASS',physics=15000,audit_physics=0,planned_stops=6,missing=0,rows=observed,
                direction_effect=bool(passed),fullfield_eligible=False,optimizer=0)

def main():
    guard()
    if role=='prepare':return prepare()
    d=read(AUTH)
    leases.verify_inputs(d)
    assert d['jobs']==[list(j) for j in JOBS] and d['roles']==ROLES
    if role=='close':
        for r in ('zero','verify','measure','audit'):endcheck(r)
        t.receipt([AUTH,HERE,PROTOCOL,*sorted(p for p in OUT.rglob('*') if p.is_file())],OUT/'LOCAL_READBACK.json')
        return
    if role=='verify':endcheck('zero')
    if role=='measure':assert endcheck('zero')==endcheck('verify')
    if role=='audit':endcheck('measure')
    work=OUT/role
    work.mkdir()
    write(work/'START.json',dict(pid=os.getpid(),startticks=fixed.base.service.startticks(os.getpid()),authorization=fixed.sha(AUTH),cpu=cpu))
    try:
        result=audit(d) if role=='audit' else run_native(work,d,role!='measure')
        if role=='verify':assert result==endcheck('zero')
        guard()
        write(work/'RESULT.json',result)
        write(work/'END.json',dict(state='PASS',seconds=time.monotonic()-START,paused=paused,steps=15000 if role=='measure' else 0))
        print(role,'PASS',result.get('direction_effect'))
    except BaseException:
        write(work/'FAILED.json',dict(error=traceback.format_exc(),recorded_steps=sum(p.stat().st_size for p in work.rglob('steps.u8'))))
        raise

if __name__=='__main__':
    role=sys.argv[1]
    cpu=ROLES[role]
    with (fixed.RUNS/'.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
