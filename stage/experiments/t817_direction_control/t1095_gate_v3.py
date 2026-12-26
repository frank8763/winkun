"""One Stage-only local support pilot, no learning, no selection."""
from collections import deque
from contextlib import ExitStack,contextmanager
from pathlib import Path
from unittest.mock import patch
import sys, os, time, traceback, fcntl, gzip, math
import numpy as np
import t1091_r1_exporter as x
import t1091_r1_native_export as n
import t1091_r1_cold as cold
import t965_policy as net
O=x.RUNS/'t1095_gate_v3'
AUTH=O/'REGISTRATION.json'
ACT=x.RUNS/'t979_policy/fit/RESULT.json'
HASH='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
CPUS=tuple(range(8,16))+tuple(range(24,32))
def state():
    model=x.read(ACT)['models']['ordinary_remaining']['state']
    assert net.digest(model)==HASH
    return model

def split_of(name):
    import hashlib
    z=int(hashlib.sha256(('T1091-R1-layout-split-v1:'+name).encode()).hexdigest()[:8],16)%100
    return 'TRAIN' if z<60 else 'CALIBRATION' if z<75 else 'DEVELOPMENT' if z<85 else 'HOLDOUT'

def selected_names():
    need={'TRAIN':8,'CALIBRATION':20,'DEVELOPMENT':8,'HOLDOUT':8}
    got={k:[] for k in need}
    for i in range(2000):
        n=f'T1095-F{i:04d}'
        k=split_of(n)
        if len(got[k])<need[k]:got[k].append(n)
        if all(len(got[k])==need[k] for k in need):return sum((got[k] for k in ('TRAIN','CALIBRATION','DEVELOPMENT','HOLDOUT')),[])
    raise RuntimeError(got)

def design():
    cards={}
    for j,name in enumerate(selected_names()):
        # Deterministic layouts span rear distance, lateral offset, speed, and mirror.
        s=1 if j%2==0 else -1
        a=-3.42+0.053*j
        b=-1.52+0.071*(j%17)
        rx=-.105-.004*(j%9)
        ry=.942+.009*(j%11)
        rear_speed=.170+.012*(j%7)
        front_speed=.205+.014*(j%6)
        front_x=.56+.018*(j%8)
        front_y=1.00+.012*(j%9)
        cards[name]=dict(pose=[a,b,0.],goal=[a+1.72+.01*(j%5),b+s*.03],limit=900,
            origin=[[a+front_x,b+s*front_y],[a+rx,b-s*ry],[a+2.86,b+s*1.13],[a+3.17,b-s*1.63],[a+3.72,b+s*.18]],
            velocity=[[0.,-s*front_speed],[0.,s*rear_speed],[0.,0.],[0.,0.],[0.,0.]],radius=[.22,.22,.21,.21,.21],
            family=j+1,mirror=0 if s==1 else 1,speed=j%2,split=split_of(name))
    return cards

def draw(c,b,prev):
    key=[10931218,c['family'],b]
    z=np.random.default_rng(key).random(2)
    if b<5:
        lo,hi=np.array(x.LOW),np.array(x.HIGH)
    else:
        p=np.array(prev,dtype=float)
        lo,hi=np.maximum(-1,p-[.16,.12]),np.minimum(1,p+[.16,.12])
        for k,positive in enumerate([b>=7,bool((b-5)%2)^bool(c['mirror'])]):
            if positive:lo[k]=p[k]
            else:hi[k]=p[k]
    if c['mirror']:z[1]=1-z[1]
    assert (hi>lo).all()
    return dict(a=(lo+(hi-lo)*z).astype('f4').tolist(),key=key,low=lo.tolist(),high=hi.tolist(),
                density_before_float32=float(1/np.prod(hi-lo)),source='local' if b>4 else 'wide')

def label(ticks,start,h):
    future=ticks[start:start+h]
    last=future[-1]
    hit=last['status']=='collision'
    full=len(future)==h and last['status']!='missing'
    y=1 if hit else 0 if full else None
    who=[i for i in (0,1) if f'real_circle_obs_{i}' in last['contact']]
    cause=('both' if len(who)==2 else ('front','rear')[who[0]] if who else 'other') if hit else None
    near=[next((z['step']-start for z in future if z['gap'][j]<.05),None) for j in range(2)]
    past=[any(z['gap'][j]<.05 for z in ticks[:start]) for j in range(2)]
    return dict(h=h,n=len(future),full=full,y=y,cause=cause,hit_step=len(future) if hit else None,
                censored=last['status'] if y is None else None,first_below_steps=near,prior_below=past,
                hazard=None if len(future)<=h-100 or y is None else y,
                warning=bool(start==500 and cause=='rear' and not any(past) and 100<=len(future)<=300))

def synthetic():
    tests=0
    for count in (1,99,100,101,199,200,201,299,300,301):
        for reason in ('collision','arrival','offroad','timeout','missing'):
            t=[dict(step=i+1,status='running',gap=[.05,.06],contact=[]) for i in range(500+count)]
            t[-1].update(status=reason,contact=['real_circle_obs_1'] if reason=='collision' else [])
            for h in (100,200,300):
                a=label(t,500,h)
                y=1 if count<=h and reason=='collision' else 0 if count>h or (count==h and reason!='missing') else None
                assert a['y']==y and a['hazard']==(y if count>h-100 else None)
                assert a['warning']==(y==1 and count>=100)
                assert a['first_below_steps']==[None,None]
                t[499]['gap'][0]=.049
                assert not label(t,500,h)['warning']
                t[499]['gap'][0]=.05
                tests+=1
    for c in design().values():
        for b in range(1,9):
            d=draw(c,b,[.91,-.96])
            assert np.all(np.abs(d['a'])<=1)
    return dict(windows=tests,draws=256,physics=0)
@contextmanager
def native(work,guard,zero,cpu):
    # Bind the Stage copy even when a historical factory prepends a legacy Python search path.
    import types
    for name,path in [('training',x.V1.parent),('training.e2e_phase10_lidar_v1',x.V1),
                      ('training.e2e_phase10_lidar_v7_curriculum',x.V7)]:
        assert name not in sys.modules
        package=types.ModuleType(name)
        package.__path__=[str(path)]
        package.__package__=name
        package.__file__=str(path/"__init__.py")
        sys.modules[name]=package
        if '.' in name:
            setattr(sys.modules['training'],path.name,package)
    sys.path[:0]=[str(x.V1.parent.parent),str(x.V7)]
    import t917_learn as binder
    import t915_pair as panel
    import t948_sensor as surface
    with ExitStack() as stack:
        stack.enter_context(patch.object(binder.leases,'STAGE_CPUS',CPUS))
        L,N=binder.bind(stack,work,cpu)
        binder.fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        if zero:
            for name in ['mj_step','mj_step1','mj_step2']:
                stack.enter_context(patch.object(mj,name,binder.base.core.forbid))
        with patch.object(L,'make_actor',lambda:None):
            N.start(cpu-8,time.time()+1780)
        stack.callback(N.close)
        assert N.worker['actor'] is None
        from training.e2e_phase10_lidar_v7_curriculum import stage9_runtime_fullplant_fix_v5_2 as plant
        assert Path(plant.__file__).resolve()==x.PLANT,plant.__file__
        guard.check(True)
        yield N.worker,panel,surface,mj,plant


class Guard:
    def __init__(self,cpu,parent):
        self.cpu,self.parent,self.last=cpu,parent,0.
    def check(self,force=False):
        now=time.monotonic()
        if force or now-self.last>.05:
            assert os.sched_getaffinity(0)=={self.cpu} and os.getppid()==self.parent['pid']
            assert not (O/'STOP').exists() and now-self.parent['start']<1780
            self.last=now

def actor(model):
    import torch
    q=net.Policy(torch,model,None,9)
    q.net.requires_grad_(False)
    return q

def reset_test(work,guard):
    work.mkdir()
    model=state()
    proofs={}
    with native(work,guard,True,14) as engine,patch.object(x,'design',design):
        for name in design():
            guard.check(True)
            sub=work/name
            sub.mkdir()
            with n.session(engine,sub,name,guard) as (s,lim):
                gs=[s.env.model.geom(z).id for z in engine[1].NAMES]
                f=n.frame(s,[n.raw(s,engine[3],gs)]*4,lim)
                cold.packet(f)
                q=actor(model)
                u=q.step(np.array(f['packet'])).tolist()
                assert net.digest(net.export(q.net))==HASH
                proofs[name]=dict(initial=x.digest(f),scene=s.scene,limits=lim,action=u)
    x.write(work/'RESULT.json',dict(cards=proofs,physics=0,synthetic=synthetic()))

def capture(engine,path,name,b,guard,ledger,zero,model):
    _,panel,surface,mj,plant=engine
    path.mkdir()
    c=design()[name]
    q=actor(model)
    with n.session(engine,path,name,guard) as (s,lim),ExitStack() as stack:
        e=s.env
        m=e.model
        gs=[m.geom(t).id for t in panel.NAMES]
        xy=np.array(c['origin'])+np.arange(901)[:,None,None]*.002*np.array(c['velocity'])
        place=panel.fixture(m,gs,xy)
        pairs=surface.prior.geometry_pairs(e)
        scratch=mj.MjData(m)
        assert len(pairs)==78
        inner=deque([n.raw(s,mj,gs)]*4,maxlen=4)
        assert zero['initial']==x.digest(n.frame(s,inner,lim)) and lim==zero['limits'] and s.scene==zero['scene']
        file=stack.enter_context((path/'decisions.jsonl').open('x'))
        log=stack.enter_context(gzip.open(path/'ticks.jsonl.gz','xt',compresslevel=1))
        ticks,frames,rows=[],[],[]
        while s.steps<900:
            guard.check(True)
            k=s.steps//100
            f=n.frame(s,inner,lim)
            frames.append(f)
            a=q.step(np.array(f['packet'])).tolist()
            if not k:assert a==zero['action']
            cmd=draw(c,b,f['previous']) if k==5 and b else dict(a=a,source='frozen')
            prior=dict(frame=f,query=a,command=cmd,k=k)
            if k>=5:
                prior.update(observation_hash=x.digest([r['packet'] for r in frames[-6:]]),action_hash=x.digest(cmd['a']))
            x.line(file,prior)
            u=np.asarray(cmd['a'],dtype='f4')
            for j in range(100):
                guard.check()
                assert s.steps<900 and ledger.tell()<40000
                place(s.steps+1)
                s.obs,_,s.term,s.trunc,s.info=s.native.step_checked(e,u)
                ledger.write(b'1')
                s.steps+=1
                step=int(e.step_count)
                assert step==s.steps and np.array_equal(e.data.geom_xpos[gs,:2],xy[step])
                rec=plant.get_last_step_record(e.data)
                assert rec['physics_calls']==1
                flags=[bool(s.info['collision']),bool(s.info['reach_goal']),bool(s.trunc),bool(max(abs(e.data.qpos[:2]))>7.5)]
                status='collision' if flags[0] else 'offroad' if flags[3] else 'arrival' if flags[1] else 'timeout' if flags[2] else 'running'
                g=surface.snapshot(mj,m,scratch,pairs,e.data.qpos,False)
                contact=sorted(panel.base.ref.contacts(e,mj)) if flags[0] else []
                gap=g[:2].tolist()
                for i,t in enumerate(panel.NAMES[:2]):
                    if t in contact:gap[i]=0.
                z=dict(step=step,time=float(e.data.time),gap=gap,status=status,contact=contact,flags=flags,
                       center=[rec['rear_mean'],rec['center_steer']],entered=rec['action_entering_dense_step'],
                       ctrl=e.data.ctrl[lim['actuator_indices']].tolist(),qpos=e.data.qpos.tolist(),surface=g.tolist())
                log.write(x.dumps(z)+'\n')
                ticks.append(z)
                if status!='running':break
                if step%100 in (97,98,99,0):inner.append(n.raw(s,mj,gs))
            s.previous=u
            s.pn=j+1
            if status!='running':break
        assert net.digest(net.export(q.net))==HASH
        for k in range(5,len(frames)):
            start=100*k
            t=ticks[start:]
            rows.append(dict(k=k,step=start,time=frames[k]['time'],r1=x.labels(dict(physics_step_index=start,decision_time_s=frames[k]['time']),t),
                             horizons=[label(ticks,start,h) for h in (100,200,300)]))
        x.write(path/'DONE.json',dict(name=name,b=b,steps=s.steps,status=status,actor_sha=HASH,rows=rows))
        return s.steps
def sources():
    p=[ACT,x.DOC/'T1095_LAYOUT_RISK_Q_PROTOCOL.md',x.DOC/'T1091_MIN_REV1_PROTOCOL.md',x.ENV,x.STRICT,x.PLANT,
       x.V1/'assets/phase10_original_scene.mjb',x.V1/'assets/phase10_original_scene_state.npz',
       x.EX/'t786_ppo_retention_baseline/t786_native.py',x.EX/'retention_memory/resource_isolation.py',
       x.EX/'t761_shared_native_transfer/t761_geometry.py',x.EX/'retention_memory/frozen_native_setup.py',
       *[x.HERE/t for t in ('t1095_gate_v2.py','t1095_gate_cold_v2.py','t1093_gru.py','t1091_r1_exporter.py','t1091_r1_cold.py',
       't1091_r1_native_export.py','t1091_r1_export_audit.py','t917_learn.py','t915_pair.py','t899_mit.py',
       't965_policy.py','t988_workers.py','t934_workers.py','t947_range.py','t948_sensor.py')],
       *[x.ROOT/t['source'] for t in x.unit_map()['entries']]]
    return {str(f.relative_to(x.ROOT)):x.sha(f) for f in sorted(set(p))}

def worker(role,i):
    cpu=CPUS[i]
    os.environ['STAGE_PROCESS_CPU']=str(cpu)
    work=O/role/f'slot{i}'
    work.mkdir()
    parent=x.read(work.parent/'START.json')
    assert parent['auth']==x.sha(AUTH)
    guard=Guard(cpu,parent)
    guard.check(True)
    x.write(work/'START.json',dict(**x.identity(),auth=parent['auth']))
    names=sorted(design())[i::16]
    if role=='physical':
        model=state()
        zero=x.read(O/'verify/RESULT.json')['cards']
        with native(work,guard,False,cpu) as engine,patch.object(x,'design',design),(work/'steps.u8').open('xb',buffering=0) as ledger:
            costs={f'{name}-B{b}':capture(engine,work/f'{name}-B{b}',name,b,guard,ledger,zero[name],model) for name in names for b in range(9)}
            assert sum(costs.values())==ledger.tell()
            result=dict(steps=ledger.tell(),costs=costs)
    else:
        assert role=='audit'
        import t1095_gate_cold_v2
        result=t1095_gate_cold_v2.audit(i,work,guard)
    guard.check(True)
    x.write(work/'RESULT.json',result)

def supervise(role):
    import t988_workers as w
    w.pilot.OUT=O
    w.pilot.AUTH=AUTH
    w.pilot.start=time.monotonic()
    def end(folder):
        if folder not in ('zero','verify'):
            p=x.read(O/folder/'START.json')
            assert w.fixed.base.service.startticks(p['pid'])!=p['ticks'] and p['auth']==x.sha(AUTH)
        return x.read(O/folder/'RESULT.json')
    def guard():
        assert os.sched_getaffinity(0)=={14} and not (O/'STOP').exists()
        assert time.monotonic()-w.pilot.start<1780
    w.end=end
    w.guard=guard
    work=O/role
    work.mkdir()
    x.write(work/'START.json',dict(**x.identity(),auth=x.sha(AUTH),start=w.pilot.start))
    results=w.supervise(work,{},role,Path(__file__).resolve())
    assert len(results)==16 and sum(r['steps'] for r in results)<=400000
    assert sources()==x.read(AUTH)['sources']
    x.write(work/'END.json',dict(slots=16,steps=sum(r['steps'] for r in results),elapsed=time.monotonic()-w.pilot.start))
    print(role,x.read(work/'END.json'))

def main(mode):
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode in ('zero','verify'):
            if mode=='zero':
                O.mkdir()
                x.write(O/'FIELD_UNIT_MAP.json',x.unit_map())
            assert not AUTH.exists()
            guard=x.Guard()
            reset_test(O/mode,guard)
            x.write(O/mode/'RESOURCE.json',dict(parent=x.identity(),**guard.stats()))
            print('PASS',mode)
            return
        assert mode in ('physical','audit')
        if mode=='physical':
            assert x.read(O/'zero/RESULT.json')==x.read(O/'verify/RESULT.json')
            guard=x.Guard()
            from t1093_gru import step
            model=state()
            q=actor(model)
            h=np.zeros(24)
            for a in np.random.default_rng(1093).random((9,120)):
                h,b=step(model,h,a)
                cold.same(q.step(a),b.astype('f4'),0)
            guard.check(True)
            x.write(AUTH,dict(cards=design(),sources=sources(),zero=x.sha(O/'zero/RESULT.json'),units=x.sha(O/'FIELD_UNIT_MAP.json'),
                synthetic_gru=9,actor_sha=HASH,budget=dict(steps=400000,episodes=len(design())*9,MiB=768),registered=x.identity(),**x.BASE))
        else:
            assert (O/'physical/END.json').exists() and (O/'SUPPORT.json').exists()
        assert sources()==x.read(AUTH)['sources']
        supervise(mode)
if __name__=='__main__':
    args=sys.argv[1:]
    try:
        if args[0]=='worker':worker(args[1],int(args[2]))
        else:main(args[0])
    except BaseException:
        if O.is_dir() and args[0]!='worker':
            x.write(O/(args[0]+'-failure-'+str(time.time_ns())+'.json'),dict(error=traceback.format_exc(),**x.identity()))
        raise
