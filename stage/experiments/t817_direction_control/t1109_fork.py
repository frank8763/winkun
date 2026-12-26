"""New matched-speed trials. Native rewards and components, frozen policy."""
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
O=x.RUNS/'t1109_fork'
AUTH=O/'REGISTRATION.json'
ACT=x.RUNS/'t979_policy/fit/RESULT.json'
HASH='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
CPUS=tuple(range(8,16))+tuple(range(24,32))
def state():
    model=x.read(ACT)['models']['ordinary_remaining']['state']
    assert net.digest(model)==HASH
    return model


from functools import lru_cache
TERMS="progress heading_motion distance step success collision proximity smoothness near_goal_speed stalled".split()
CAP=1800
from t1095_gate_v2 import label,native
def actor(model):
    import torch
    q=net.Policy(torch,model,None,CAP//100)
    q.net.requires_grad_(False)
    return q
BASE=x.RUNS/'t1107_transfer'
def partition():
    names=[f'T1109-F{j:04d}' for j in range(1000)]
    return dict(TRAIN=[n for n in names if x.partition(n)=='TRAIN'][:8])
@lru_cache(None)
def design():
    cards={}
    for j,fam in enumerate(partition()['TRAIN']):
        u=np.random.default_rng([11091218,int(fam[-4:])]).uniform
        a,b=u(-3.5,-1.61),u(-1.55,1.47)
        s=1-2*(j%2)
        ry,fy=u(1.17,1.25),u(1.19,1.28)
        t=u(1.52,1.71)
        rx=-(.652-.063*t+[-.010,-.005,.001,.047][j//2]+u(-.001,.001))
        front=u(.55,.59)
        goal=[a+u(1.69,1.8),b+s*u(-.05,.05)]
        for width in (0,1):
            for speed in (0,1):
                name=f'{fam}-W{width}-V{speed}'
                cards[name]=dict(pose=[a,b,0.],goal=goal,limit=1800,
                    origin=[[a+rx+1.38+.1*width,b+s*fy],[a+rx,b-s*ry],[a+2.86,b+s*1.13],[a+3.17,b-s*1.63],[a+3.72,b+s*.18]],
                    velocity=[[0.,-s*front],[0.,s*(ry-.27)/(t+.24*(1-speed))],[0.,0.],[0.,0.],[0.,0.]],
                    radius=[.22,.22,.21,.21,.21],family=1109000+int(fam[-4:]),layout=fam,mirror=int(s<0),speed=speed,
                    split='TRAIN',group=['narrow','wide'][width])
    assert len(cards)==32
    return cards
ACTIONS=((.16,.07),(.16,-.90),(.76,.07),(.76,-.90))
def command(b,k,a):
    if 1<=k<=5:u=ACTIONS[-1]
    elif b and k==6:u=ACTIONS[b-1]
    else:return dict(a=a,source='frozen')
    return dict(a=np.asarray(u,dtype='f4').tolist(),source='fixed')
def synthetic():
    h=x.read(x.RUNS/'t1098_readout/preflight/support_contract.json')
    assert len(h['train_actions'])==677 and h['d_max']==.0618029965255788
    ds=[min(math.dist(list(map(float,np.float32(a))),v) for v in h['train_actions']) for a in ACTIONS]
    assert max(ds)<=h['d_max']
    for b in range(5):
        assert sum(command(b,k,[0.,0.])['source']=='fixed' for k in range(18))==5+int(b!=0)
    return dict(physics=0,commands=90,distances=ds)
class Guard:
    def __init__(self,cpu,parent):
        self.cpu,self.parent,self.last=cpu,parent,0.
    def check(self,force=False):
        now=time.monotonic()
        if force or now-self.last>.05:
            assert os.sched_getaffinity(0)=={self.cpu} and os.getppid()==self.parent['pid']
            assert not (O/'STOP').exists() and now-self.parent['start']<1780
            self.last=now

def reset_test(work,guard):
    work.mkdir()
    model=state()
    proofs={}
    with native(work,guard,True,14) as engine,patch.object(x,'design',design),patch.object(x,'CAP',CAP):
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
        xy=np.array(c['origin'])+np.arange(CAP+1)[:,None,None]*.002*np.array(c['velocity'])
        place=panel.fixture(m,gs,xy)
        pairs=surface.prior.geometry_pairs(e)
        scratch=mj.MjData(m)
        assert len(pairs)==78
        inner=deque([n.raw(s,mj,gs)]*4,maxlen=4)
        assert zero['initial']==x.digest(n.frame(s,inner,lim)) and lim==zero['limits'] and s.scene==zero['scene']
        file=stack.enter_context((path/'decisions.jsonl').open('x'))
        log=stack.enter_context(gzip.open(path/'ticks.jsonl.gz','xt',compresslevel=1))
        ticks,frames,rows=[],[],[]
        while s.steps<CAP:
            guard.check(True)
            k=s.steps//100
            f=n.frame(s,inner,lim)
            frames.append(f)
            a=q.step(np.array(f['packet'])).tolist()
            if not k:assert a==zero['action']
            cmd=command(b,k,a)
            prior=dict(frame=f,query=a,command=cmd,k=k)
            if k>=1:
                prior.update(observation_hash=x.digest([r['packet'] for r in frames[-6:]]),action_hash=x.digest(cmd['a']))
            x.line(file,prior)
            u=np.asarray(cmd['a'],dtype='f4')
            for j in range(100):
                guard.check()
                assert s.steps<CAP and ledger.tell()<18000
                place(s.steps+1)
                s.obs,reward,s.term,s.trunc,s.info=s.native.step_checked(e,u)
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
                terms=[float(s.info['reward_'+t]) for t in TERMS]
                assert abs(sum(terms)-reward)<1e-10 and math.isfinite(reward)
                z=dict(reward=float(reward),terms=terms,step=step,time=float(e.data.time),gap=gap,status=status,contact=contact,flags=flags,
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
        for k in range(1,len(frames)):
            start=100*k
            t=ticks[start:]
            rows.append(dict(rtg=sum(z["reward"] for z in reversed(t)),k=k,step=start,time=frames[k]['time'],r1=x.labels(dict(physics_step_index=start,decision_time_s=frames[k]['time']),t),
                             horizons=[label(ticks,start,h) for h in (100,200,300)]))
        x.write(path/'DONE.json',dict(name=name,b=b,steps=s.steps,status=status,actor_sha=HASH,rows=rows))
        return s.steps

def sources():
    from t1095_gate_v2 import sources as old
    pins=old()
    files=[Path(__file__),x.RUNS/'t1108_support/INDEPENDENT.json',x.RUNS/'t1108_support/RESULT.json',x.RUNS/'t1098_readout/preflight/support_contract.json',x.RUNS/'t1106_audit/INDEPENDENT.json',x.HERE/'t1109_cold.py',BASE/'REGISTRATION.json',BASE/'cold/RESULT.json',BASE/'cold/AUTH.json',x.RUNS/'t1104_decompose/RESULT.json',x.HERE/'t1102_packet.py',x.HERE/'t1096_cold.py',x.RUNS/'t1099_value_r2/FROZEN.json',x.HERE/'t1109_run.sh',x.DOC/'T1109_FORK_PROTOCOL.md',
       x.V7/'phase10_stage1a_dense_env.py',x.HERE/'t945_surface.py',x.HERE/'t946_geometry.py',
       x.ROOT/'stage/legacy/stage_daad_g4h_multibranch_night_v1/runner/native_env.py',
       x.RUNS/'t1096_gate_v1/cold_r2/RESULT.json',x.RUNS/'t1096_gate_v1/cold_r2/AUTH.json',O/'split_manifest.json']
    pins.update({str(f.relative_to(x.ROOT)):x.sha(f) for f in files})
    return pins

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
        with native(work,guard,False,cpu) as engine,patch.object(x,'design',design),patch.object(x,'CAP',CAP),(work/'steps.u8').open('xb',buffering=0) as ledger:
            costs={f'{name}-B{b}':capture(engine,work/f'{name}-B{b}',name,b,guard,ledger,zero[name],model) for name in names for b in range(5)}
            assert sum(costs.values())==ledger.tell()
            result=dict(steps=ledger.tell(),costs=costs)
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
            assert str(w.fixed.base.service.startticks(p['pid']))!=str(p['ticks']) and p['auth']==x.sha(AUTH)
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
    assert len(results)==16 and sum(r['steps'] for r in results)<=288000
    assert sources()==x.read(AUTH)['sources']
    x.write(work/'END.json',dict(slots=16,steps=sum(r['steps'] for r in results),elapsed=time.monotonic()-w.pilot.start))
    print(role,x.read(work/'END.json'))

def main(mode):
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode in ('zero','verify'):
            if mode=='zero':
                assert x.read(BASE/'cold/RESULT.json')['status']=='PASS' and x.read(x.RUNS/'t1104_decompose/RESULT.json')['episodes']==1344
                assert x.read(x.RUNS/'t1108_support/INDEPENDENT.json')['status']=='PASS_RECOMPUTATION'
                synthetic()
                O.mkdir()
                x.write(O/'split_manifest.json',partition())
                x.write(O/'FIELD_UNIT_MAP.json',x.unit_map())
            assert not AUTH.exists()
            guard=x.Guard()
            reset_test(O/mode,guard)
            x.write(O/mode/'RESOURCE.json',dict(parent=x.identity(),**guard.stats()))
            print('PASS',mode)
            return
        assert mode=='physical'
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
                reward_terms=TERMS,synthetic_gru=9,actor_sha=HASH,budget=dict(steps=288000,episodes=len(design())*5,MiB=256),registered=x.identity(),**x.BASE))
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
