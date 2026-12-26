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
O=x.RUNS/'t1097_returns'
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
def partition():
    need={'TRAIN':32,'CALIBRATION':20,'DEVELOPMENT':12,'HOLDOUT':8}
    groups={k:[] for k in need}
    for j in range(2000):
        name=f'T1097-F{j:04d}'
        k=x.partition(name)
        if len(groups[k])<need[k]:groups[k].append(name)
        if all(len(groups[k])==need[k] for k in need):break
    assert {k:len(v) for k,v in groups.items()}==need
    return groups

@lru_cache(None)
def design():
    cards={}
    for split,ids in partition().items():
        if split=='HOLDOUT':continue
        for j,fam in enumerate(ids):
            num=int(fam[-4:])
            gen=np.random.default_rng([10971218,num])
            u=gen.uniform
            a,b=u(-3.61,-1.32),u(-1.77,1.41)
            s=1 if j%2==0 else -1
            rx,ry=u(-.294,-.106),u(.946,1.014)
            fx,fy=u(.537,.636),u(.997,1.086)
            slow,front=u(.164,.220),u(.199,.246)
            # V1 changes only the rear speed, V2 only the front speed relative to V0.
            edge=(j%4==(j//4)%4)
            fast=(ry-.525)/u(1.792,1.807) if edge else (ry-.525)/u(1.33,1.53)
            goal=[a+u(1.675,1.811),b+s*u(-.065,.065)]
            for v in range(3 if j%4==((j//4+1)%4) else 2):
                cards[f'{fam}-V{v}']=dict(pose=[a,b,0.],goal=goal,limit=900,
                    origin=[[a+fx,b+s*fy],[a+rx,b-s*ry],[a+2.86,b+s*1.13],[a+3.17,b-s*1.63],[a+3.72,b+s*.18]],
                    velocity=[[0.,-s*(front if v!=2 else (fy-.525)/1.42)],[0.,s*(fast if v==1 else slow)],[0.,0.],[0.,0.],[0.,0.]],
                    radius=[.22,.22,.21,.21,.21],family=1097000+num,layout=fam,mirror=int(s<0),speed=v,split=split,edge=edge)
    assert len(cards)==144
    return cards

from t1095_gate_v2 import draw,label,native,actor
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
    return dict(windows=tests,draws=8*len(design()),physics=0)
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
                assert s.steps<900 and ledger.tell()<72900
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
        for k in range(5,len(frames)):
            start=100*k
            t=ticks[start:]
            rows.append(dict(rtg=sum(z["reward"] for z in reversed(t)),k=k,step=start,time=frames[k]['time'],r1=x.labels(dict(physics_step_index=start,decision_time_s=frames[k]['time']),t),
                             horizons=[label(ticks,start,h) for h in (100,200,300)]))
        x.write(path/'DONE.json',dict(name=name,b=b,steps=s.steps,status=status,actor_sha=HASH,rows=rows))
        return s.steps

def sources():
    from t1095_gate_v2 import sources as old
    pins=old()
    files=[Path(__file__),x.HERE/'t1096_cold.py',x.HERE/'t1097_run.sh',x.DOC/'T1097_RETURNS_PROTOCOL.md',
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
        with native(work,guard,False,cpu) as engine,patch.object(x,'design',design),(work/'steps.u8').open('xb',buffering=0) as ledger:
            costs={f'{name}-B{b}':capture(engine,work/f'{name}-B{b}',name,b,guard,ledger,zero[name],model) for name in names for b in range(9)}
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
    assert len(results)==16 and sum(r['steps'] for r in results)<=1166400
    assert sources()==x.read(AUTH)['sources']
    x.write(work/'END.json',dict(slots=16,steps=sum(r['steps'] for r in results),elapsed=time.monotonic()-w.pilot.start))
    print(role,x.read(work/'END.json'))

def main(mode):
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode in ('zero','verify'):
            if mode=='zero':
                assert x.read(x.RUNS/'t1096_gate_v1/cold_r2/RESULT.json')['status']=='PASS'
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
                reward_terms=TERMS,synthetic_gru=9,actor_sha=HASH,budget=dict(steps=1166400,episodes=len(design())*9,MiB=1024),registered=x.identity(),**x.BASE))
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
