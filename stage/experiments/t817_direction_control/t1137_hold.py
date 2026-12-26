"""T1137 one-step hold-drive physical counterfactual from frozen Actor. No parameter updates."""
from collections import deque
from contextlib import ExitStack,contextmanager
from pathlib import Path
from unittest.mock import patch
import sys, os, time, traceback, fcntl, gzip, math
import numpy as np
import hashlib
import t1091_r1_exporter as x
import t1091_r1_native_export as n
import t1091_r1_cold as cold
import t965_policy as net
O=x.RUNS/'t1137_hold'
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
BASE=x.RUNS/'t1129_entry'
PRE=x.DOC/'T1137_HOLD_AUTH.json'
import t1128_guard as assembly
def partition():return dict(TRAIN=x.read(BASE/'REGISTRATION.json')['families'])
@lru_cache(None)
def design():
    cards=x.read(BASE/'REGISTRATION.json')['cards']
    assert len(cards)==64 and all(x.partition(c['layout'])==c['split']=='TRAIN' for c in cards.values())
    return cards
ACTIONS=((.76,-.90),(.76,.90))
def command(b,k,a):
    # Preserve T1130's five-packet turn, then hold only the drive at k=6.
    if b in (1,2) and 1<=k<=5:
        return dict(a=np.asarray(ACTIONS[b-1],dtype='f4').tolist(),source='fixed')
    if k==6:
        return dict(a=[float(np.float32(.76)),float(np.float32(a[1]))],source='hold_drive')
    return dict(a=np.asarray(a,dtype='f4').tolist(),source='frozen')
def synthetic():
    h=x.read(x.RUNS/'t1098_readout/preflight/support_contract.json')
    assert len(h['train_actions'])==677 and h['d_max']==.0618029965255788
    ds=[min(math.dist(list(map(float,np.float32(a))),v) for v in h['train_actions']) for a in ACTIONS]
    assert max(ds)<=h['d_max']
    for b in (1,2):
        assert sum(command(b,k,[0.,0.])['source']=='fixed' for k in range(18))==5
        assert sum(command(b,k,[0.,0.])['source']=='hold_drive' for k in range(18))==1
        assert command(b,6,[0.,.125])['a']==[float(np.float32(.76)),float(np.float32(.125))]
    return dict(physics=0,commands=36,distances=ds)
@lru_cache(None)
def reference():
    import json
    return {z['tag']:(z['initial'],z['scene'],z['limits'],z['config']) for z in map(json.loads,(BASE/'NATIVE.jsonl').read_text().splitlines())}
@contextmanager
def checked(engine,path,name,guard):
    mj=engine[3];measured=[]
    def monitor(f,ev,arg):
        if ev!='return' or f.f_code.co_name!='apply_static_fullplant':return
        env=f.f_locals.get('env')
        if not hasattr(env,'model'):return
        m=env.model;buf=np.zeros(mj.mj_sizeModel(m),dtype=np.uint8)
        mj.mj_saveModel(m,None,buf)
        measured.append(assembly.validate_bytes(buf.tobytes()))
    with ExitStack() as stack:
        assert sys.getprofile() is None
        sys.setprofile(monitor)
        try:s,lim=stack.enter_context(n.session(engine,path,name,guard))
        finally:sys.setprofile(None)
        assert measured==[assembly.PATCH]
        m=s.env.model
        config=assembly.require_assembly(m,x.read(assembly.O/'ASSEMBLY_CONTRACT.json'))
        assert assembly.require_card(m,design()[name])
        initial,scene,limits,sha=reference()[name]
        assert s.scene==scene and lim==limits and config==sha
        x.write(path/'ASSEMBLY.json',dict(model=measured[0],config=config,scene=s.scene,name=name,initial=initial))
        yield s,lim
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
            with checked(engine,sub,name,guard) as (s,lim):
                gs=[s.env.model.geom(z).id for z in engine[1].NAMES]
                f=n.frame(s,[n.raw(s,engine[3],gs)]*4,lim)
                cold.packet(f)
                q=actor(model)
                u=q.step(np.array(f['packet'])).tolist()
                assert net.digest(net.export(q.net))==HASH
                assert x.digest(f)==reference()[name][0]
                if name.endswith('_O'):
                    assert u==x.read(x.RUNS/'t1109_fork/zero/RESULT.json')['cards'][name[:-2]]['action']
                proofs[name]=dict(initial=x.digest(f),scene=s.scene,limits=lim,action=u)
    x.write(work/'RESULT.json',dict(cards=proofs,physics=0,synthetic=synthetic()))

def capture(engine,path,name,b,guard,ledger,zero,model):
    _,panel,surface,mj,plant=engine
    path.mkdir()
    c=design()[name]
    q=actor(model)
    with checked(engine,path,name,guard) as (s,lim),ExitStack() as stack:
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
        frozen=x.read(x.RUNS/'t1136_handoff/FROZEN.json')['rows'][name+':'+('L' if b==1 else 'R')]
        support=x.read(x.RUNS/'t1098_readout/preflight/support_contract.json')
        queries,commands=[],[]
        digest=hashlib.sha256()
        while s.steps<CAP:
            guard.check(True)
            k=s.steps//100
            f=n.frame(s,inner,lim)
            frames.append(f)
            a=q.step(np.array(f['packet'])).tolist()
            if not k:assert a==zero['action']
            cmd=command(b,k,a)
            queries.append(a)
            if k==6:
                assert [name,x.digest(frames),x.digest(queries),x.digest(commands),digest.hexdigest()]==frozen['prefix']
                assert frozen['candidate']==cmd['a'] and frozen['original']==a
            commands.append(cmd['a'])
            for proposed in (a,cmd['a']):
                dist=min(math.dist(proposed,v) for v in support['train_actions'])
                if not dist<=support['d_max']:
                    x.write(path/'OUTSIDE.json',dict(command=cmd,query=a,k=k,distance=dist,point=proposed))
                    raise ValueError('outside frozen TRAIN support')
            prior=dict(frame=f,query=a,command=cmd,k=k)
            if k>=1:
                prior.update(observation_hash=x.digest([r['packet'] for r in frames[-6:]]),action_hash=x.digest(cmd['a']))
            x.line(file,prior)
            u=np.asarray(cmd['a'],dtype='f4')
            for j in range(100):
                guard.check()
                assert s.steps<CAP and ledger.tell()<14400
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
                line=x.dumps(z)+'\n'
                if step<=600:digest.update(line.encode())
                log.write(line)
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
    pins=dict(x.read(PRE)['pins'])
    for p in [PRE,O/'split_manifest.json',O/'FIELD_UNIT_MAP.json',O/'zero/RESULT.json',O/'verify/RESULT.json']:
        pins[str(p.relative_to(x.ROOT))]=x.sha(p)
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
    names=[n+s for n in sorted({k[:-2] for k in design()})[i::16] for s in ('_O','_M')]
    if role=='physical':
        model=state()
        zero=x.read(O/'verify/RESULT.json')['cards']
        with native(work,guard,False,cpu) as engine,patch.object(x,'design',design),patch.object(x,'CAP',CAP),(work/'steps.u8').open('xb',buffering=0) as ledger:
            costs={f'{name}-B{b}':capture(engine,work/f'{name}-B{b}',name,b,guard,ledger,zero[name],model) for name in names for b in (1,2)}
            assert len(costs)==8 and sum(costs.values())==ledger.tell()<=14400
            result=dict(steps=ledger.tell(),costs=costs)
    guard.check(True)
    x.write(work/'RESULT.json',result)

def supervise(role):
    import t1124_workers as w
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
    assert len(results)==16 and sum(r['steps'] for r in results)<=230400
    assert sources()==x.read(AUTH)['sources']
    x.write(work/'END.json',dict(slots=16,steps=sum(r['steps'] for r in results),elapsed=time.monotonic()-w.pilot.start))
    print(role,x.read(work/'END.json'))

def main(mode):
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert mode in ('zero','verify','physical')
        guard=x.Guard()
        pre=x.read(PRE)
        for k,h in pre['pins'].items():
            guard.check();assert x.sha(x.ROOT/k)==h,k
        assert pre['cards']==design() and pre['actor']==HASH and pre['cpu']==list(CPUS)
        assert x.read(BASE/'INDEPENDENT.json')['entry']=='PASS' and x.read(BASE/'RESULT.json')['status']=='PASS'
        if mode=='zero':
            O.mkdir()
            pid=int(os.environ['STAGE_SERVICE_PID'])
            ticks=int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19])
            x.write(O/'SERVICE.json',dict(pid=pid,ticks=ticks,unit=pre['unit'],cpu=sorted(os.sched_getaffinity(pid)),pre_sha=x.sha(PRE)))
            x.write(O/'split_manifest.json',partition())
            x.write(O/'FIELD_UNIT_MAP.json',x.unit_map())
        assert x.read(O/'SERVICE.json')['pre_sha']==x.sha(PRE)
        assert not AUTH.exists()
        if mode in ('zero','verify'):
            reset_test(O/mode,guard)
            x.write(O/mode/'RESOURCE.json',dict(parent=x.identity(),**guard.stats()))
            print('PASS',mode,flush=True)
            return
        assert x.read(O/'zero/RESULT.json')==x.read(O/'verify/RESULT.json')
        assert x.sha(O/'FIELD_UNIT_MAP.json')==x.sha(x.RUNS/'t1109_fork/FIELD_UNIT_MAP.json')
        from t1093_gru import step
        model=state();q=actor(model);h=np.zeros(24)
        for a in np.random.default_rng(1093).random((9,120)):
            h,b=step(model,h,a)
            cold.same(q.step(a),b.astype('f4'),0)
        guard.check(True)
        x.write(AUTH,dict(cards=design(),sources=sources(),zero=x.sha(O/'zero/RESULT.json'),units=x.sha(O/'FIELD_UNIT_MAP.json'),
            reward_terms=TERMS,synthetic_gru=9,actor_sha=HASH,budget=dict(steps=230400,episodes=128,MiB=256),registered=x.identity(),**x.BASE))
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
