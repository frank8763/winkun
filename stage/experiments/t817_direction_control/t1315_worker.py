"""One worker owns one directory. No worker retries or outcome-dependent branches."""
from t1178_control import *
from t1315_algebra import *
import numpy as np
from collections import deque
from unittest.mock import patch

class Guard:
    def __init__(self,parent,cpu):
        self.pp=parent;self.cpu=cpu;self.last=0.
    def check(self,force=False):
        t=time.monotonic()
        if force or t-self.last>.12:
            assert not (O/'STOP').exists() and t-self.pp['start']<890
            assert os.getppid()==self.pp['pid'] and ticks(os.getppid())==self.pp['ticks']
            assert os.sched_getaffinity(0)=={self.cpu}
            self.last=t

def initial(g,engine,s,lim):
    from t1313_zero import invariants
    e=s.env
    prior=float(e.prev_goal_dist)
    e.prev_goal_dist=float(e._goal_state()[1])
    assert abs(e.prev_goal_dist-math.dist(e.data.qpos[:2],e.goal_xy))<1e-10
    ids=[s.env.model.geom(key).id for key in engine[1].NAMES]
    inner=deque([g.n.raw(s,engine[3],ids)]*4,maxlen=4)
    f=g.n.frame(s,inner,lim)
    assert f['step']==0 and f['time']==0 and len(f['packet'])==120 and lim['dt']==.002
    return dict(frame=g.x.digest(f),state=invariants(s),scene=s.scene,limits=lim,reset_goal_distance=e.prev_goal_dist,factory_distance=prior),f,inner,ids

def zero(g,engine,work,guard,cards_,cold):
    import t1315_cold as audit
    from t1093_gru import step
    from t1313_zero import invariants
    d={};model=base()
    if cold:
        world=audit.World()
        state={n:np.array(a) for n,a in model.items()}
    else:
        import torch
    for name,card in cards_.items():
        sub=work/name;sub.mkdir();guard.check(True)
        put(sub/'RESET.json',dict(name=name,zero=True))
        with g.n.session(engine,sub,name,guard) as (s,lim):
            proof,f,_,_=initial(g,engine,s,lim)
            put(sub/'QUERY.json',dict(initial=proof))
            if cold:
                world.reset(card);world.check_frame(f);audit.packet(f)
                h,a=step(state,np.zeros(24),np.asarray(f['packet']))
                u=a.astype('f4')
                surf=world.surface(f['qpos'],0)
            else:
                actor=g.net.Policy(torch,model,None,84)
                u=actor.step(np.array(f['packet']))
                e=s.env
                surf=engine[2].snapshot(engine[3],e.model,engine[3].MjData(e.model),
                    engine[2].prior.geometry_pairs(e),e.data.qpos,False)
            assert proof['state']==invariants(s) and np.min(surf[:3])>0 and surf[2]>.15
            d[name]=dict(**proof,action=u.tolist(),gap=np.asarray(surf[:3]).tolist())
    return d

def one(g,engine,guard,work,cards_,key,weights,zero_):
    import torch
    name,a=key;card=cards_[name]
    path=work/(name+'_'+a);path.mkdir()
    put(path/'ATTEMPT.json',dict(name=name,arm=a,policy=g.net.digest(weights),**who()))
    q=g.net.Policy(torch,weights,None,CAP//100)
    q.net.requires_grad_(False)
    _,panel,surface,mj,plant=engine
    with g.n.session(engine,path,name,guard) as (s,lim), (path/'steps.u8').open('xb',buffering=0) as ledger, (path/'queries.u8').open('xb',buffering=0) as queries:
        proof,f,inner,gs=initial(g,engine,s,lim)
        assert all(v==zero_[name][k] for k,v in proof.items()),(name,proof,zero_[name])
        e=s.env;m=e.model
        xy=tracks(card)
        place=panel.fixture(m,gs,xy)
        pairs=surface.prior.geometry_pairs(e);scratch=mj.MjData(m)
        assert len(pairs)==78 and len(e.data.qpos)==20
        frames=[];actions=[]
        arrays={k:np.empty((CAP,*shape),dtype=bool if k in ('flags','hit') else float)
              for k,shape in dict(clock=(),reward=(),terms=(10,),entered=(2,),center=(2,),ctrl=(4,),flags=(4,),hit=(3,)).items()}
        geom=np.empty((CAP+1,10));pos=np.empty((CAP+1,20))
        def record(k):
            pos[k]=e.data.qpos
            geom[k]=surface.snapshot(mj,m,scratch,pairs,e.data.qpos,False)
        record(0)
        while s.steps<CAP:
            guard.check(True)
            assert s.steps==100*len(frames)
            if s.steps:f=g.n.frame(s,inner,lim)
            frames.append(f)
            queries.write(b'1')
            u=q.step(np.asarray(f['packet']));actions.append(u.copy())
            assert np.isfinite(u).all() and max(abs(u))<=1
            for j in range(100):
                guard.check()
                i=s.steps
                assert i<CAP
                place(i+1)
                s.obs,r,s.term,s.trunc,s.info=s.native.step_checked(e,u)
                ledger.write(b'1')
                s.steps+=1
                assert s.steps==int(e.step_count) and np.array_equal(e.data.geom_xpos[gs,:2],xy[s.steps])
                if not i:assert abs(s.info['goal_progress']-(proof['reset_goal_distance']-s.info['goal_dist']))<1.e-10
                rec=plant.get_last_step_record(e.data)
                assert rec['physics_calls']==1
                flags=[bool(s.info['collision']),bool(s.info['reach_goal']),bool(s.trunc),bool(max(abs(e.data.qpos[:2]))>7.5)]
                hit=sorted(panel.base.ref.contacts(e,mj)) if flags[0] else []
                assert all(t in panel.NAMES[:3] for t in hit) and bool(hit)==flags[0]
                record(s.steps)
                terms=[float(s.info['reward_'+t]) for t in g.TERMS]
                assert abs(sum(terms)-r)<1e-10 and math.isfinite(r)
                arrays['clock'][i]=e.data.time;arrays['reward'][i]=r;arrays['terms'][i]=terms
                arrays['entered'][i]=rec['action_entering_dense_step']
                arrays['center'][i]=[rec['rear_mean'],rec['center_steer']]
                arrays['ctrl'][i]=e.data.ctrl[lim['actuator_indices']]
                arrays['flags'][i]=flags;arrays['hit'][i]=[v in hit for v in panel.NAMES[:3]]
                if any(flags):break
                if s.steps%100 in (97,98,99,0):inner.append(g.n.raw(s,mj,gs))
            s.previous=u;s.pn=j+1
            if any(flags):break
        n=s.steps
        assert any(flags) and ledger.tell()==n and queries.tell()==len(frames) and g.net.digest(g.net.export(q.net))==g.net.digest(weights)
        put(path/'FRAMES.json',dict(limits=lim,frames=frames))
        with (path/'TRACE.npz').open('xb') as file:
            np.savez(file,qpos=pos[:n+1],surface=geom[:n+1],actions=np.stack(actions),**{k:v[:n] for k,v in arrays.items()})
            file.flush();os.fsync(file.fileno())
    return dict(steps=n,queries=len(frames),policy=g.net.digest(weights),initial=proof['state'],
        payload={rel(path/v):sha(path/v) for v in ('FRAMES.json','TRACE.npz','steps.u8','queries.u8','ATTEMPT.json')})

def work(role,i,root,guard,reg):
    import t1097_returns as g
    cc=reg['cards']
    mode=role.split('_')[0]
    if role.endswith('_AUDIT'):
        from t1315_cold import inspect
        origin=O/mode
        seal=load(origin/'SEAL.json')
        state=states(mode)
        ret={}
        for name,a in jobs(mode)[i::16]:
            guard.check(True)
            k=name+'_'+a
            entry=seal['episodes'][k]
            verify(entry['payload'])
            assert g.net.digest(state[a])==entry['policy']
            ret[k]=inspect(origin/('slot%02d'%i)/k,cc[name],state[a])
            assert ret[k]['steps']==entry['steps'] and ret[k]['decisions']==entry['queries']
        return ret
    probe=role.startswith('ZERO')
    if not probe:
        weights=states(role)
        starts=load(O/'ZERO_MAIN'/'slot00'/'DONE.json')['data']
    cpu=guard.cpu
    with patch.object(g.x,'design',lambda:cc),patch.object(g.x,'CAP',CAP),g.native(root,guard,probe,cpu) as engine:
        if probe:return zero(g,engine,root,guard,cc,role=='ZERO_COLD')
        return {k+'_'+a:one(g,engine,guard,root,cc,(k,a),weights[a],starts) for k,a in jobs(role)[i::16]}

def entry():
    role=sys.argv[1];i=int(sys.argv[2])
    assert role in ('ZERO_COLD','ZERO_MAIN','TRAIN','EVAL','TRAIN_AUDIT','EVAL_AUDIT')
    folder=O/role;parent=load(folder/'START.json');reg=load(O/'REGISTRATION.json')
    assert parent['registration']==sha(O/'REGISTRATION.json')==os.environ['T1315_REG'] and reg['pid']==os.getppid()
    cpu=14 if role.startswith('ZERO') else CPUS[i]
    assert os.sched_getaffinity(0)=={cpu}
    guard=Guard(parent,cpu);guard.check(True)
    root=folder/('slot%02d'%i);root.mkdir();put(root/'IDENTITY.json',who())
    fd=os.open(ROOT,os.O_RDONLY|os.O_DIRECTORY)
    try:
        try:
            data=work(role,i,root,guard,reg)
            cwd=str(Path.cwd())
            put(root/'PERSISTED.json',dict(data=data,final_cwd=cwd,**who()))
        finally:
            os.fchdir(fd);os.close(fd)
        guard.check(True)
        assert Path.cwd()==ROOT and cwd in (str(ROOT),str(ROOT/'stage/runtime/mk-mini'))
        put(root/'DONE.json',dict(data=data,role=role,reg=parent['registration'],persisted=sha(root/'PERSISTED.json'),**who()))
    except BaseException:
        put(root/'EXCEPTION.json',dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':entry()
