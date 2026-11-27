"""Original canonical physics; explicit dual-policy causal execution audit."""
from pathlib import Path
import importlib.util, os
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('t752_hybrid_native_controller',HERE/'run.py')
C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
import t752_tree_actor as A
N=C.M.N;Base=N.N;F=Base.F;np,torch=A.np,A.torch
NORMAL=Base.C.E.payload


class Session(Base.C.Session):
    def __init__(self,job,*args,**kwargs):
        super().__init__(job,*args,**kwargs)
        if Base.C.ACTIVE.get('contract_probe'):
            import inspect
            contract=dict(state='ZERO_NATIVE_ACTUAL_FACTORY',steps=self.steps,
                vehicle_class=type(self.env).__name__,goal_xy=self.goal.tolist(),
                native_step_source=inspect.getsource(self.native.step_checked),
                env_step_source=inspect.getsource(self.env.step),
                action_mapping_source=inspect.getsource(self.env._policy_to_commands),
                action_mapping_minus1=list(self.env._policy_to_commands(np.asarray([-1.,0.],np.float32))),
                action_mapping_zero=list(self.env._policy_to_commands(np.asarray([0.,0.],np.float32))),
                action_mapping_plus1=list(self.env._policy_to_commands(np.asarray([1.,0.],np.float32))))
            C.save(Path(Base.C.ACTIVE['out'])/'ACTUAL_FACTORY_CONTRACT.json',contract)


def payload(session,tape=None):
    a=NORMAL(session,tape)
    assert len(session.q.tree_tape)==len(a['states'])
    a.update({key:np.asarray([x[key] for x in session.q.tree_tape]) for key in session.q.tree_tape[0]})
    return a


def worker(pipe,index,p,counts):
    Base.C.ACTIVE=p;real=Base.G._real_affinity
    def pin(pid,mask):return real(pid,{p['stage_cpus'][index]}) if pid==0 and set(mask)=={index} else real(pid,mask)
    os.sched_setaffinity=pin;Base.G.T.Session=Session
    Base.G.B.native_setup=lambda folder,pc:Base.C.C.consistent_reset.setup(F,folder,pc,Base.C.C.CANONICAL_SETUP)
    Base.P.frozen=A.frozen;Base.C.E.payload=payload
    Base.G.T.worker(pipe,index,p,counts)


def inspect(p,a,row):
    assert row['seed'] is None and not row['teacher']
    assert not a['ownership'].any() and not a['stochastic'].any()
    assert a['states'].dtype==np.float32 and a['states'].shape[1:]==(120,)
    assert a['actions'].dtype==np.float32 and a['actions'].shape==(len(a['states']),2)
    assert set(a)==set(row['array_hashes'])
    assert all(A.digest(v)==row['array_hashes'][k] for k,v in a.items())
    assert A.digest(a)==row['array_digest']
    assert np.array_equal(a['states'][1:],a['next_states'][:-1])
    assert np.array_equal(a['states'][1:,117:119],a['actions'][:-1])
    assert (a['native_counts']>0).all() and (a['native_counts']<=100).all()
    assert int(a['native_counts'].sum())==row['physics']<=row['request']['job']['case']['step_cap']
    assert not a['end_flags'][:-1].any() and a['end_flags'][-1].sum()==1
    assert a['end_flags'][-1].tolist()==[int(row['collision']),int(row['success']),int(row['timeout'])]
    assert row['complete'] and not row['administrative_censor']
    assert np.array_equal(a['environment_rewards'],a['rewards'])
    assert a['hold_sha256'].shape==(len(a['states']),32)
    assert A.digest(a['final_native_integration'])==row['integration_sha256']
    q=A.frozen(p,row['request']['model']);q.reset_noise();h=None
    assert q.phash()==row['policy_hash']
    with torch.no_grad():
        ticks=0
        for i,x in enumerate(a['states']):
            hb=np.zeros(64) if h is None else h[0,0].numpy().copy()
            command,loc,h,_=q.step(torch.tensor(x[None]),h)
            assert np.array_equal(hb,a['hidden_before'][i])
            for k,v in {**q.tape[-1],**q.tree_tape[-1]}.items():
                assert np.array_equal(np.asarray(v),a[k][i]),(i,k)
            assert np.array_equal(command[0].numpy(),a['actions'][i])
            assert np.array_equal(np.clip(a['raw_actions'][i],-1,1).astype(np.float32),a['actions'][i])
            assert int(a['tree_ticks'][i,0])==ticks
            ticks+=int(a['native_counts'][i])
            assert np.abs(F.M.E.N.K.H.rebuild(x,a['poses'][i],a['history_poses'][i],a['task_goal_xy'],a['history_goals'][i])-x).max()<=2e-6
            d0=np.linalg.norm(a['poses'][i,:2]-a['task_goal_xy']);d1=np.linalg.norm(a['next_poses'][i,:2]-a['task_goal_xy'])
            assert abs(10.*float(x[48])-min(20.,d0))<2e-5,'Deployable range contract'
            n=int(a['native_counts'][i]);z=F.M.E.N.K.R.GAMMA**n;f=a['end_flags'][i]
            reward=-.000002*(1-z)/(1-F.M.E.N.K.R.GAMMA)+.03*d0-z*.03*d1*(not f.any())
            if f.any():reward+=F.M.E.N.K.R.GAMMA**(n-1)*(float(f[1])-float(f[0])-.5*float(f[2]))
            assert abs(reward-a['rewards'][i])<1e-12
    assert np.array_equal(h[0,0].numpy(),a['last_hidden_after'])
    assert int(a['tree_entries'].max())<=A.CONFIG['max_entries']
    assert q.phash()==row['policy_hash'],'Frozen modules changed'
    timing={x['id']:x for x in p['timing_rows']}[row['job_id']]
    before=Base.C.E.N.S.arrays(timing['path'])
    first=int(np.where(a['tree_reason']==1)[0][0])
    assert not (np.abs(a['poses'][:first+1,:2])>7).any(),'Already outside before early handoff'
    for key in ['states','actions','native_counts','poses','next_poses','history_poses','history_goals','history_times']:
        assert np.array_equal(a[key][:first],before[key][:first]),('normal_prefix',key)
