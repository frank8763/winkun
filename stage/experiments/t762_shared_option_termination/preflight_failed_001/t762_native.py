"""Frozen held-out physics; no canonical outcomes or forced actions."""
from pathlib import Path
import contextlib, copy, gzip, importlib.util, json, os, sys, time, traceback
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'stage/experiments/t752_recovery_retention18'))
import t752_hybrid_native as Previous
Base,F,E=Previous.Base,Previous.F,Previous.Base.C.E
sys.path.insert(0,str(ROOT/'stage/experiments/t754_protected_option_validation'))
import t762_actor as A
import t754_codec as K
np,torch,digest=A.np,A.torch,A.digest
NORMAL=Previous.NORMAL
NAMES=['states','actions','native_counts','next_states','poses','next_poses','end_flags','rewards']


class BoundedLog:
    def __init__(self,file,limit):self.file,self.limit,self.size=file,limit,0
    def write(self,value):
        count=len(value.encode());assert self.size+count<=self.limit,'Worker console structural limit'
        self.size+=count;return self.file.write(value)
    def flush(self):self.file.flush()
    def isatty(self):return False


def equal(a,b):return K.same(np.asarray(a),np.asarray(b))


def payload(s):
    a=NORMAL(s)
    if hasattr(s.q,'tree_tape'):
        n=len(a['states']);assert len(s.q.tree_tape)>=n
        a.update({k:np.asarray([x[k] for x in s.q.tree_tape[:n]]) for k in s.q.tree_tape[0]})
    return a


def setup_native(folder,p):
    module,native,create,w,reward=Base.C.C.consistent_reset.setup(F,folder,p,Base.C.C.CANONICAL_SETUP)
    original=E.N.K.R.task_env
    def task_env(create,job):
        env,obs,actual=original(create,job)
        import mujoco
        if job['layout_id']=='nominal':return env,obs,actual
        import importlib.util
        spec=importlib.util.spec_from_file_location('t762_frozen_t761_geometry',ROOT/'stage/experiments/t761_shared_native_transfer/t761_geometry.py')
        geometry=importlib.util.module_from_spec(spec);spec.loader.exec_module(geometry);apply_layout=geometry.apply_layout
        before=E.N.K.R.integration(env).copy()
        apply_layout(env.model,p['layout_rules'][job['layout_id']])
        mujoco.mj_forward(env.model,env.data)
        # Forward recomputes derived physics but may alter warmstart; preserve
        # the complete original integration state, then rebuild kinematics.
        assert equal(before,E.N.K.R.integration(env))
        env.history.clear();obs=np.asarray(env._observation(update_history=False),np.float32)
        obs=w.alternate(env,np.asarray(job['fullfield_goal_xy']),w.get(env))
        hp,hg,ht=w.get(env);pose=np.asarray(env._pose()[:3])
        assert np.max(abs(hp-pose))<1e-10 and np.all(hg==job['fullfield_goal_xy']) and not ht.any()
        assert env.data.time==0 and not env._collision()
        for i in range(env.model.ngeom):
            name=mujoco.mj_id2name(env.model,mujoco.mjtObj.mjOBJ_GEOM,i) or ''
            if name.startswith('real_circle_obs_'):
                for point in [pose[:2],np.asarray(job['fullfield_goal_xy'])]:
                    assert np.linalg.norm(env.model.geom_pos[i,:2]-point)>float(env.model.geom_size[i,0])+.35
        return env,obs,actual
    E.N.K.R.task_env=task_env
    return module,native,create,w,reward


class Session(F.FieldSession):
    def __init__(self,job,*args,**kwargs):
        assert not any(job.get(k,0)>0 for k in ['recovery_first','gap_teacher_first','branch_decision'])
        super().__init__(job,*args,**kwargs)
        assert self.steps==0 and not self.hidden.any() and not self.rows
        if job['layout_id']=='nominal':assert self.scene==Base.C.ACTIVE['narrow_scene']
        if 'heldout_contract' in job:
            c=job['heldout_contract']
            assert self.scene==c['scene'] and digest(self.initial)==c['native_hash']
            assert digest(self.packet())==c['packet_hash'] and digest(self.goal)==c['goal_hash']

def worker(pipe,index,p,counts,abort):
    os.environ['CUDA_VISIBLE_DEVICES']='';assert not torch.cuda.is_initialized()
    Base.G._real_affinity(0,{p['stage_cpus'][index]});assert os.sched_getaffinity(0)=={p['stage_cpus'][index]}
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    def no_learning(*args,**kwargs):raise AssertionError('Frozen T754 forbids all gradients/optimizer updates')
    torch.Tensor.backward=no_learning;torch.autograd.grad=no_learning;torch.optim.Adam.step=no_learning
    E.N.offline();E.set_out(p['out']);Base.C.ACTIVE=p
    folder=Path(p['out'])/'workers'/str(index);folder.mkdir(parents=True,exist_ok=True)
    log=(folder/'console.log').open('a');session=w=None;request=None
    def guard(physical=False):
        E.L.check_stop()
        assert not abort.is_set(),'ADMIN_ABORT: another worker failed'
        assert time.time()<p['native_stop_epoch']-5,'Absolute native cutoff'
        assert sum(counts)<p['max_physics'],'Physics budget'
    def charge():counts[index+1]+=1;assert sum(counts)<=p['max_physics']
    try:
        bounded=BoundedLog(log,p['worker_log_bytes'])
        with contextlib.redirect_stdout(bounded),contextlib.redirect_stderr(bounded):
            module,native,create,w,_=setup_native(folder/'native',p)
            original=copy.deepcopy(module.ACTIVE);E.L.install_stop_handlers()
            pipe.send(dict(state='READY',pid=os.getpid(),cpu=p['stage_cpus'][index]))
            while True:
                request=pipe.recv()
                if request is None:break
                assert not abort.is_set() and request['seed'] is None and not request.get('query')
                model=request['model'];q=A.frozen(p,model);q.sample=False;q.rng=None
                job=request['job'];module.ACTIVE=copy.deepcopy(original)
                module.ACTIVE['circle_shift_x_m']=job.get('circle_shift_x_m',original['circle_shift_x_m'])
                before=counts[index+1];session=Session(job,native,create,w,guard,charge,q)
                if request.get('cancel_probe'):
                    def cancel(physical=False):
                        if physical:raise E.L.StageStop('T754 actual zero-native worker cancellation')
                    session.guard=cancel
                    try:session.step();raise AssertionError('Missing cancellation')
                    except E.L.StageStop:pass
                    assert not session.rows and session.steps==0
                    session.close();session=None;pipe.send(dict(state='CANCEL_PASS',physics=0));continue
                while not session.done():session.step()
                a=payload(session)
                source_result=session.result()
                r={k:source_result[k] for k in ['complete','collision','success','timeout','administrative_censor','physics_steps','remaining_m']}
                r.update(terminal_contact_count=int(session.env.data.ncon),policy_hash=q.phash(),physics=counts[index+1]-before,
                    array_digest=digest(a),array_hashes={k:digest(v) for k,v in a.items()},
                    integration_sha256=digest(a['final_native_integration']),pid=os.getpid(),cpu=p['stage_cpus'][index],
                    teacher=False,teacher_first=None,actual_unforced=True)
                session.close();session=None;pipe.send((a,r))
    except BaseException:
        error=traceback.format_exc();abort.set()
        # All seven workers own distinct files, including simultaneous late failures.
        failure=dict(error=error,physics=counts[index+1],request=request,administrative_fidelity_failure=True)
        if session is not None:
            a=payload(session) if session.rows else {}
            a.update(partial_native_integration=E.N.K.R.integration(session.env).copy(),
                partial_native_steps=np.asarray(session.steps,np.int64),partial_packet=session.packet().copy())
            if session.q.tape:
                a.update({'partial_proposal_'+k:np.asarray(v) for k,v in session.q.tape[-1].items()})
            b=__import__('io').BytesIO();np.savez(b,**a);blob=b.getvalue()
            assert len(blob)<=p['failure_file_bytes'],('Failure-prefix reserve exceeded',len(blob))
            path=Path(p['out'])/f'failure_worker_{index}.npz';assert not path.exists();path.write_bytes(blob)
            failure['available_full_prefix']=str(path);failure['sha256']=K.sha_bytes(blob)
        (folder/'failure.json').write_text(json.dumps(failure,indent=2)+'\n')
        try:pipe.send(dict(state='FAILED',error=error,worker=index))
        except BaseException:pass
    finally:
        if session:session.close()
        if w:w.close()
        log.close();pipe.close()


def inspect(p,a,row):
    assert row['seed'] is None and not row['teacher'] and row['actual_unforced']
    assert not a['ownership'].any() and not a['stochastic'].any()
    assert a['states'].dtype==np.dtype('float32') and a['states'].shape[1:]==(120,)
    assert a['actions'].dtype==np.dtype('float32')
    assert np.array_equal(a['states'][1:],a['next_states'][:-1])
    assert np.array_equal(a['states'][1:,117:119],a['actions'][:-1])
    assert (a['native_counts']>0).all() and (a['native_counts']<=100).all()
    assert int(a['native_counts'].sum())==row['physics']<=row['request']['job']['case']['step_cap']
    assert not a['end_flags'][:-1].any() and a['end_flags'][-1].sum()==1
    assert a['end_flags'][-1].tolist()==[int(row['collision']),int(row['success']),int(row['timeout'])]
    assert row['complete'] and not row['administrative_censor']
    assert equal(a['environment_rewards'],a['rewards'])
    assert set(a)==set(row['array_hashes']) and all(digest(v)==row['array_hashes'][k] for k,v in a.items())
    assert digest(a)==row['array_digest'] and digest(a['final_native_integration'])==row['integration_sha256']
    q=A.frozen(p,row['request']['model']);assert q.phash()==row['policy_hash'];h=None
    with torch.no_grad():
        for i,x in enumerate(a['states']):
            before=np.zeros(64,np.float64) if h is None else h[0,0].numpy().copy()
            command,_,h,_=q.step(torch.tensor(x[None]),h)
            assert equal(before,a['hidden_before'][i]) and equal(command[0].numpy(),a['actions'][i])
            for k,v in {**q.tape[-1],**(q.tree_tape[-1] if hasattr(q,'tree_tape') else {})}.items():assert equal(np.asarray(v),a[k][i]),(i,k)
            assert equal(np.clip(a['raw_actions'][i],-1,1).astype(np.float32),a['actions'][i])
            assert abs(F.M.E.N.K.H.rebuild(x,a['poses'][i],a['history_poses'][i],a['task_goal_xy'],a['history_goals'][i])-x).max()<=2e-6
            d0=np.linalg.norm(a['poses'][i,:2]-a['task_goal_xy']);d1=np.linalg.norm(a['next_poses'][i,:2]-a['task_goal_xy'])
            n=int(a['native_counts'][i]);gamma=F.M.E.N.K.R.GAMMA;z=gamma**n;flags=a['end_flags'][i]
            reward=-.000002*(1-z)/(1-gamma)+.03*d0-z*.03*d1*(not flags.any())
            if flags.any():reward+=gamma**(n-1)*(float(flags[1])-float(flags[0])-.5*float(flags[2]))
            assert abs(reward-a['rewards'][i])<1e-12
    assert equal(h[0,0].numpy(),a['last_hidden_after']) and q.phash()==row['policy_hash']
    job=row['request']['job'];c=job['heldout_contract']
    assert digest(a['initial_native_integration'])==c['native_hash']
    assert digest(a['states'][0])==c['packet_hash'] and digest(a['task_goal_xy'])==c['goal_hash']
    assert bytes(a['scene_sha256']).hex()==c['scene']
    assert np.max(abs(a['poses'][0]-job['fullfield_start_pose']))<1e-10
    assert equal(a['task_goal_xy'],np.asarray(job['fullfield_goal_xy']))
