"""Canonical unforced physics plus per-hold administrative fidelity checks."""
from pathlib import Path
import contextlib, copy, gzip, importlib.util, json, os, sys, time, traceback
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'stage/experiments/t752_recovery_retention18'))
import t752_hybrid_native as Previous
Base,F,E=Previous.Base,Previous.F,Previous.Base.C.E
sys.path.insert(0,str(HERE))
import t754_actor as A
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
    n=len(a['states']);assert len(s.q.tree_tape)>=n
    a.update({k:np.asarray([x[k] for x in s.q.tree_tape[:n]]) for k in s.q.tree_tape[0]})
    return a


class Session(Base.C.Session):
    def __init__(self,job,*args,**kwargs):
        assert not any(job.get(k,0)>0 for k in ['recovery_first','gap_teacher_first','branch_decision']), 'Unexpected forced-prefix request'
        super().__init__(job,*args,**kwargs)
        self.record_reference=job['t754_record_reference'];assert K.sha_file(self.record_reference['path'])==self.record_reference['sha256']
        self.audit_arrays=K.load_npz(self.record_reference['path'])
        self.must_match=bool(job['t754_no_baseline_gate'])
        for key,value in [('initial_native_integration',self.initial),('task_goal_xy',self.goal),
                          ('scene_sha256',np.frombuffer(bytes.fromhex(self.scene),np.uint8))]:
            assert equal(value,self.audit_arrays[key]),('initial canonical identity',key)
        assert equal(self.packet(),self.audit_arrays['states'][0])

    def step(self,forced=None,owner=0,actor_active=True):
        assert forced is None and owner==0 and actor_active
        if self.must_match:
            i=len(self.rows);b=self.audit_arrays
            assert i<len(b['states']),'ADMIN_FIDELITY: canonical termination missing'
            assert equal(self.packet(),b['states'][i]),('ADMIN_FIDELITY: packet',i)
            assert equal(self.hidden[0,0].numpy(),b['hidden_before'][i]),('ADMIN_FIDELITY: owncarry',i)
        result=super().step(forced=None,owner=0,actor_active=True)
        if self.must_match:
            row,hd=result;i=len(self.rows)-1;b=self.audit_arrays
            for key,value in zip(NAMES,row):
                actual=np.asarray(value,dtype=b[key].dtype)
                assert equal(actual,b[key][i]),('ADMIN_FIDELITY: actual hold',i,key)
            for key,value in zip(['history_poses','history_goals','history_times'],self.hist[-1]):
                assert equal(np.asarray(value),b[key][i]),('ADMIN_FIDELITY: history',i,key)
            for key,value in zip(['history_poses','history_goals','history_times'],self.w.get(self.env)):
                assert equal(np.asarray(value),b[key][i+1]),('ADMIN_FIDELITY: next history',i,key)
            assert equal(self.hb[-1],b['hidden_before'][i])
            expected_after=b['hidden_before'][i+1] if i+1<len(b['states']) else b['last_hidden_after']
            assert equal(self.ha[-1],expected_after),('ADMIN_FIDELITY: next owncarry',i)
            for key,v in self.proposal[-1].items():
                assert equal(np.asarray(v),b[key][i]),('ADMIN_FIDELITY: selected proposal',i,key)
            assert equal(hd,b['hold_sha256'][i]),('ADMIN_FIDELITY: full native witness',i)
            assert not self.q.tree_tape[-1]['gate_mode'],'ADMIN_FIDELITY: inactive baseline gate changed'
            if self.done():
                assert i+1==len(b['states']),'ADMIN_FIDELITY: early terminal'
                assert equal(E.N.K.R.integration(self.env),b['final_native_integration'])
        return result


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
            module,native,create,w,_=Base.C.C.consistent_reset.setup(F,folder/'native',p,Base.C.C.CANONICAL_SETUP)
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
            for k,v in {**q.tape[-1],**q.tree_tape[-1]}.items():assert equal(np.asarray(v),a[k][i]),(i,k)
            assert equal(np.clip(a['raw_actions'][i],-1,1).astype(np.float32),a['actions'][i])
            assert abs(F.M.E.N.K.H.rebuild(x,a['poses'][i],a['history_poses'][i],a['task_goal_xy'],a['history_goals'][i])-x).max()<=2e-6
            d0=np.linalg.norm(a['poses'][i,:2]-a['task_goal_xy']);d1=np.linalg.norm(a['next_poses'][i,:2]-a['task_goal_xy'])
            n=int(a['native_counts'][i]);gamma=F.M.E.N.K.R.GAMMA;z=gamma**n;flags=a['end_flags'][i]
            reward=-.000002*(1-z)/(1-gamma)+.03*d0-z*.03*d1*(not flags.any())
            if flags.any():reward+=gamma**(n-1)*(float(flags[1])-float(flags[0])-.5*float(flags[2]))
            assert abs(reward-a['rewards'][i])<1e-12
    assert equal(h[0,0].numpy(),a['last_hidden_after']) and q.phash()==row['policy_hash']
    reference=row['request']['job']['t754_record_reference'];assert K.sha_file(reference['path'])==reference['sha256']
    baseline=K.load_npz(reference['path'])
    for key in ['initial_native_integration','task_goal_xy','scene_sha256']:
        assert equal(a[key],baseline[key])
    if row['request']['job']['t754_no_baseline_gate']:
        assert not a['gate_mode'].any()
        for key in p['shared_reference_fields']:assert equal(a[key],baseline[key]),key
