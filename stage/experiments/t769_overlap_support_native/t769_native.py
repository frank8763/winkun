"""Original T703 canonical Session/physics, compact saved causal records."""
from pathlib import Path
import contextlib, copy, io, os, sys, time, traceback
import t769_common as C
sys.path.insert(0,str(C.ROOT/'stage/experiments/t699_matched_value'))
import t699_native as Legacy
sys.path.insert(0,str(C.ROOT/'stage/experiments/t703_projected_local'))
import t703_actor as A
torch,np,digest=A.torch,A.np,A.digest
FIELDS=['states','raw_actions','locations','actions','native_counts','poses','rewards','end_flags','hold_sha256']

def compact(a):
    result={k:a[k] for k in FIELDS}
    result.update(final_next_state=a['next_states'][-1],final_next_pose=a['next_poses'][-1],
                  final_native_integration=a['final_native_integration'],
                  initial_native_integration=a['initial_native_integration'],
                  scene_sha256=a['scene_sha256'],task_goal_xy=a['task_goal_xy'])
    return result

class Log:
    def __init__(self,f):self.f=f;self.n=0
    def write(self,s):self.n+=len(s.encode());assert self.n<=32768;return self.f.write(s)
    def flush(self):self.f.flush()
    def isatty(self):return False

def worker(pipe,index,p,counts,abort):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    Legacy.N.G._real_affinity(0,{p['worker_cpus'][index]})
    assert os.sched_getaffinity(0)=={p['worker_cpus'][index]}
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    assert not torch.cuda.is_initialized()
    def forbidden(*args,**kwargs):raise AssertionError('Frozen worker forbids gradients/optimizer')
    torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden
    torch.optim.Adam.step=torch.optim.SGD.step=torch.optim.LBFGS.step=forbidden
    native_owner=Legacy.N.C;E=native_owner.E
    E.N.offline();E.set_out(p['out']);native_owner.ACTIVE=p
    folder=Path(p['out'])/p.get('worker_group','workers')/str(index);folder.mkdir(parents=True)
    log=(folder/'console.log').open('x');session=wrapper=request=None
    def guard(physical=False):
        E.L.check_stop();assert not abort.is_set()
        assert time.time()<p['native_stop_epoch']-5
        assert sum(counts)<p['max_physics']
        if not physical and time.monotonic()-last[0]>5:
            C.resources();last[0]=time.monotonic()
    last=[0.]
    def charge():counts[index+1]+=1;assert sum(counts)<=p['max_physics']
    try:
        with contextlib.redirect_stdout(Log(log)),contextlib.redirect_stderr(Log(log)):
            module,native,create,wrapper,_=native_owner.C.consistent_reset.setup(Legacy.N.F,folder/'native',p,native_owner.C.CANONICAL_SETUP)
            original=copy.deepcopy(module.ACTIVE);E.L.install_stop_handlers()
            pipe.send(dict(state='READY',pid=os.getpid(),cpu=p['worker_cpus'][index]))
            while True:
                request=pipe.recv()
                if request is None:break
                guard();model=request['model'];assert C.sha(model['path'])==model['sha256']
                q=A.frozen(p,model['path']);q.sample=False;q.rng=None;q.reset_noise()
                assert q.phash()==model['policy_hash']
                job=request['job'];module.ACTIVE=copy.deepcopy(original)
                module.ACTIVE['circle_shift_x_m']=job.get('circle_shift_x_m',original['circle_shift_x_m'])
                before=int(counts[index+1]);session=native_owner.Session(job,native,create,wrapper,guard,charge,q)
                assert session.steps==0 and not session.rows
                if request.get('cancel_probe'):
                    def cancel(physical=False):
                        if physical:raise E.L.StageStop('T769 zero-native cancellation')
                    session.guard=cancel
                    try:session.step();raise AssertionError('Cancellation missing')
                    except E.L.StageStop:pass
                    assert session.steps==0 and not session.rows
                    session.close();session=None;pipe.send(dict(state='CANCEL_PASS',physics=0));continue
                while not session.done():session.step()
                full=E.payload(session);result=session.result()
                assert np.array_equal(full['states'][1:],full['next_states'][:-1])
                assert np.array_equal(full['states'][1:,117:119],full['actions'][:-1])
                assert np.array_equal(full['actions'],np.clip(full['raw_actions'],-1,1).astype(np.float32))
                assert np.array_equal(full['environment_rewards'],full['rewards'])
                assert not full['ownership'].any() and not full['stochastic'].any()
                assert result['complete'] and not result['administrative_censor']
                data=compact(full)
                row={k:result[k] for k in ['complete','collision','success','timeout','administrative_censor','remaining_m']}
                row.update(physics=int(counts[index+1])-before,job_id=job['id'],policy_hash=q.phash(),
                           full_payload_digest=digest(full),array_digest=digest(data),
                           initial_packet_sha256=digest(full['states'][0]),
                           initial_native_sha256=digest(full['initial_native_integration']),
                           scene_sha256=bytes(full['scene_sha256']).hex(),pid=os.getpid(),
                           boundary=bool((np.abs(full['poses'][:,:2])>7).any()),
                           boundary_including_terminal=bool((np.abs(np.vstack([full['poses'],full['next_poses'][-1]]))[:,:2]>7).any()),
                           actual_unforced=True,job=job,model=model)
                if request.get('baseline_reference'):
                    ref=request['baseline_reference'];assert C.sha(ref['path'])==ref['sha256']
                    old=Legacy.T.R.E.N.S.arrays(ref['path'])
                    assert set(full)==set(old),('Canonical payload fields differ',set(full)^set(old))
                    assert all(np.array_equal(full[k],old[k]) for k in full), 'Baseline anchor is not exact'
                    assert row['physics']==ref['physics']
                    row['baseline_full_payload_exact']=True
                assert int(data['native_counts'].sum())==row['physics']<=job['case']['step_cap']
                session.close();session=None;pipe.send((data,row))
    except BaseException:
        abort.set();failure=dict(state='FAILED',error=traceback.format_exc(),worker=index,physics=int(counts[index+1]),request=request)
        if session is not None:
            data=compact(E.payload(session)) if session.rows else {}
            data.update(partial_native_integration=E.N.K.R.integration(session.env).copy(),partial_native_steps=np.asarray(session.steps,np.int64),partial_packet=session.packet().copy())
            b=io.BytesIO();np.savez(b,**data);assert b.tell()<=p['max_failure_bytes_each']
            (Path(p['out'])/f'failure_worker_{index}.npz').write_bytes(b.getvalue())
        C.save(folder/'failure.json',failure)
        try:pipe.send(failure)
        except BaseException:pass
    finally:
        if session:session.close()
        if wrapper:wrapper.close()
        log.close();pipe.close()

def inspect(p,data,row):
    assert digest(data)==row['array_digest'] and row['complete'] and row['actual_unforced'] and not row['administrative_censor']
    assert data['states'].dtype==np.float32 and data['states'].shape[1:]==(120,) and len(data['states'])<=642
    assert int(data['native_counts'].sum())==row['physics']<=row['job']['case']['step_cap']
    assert (data['native_counts']>0).all() and (data['native_counts']<=100).all()
    assert not data['end_flags'][:-1].any() and data['end_flags'][-1].tolist()==[int(row['collision']),int(row['success']),int(row['timeout'])]
    q=A.frozen(p,row['model']['path']);assert q.phash()==row['policy_hash'];q.sample=False;q.rng=None;q.reset_noise();h=None
    with torch.no_grad():
        for i,x in enumerate(data['states']):
            if i%64==0:C.guard('audit')
            command,mu,h,_=q.step(torch.tensor(x[None]),h)
            assert np.array_equal(command[0].numpy().astype(np.float32).view(np.uint32),data['actions'][i].view(np.uint32)),(row['job_id'],i,'command')
            assert np.array_equal(mu[0].numpy(),data['raw_actions'][i])
            if i:assert np.array_equal(x[117:119],data['actions'][i-1])
            p0=data['poses'][i];p1=data['poses'][i+1] if i+1<len(data['states']) else data['final_next_pose'];goal=data['task_goal_xy']
            gamma=p['gamma_native'];n=int(data['native_counts'][i]);z=gamma**n;flags=data['end_flags'][i]
            reward=-.000002*(1-z)/(1-gamma)+.03*np.linalg.norm(p0[:2]-goal)-z*.03*np.linalg.norm(p1[:2]-goal)*(not flags.any())
            if flags.any():reward+=gamma**(n-1)*(float(flags[1])-float(flags[0])-.5*float(flags[2]))
            assert abs(reward-float(data['rewards'][i]))<1e-12
    assert np.array_equal(np.clip(data['raw_actions'],-1,1).astype(np.float32),data['actions'])
    assert digest(data['states'][0])==row['initial_packet_sha256'] and digest(data['initial_native_integration'])==row['initial_native_sha256']
    return True
