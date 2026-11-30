"""Canonical T769 physics, with one deterministic observation-based action correction."""
import contextlib
import copy
import io
import os
import time
import traceback
from pathlib import Path

import t771_common as C
import t769_native as N

np, torch, digest = N.np, N.torch, N.digest
FRONT = np.abs(np.linspace(-135,135,48)) <= 22.5
SIGNS = {'base':0, 'drive':0, 'positive':1, 'negative':-1}


def adjust(x, base, branch, index):
    nearest = np.float32(x[:48][FRONT].min())
    assert 0 <= nearest <= 1
    strength = 0.15 * (1 - float(nearest)) if index and branch != 'base' else 0.0
    delta = np.array([-strength, SIGNS[branch]*strength] if strength else [0,0], np.float64)
    target = base.astype(np.float64) + delta
    action = np.clip(target,-1,1).astype(np.float32) if strength else base.copy()
    return nearest, delta, (np.abs(target)>1), action


def joint(s, E, partial=False):
    hp, hg, ht = s.w.get(s.env)
    parts = dict(native=E.N.K.R.integration(s.env).copy(), states=s.packet().copy(),
                 previous=s.previous.copy(), hidden=s.hidden.numpy().copy(),
                 frames=np.asarray(s.env.history).copy(),
                 history_poses=hp.copy(), history_goals=hg.copy(), history_times=ht.copy(),
                 steps=np.asarray(s.steps,np.int64), previous_count=np.asarray(s.pn,np.int64),
                 remaining=np.asarray(s.cap-s.steps,np.int64), partial=np.asarray(partial))
    return parts


def encode(data):
    buffer=io.BytesIO()
    np.savez(buffer,**data)
    return buffer.getvalue()


def write_record(number, data, bound):
    blob=encode(data)
    assert len(blob)<=bound, ('record exceeds fixed slot',len(blob))
    path=C.OUT/f'attempt_{number:02d}.npz'
    temp=path.with_suffix('.partial')
    assert not path.exists()
    with temp.open('xb') as f:
        f.write(blob)
    temp.rename(path)
    return path


def configure(p):
    owner=N.Legacy.N.C
    E=owner.E
    E.N.offline()
    E.set_out(p['out'])
    owner.ACTIVE=p
    return owner,E


def worker(pipe,index,p,counts,abort):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    N.Legacy.N.G._real_affinity(0,{p['worker_cpus'][index]})
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert not torch.cuda.is_initialized()
    def forbidden(*args,**kwargs):
        raise AssertionError('T771 model is frozen')
    torch.Tensor.backward=torch.autograd.grad=forbidden
    torch.optim.Adam.step=torch.optim.SGD.step=torch.optim.LBFGS.step=forbidden
    owner,E=configure(p)
    folder=Path(p['out'])/p['worker_group']/str(index)
    folder.mkdir(parents=True)
    wrapper=None
    last=0.0
    def guard(physical=False):
        nonlocal last
        E.L.check_stop()
        assert not abort.is_set()
        assert time.time()<p['native_stop_epoch']-3
        assert sum(counts)<p['max_physics']
        if not physical and time.monotonic()-last>5:
            C.resources()
            last=time.monotonic()
    with (folder/'console.log').open('x') as log, contextlib.redirect_stdout(N.Log(log)), contextlib.redirect_stderr(N.Log(log)):
        try:
            module,native,create,wrapper,_=owner.C.consistent_reset.setup(N.Legacy.N.F,folder/'native',p,owner.C.CANONICAL_SETUP)
            original=copy.deepcopy(module.ACTIVE)
            E.L.install_stop_handlers()
            pipe.send(dict(state='READY',pid=os.getpid(),cpu=p['worker_cpus'][index]))
            with np.load(p['baseline']['path'],allow_pickle=False) as f:
                old={k:f[k] for k in f.files}
            while (request:=pipe.recv()) is not None:
                guard()
                module.ACTIVE=copy.deepcopy(original)
                module.ACTIVE['circle_shift_x_m']=request['job']['circle_shift_x_m']
                result=episode(p,request,owner,E,native,create,wrapper,guard,counts,index,old)
                pipe.send(result)
        except BaseException:
            abort.set()
            error=dict(state='FAILED',error=traceback.format_exc(),physics=int(counts[index+1]))
            C.save(folder/'failure.json',error)
            try:
                pipe.send(error)
            except (BrokenPipeError,EOFError):
                pass
        finally:
            if wrapper:
                wrapper.close()
            pipe.close()


def episode(p,request,owner,E,native,create,wrapper,guard,counts,index,old):
    q=N.A.frozen(p,p['candidate']['path'])
    assert q.phash()==p['candidate']['policy_hash']
    q.sample=False
    q.rng=None
    q.reset_noise()
    count=0
    xy=np.empty((64112,2),np.float64)
    trace=[]
    witness=np.empty(0,np.uint8)
    s=None
    number=request['number']
    def charge():
        nonlocal count
        counts[index+1]+=1
        xy[count]=s.env.data.qpos[:2]
        count+=1
        assert sum(counts)<=p['max_physics']
    try:
        s=owner.Session(request['job'],native,create,wrapper,guard,charge,q)
        assert s.steps==0 and not s.rows
        assert np.array_equal(s.env.data.qpos[:2],s.env._pose()[:2])
        assert digest(s.initial)==p['initial']['native_hash'] and s.scene==p['initial']['scene']
        assert np.array_equal(s.packet(),old['states'][0])
        original_step=q.step
        def corrected(x,h):
            base,mu,h,extra=original_step(x,h)
            vector=base[0].numpy().astype(np.float32)
            nearest,delta,clipped,actual=adjust(x[0].numpy(),vector,request['branch'],len(s.rows))
            trace.append((vector,nearest,delta,clipped))
            return torch.from_numpy(actual[None]),mu,h,extra
        q.step=corrected
        if request.get('cancel_probe'):
            def cancel(physical=False):
                if physical:
                    raise E.L.StageStop('T771 zero-native cancel')
            s.guard=cancel
            try:
                s.step()
                raise AssertionError('expected cancel')
            except E.L.StageStop:
                assert count==0 and s.steps==0 and not s.rows and len(trace)==1
                return dict(state='CANCEL_PASS',physics=0)
        s.step()
        assert s.steps==100 and np.array_equal(s.packet(),old['states'][1])
        assert np.array_equal(s.rows[0][1],old['actions'][0]) and np.array_equal(s.digests[0],old['hold_sha256'][0])
        w=joint(s,E)
        witness=np.frombuffer(encode(w),np.uint8)
        assert len(witness)<16384
        while not s.done():
            s.step()
        full=E.payload(s)
        result=s.result()
        data=N.compact(full)
        assert len(data['states'])==len(trace) and count==int(data['native_counts'].sum())
        assert np.array_equal(full['states'][1:],full['next_states'][:-1])
        assert np.array_equal(full['states'][1:,117:119],full['actions'][:-1])
        assert np.array_equal(full['environment_rewards'],full['rewards'])
        assert not full['ownership'].any() and not full['stochastic'].any()
        if request['branch']=='base':
            assert result['collision'] and count==p['baseline']['physics']
            assert digest(full)==p['baseline']['full_payload_digest']
            assert all(np.array_equal(data[k],old[k]) for k in data)
        data.update(trace_fields(trace,count,xy,witness))
        boundary=bool((np.abs(xy[:count])>7).any())
        assert np.array_equal(xy[np.cumsum(data['native_counts'])-1],full['next_poses'][:,:2])
        path=write_record(number,data,p['record_bytes'])
        return dict(number=number,branch=request['branch'],physics=count,collision=bool(result['collision']),
                    success=bool(result['success']),timeout=bool(result['timeout']),boundary=boundary,
                    complete=bool(result['complete'] and not result['administrative_censor']),
                    remaining_m=float(result['remaining_m']),full_payload_digest=digest(full),
                    array_digest=digest(data),joint_digest=digest(w),path=str(path),sha256=C.sha(path),
                    policy_hash=q.phash(),elapsed_ticks=s.steps,forward_count=len(trace))
    except BaseException:
        if s is not None and not request.get('cancel_probe') and not (C.OUT/f'attempt_{number:02d}.npz').exists():
            data=N.compact(E.payload(s)) if s.rows else {}
            failure=encode(joint(s,E,partial=True))
            if len(witness)+len(failure)>16384:
                # Joint/failure arrays are small but use one shared bounded slot.
                raise AssertionError('combined fork and failure witness exceeded reserved bytes')
            data.update(trace_fields(trace,count,xy,witness))
            data['partial_witness']=np.frombuffer(failure,np.uint8)
            write_record(number,data,p['record_bytes'])
        raise
    finally:
        if s is not None:
            s.close()


def trace_fields(trace,count,xy,witness):
    columns=list(zip(*trace)) if trace else [[],[],[],[]]
    return dict(native_xy=xy[:count].copy(), base_command=np.asarray(columns[0],np.float32).reshape(-1,2),
                front_min=np.asarray(columns[1],np.float32), residual=np.asarray(columns[2],np.float64).reshape(-1,2),
                clipped=np.asarray(columns[3],np.bool_).reshape(-1,2), fork_witness=witness)

