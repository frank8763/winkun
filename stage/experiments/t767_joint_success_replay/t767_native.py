"""Direct current-policy native episodes; one owned CPU worker, no forced actions."""
from pathlib import Path
import contextlib
import copy
import io
import json
import os
import sys
import time
import traceback
import t767_common as C
import t767_actor as A

sys.path.insert(0, str(C.ROOT / 'stage/experiments/t761_shared_native_transfer'))
import t761_native as N
np, torch, digest = A.np, A.torch, A.digest

FIELDS = ['states', 'raw_actions', 'locations', 'actions', 'native_counts',
          'poses', 'rewards', 'end_flags', 'hold_sha256']

def compact(a):
    result = {k:a[k] for k in FIELDS}
    result.update(final_next_state=a['next_states'][-1],
                  final_next_pose=a['next_poses'][-1],
                  final_native_integration=a['final_native_integration'],
                  initial_native_integration=a['initial_native_integration'],
                  scene_sha256=a['scene_sha256'], task_goal_xy=a['task_goal_xy'])
    return result

def worker(pipe, p, counts, abort):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    N.Base.G._real_affinity(0, {8})
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    # All gradients and optimizer calls are parent-only and independently replayed.
    def forbidden(*args, **kwargs):
        raise AssertionError('Native worker cannot train')
    torch.Tensor.backward = forbidden
    torch.autograd.grad = forbidden
    torch.optim.Adam.step = forbidden
    N.E.N.offline(); N.E.set_out(str(C.OUT)); N.Base.C.ACTIVE = p
    folder = C.OUT / p.get('worker_folder', 'worker'); folder.mkdir()
    log = (folder / 'console.log').open('x')
    session = wrapper = request = None
    def guard(physical=False):
        N.E.L.check_stop()
        assert not abort.is_set()
        assert time.time() < p['native_stop_epoch'] - 5
        assert sum(counts) < p['max_physics']
        if not physical:
            # Yield between native holds if another owner's physical cores overlap.
            # Do not inspect Phase data or alter its processes.
            while True:
                try:
                    C.resources()
                    break
                except AssertionError as error:
                    assert error.args and isinstance(error.args[0], tuple)
                    assert str(error.args[0][0]).startswith('Phase physical CPU overlap')
                    assert time.time() < p['native_stop_epoch'] - 5
                    assert not abort.is_set()
                    time.sleep(.5)
    def charge():
        counts[1] += 1
        assert sum(counts) <= p['max_physics']
    try:
        with contextlib.redirect_stdout(N.BoundedLog(log, 32768)), contextlib.redirect_stderr(N.BoundedLog(log, 32768)):
            module, native, create, wrapper, _ = N.setup_native(folder / 'native', p)
            original = copy.deepcopy(module.ACTIVE)
            N.E.L.install_stop_handlers()
            pipe.send({'state':'READY', 'pid':os.getpid()})
            while True:
                request = pipe.recv()
                if request is None:
                    break
                guard()
                q = A.frozen(p, request['model'])
                q.sample = request['seed'] is not None
                q.rng = None if request['seed'] is None else A.CorrelatedGenerator(np.random.default_rng(request['seed']))
                q.reset_noise()
                job = request['job']
                module.ACTIVE = copy.deepcopy(original)
                module.ACTIVE['circle_shift_x_m'] = job['circle_shift_x_m']
                before = int(counts[1])
                session = N.Session(job, native, create, wrapper, guard, charge, q)
                if request.get('cancel_probe'):
                    def cancel(physical=False):
                        if physical:
                            raise N.E.L.StageStop('T767 zero-step cancellation fixture')
                    session.guard = cancel
                    try:
                        session.step()
                        raise AssertionError('Cancellation did not occur')
                    except N.E.L.StageStop:
                        pass
                    assert session.steps == 0 and not session.rows
                    session.close(); session = None
                    pipe.send({'state':'CANCEL_PASS', 'physics':0})
                    continue
                while not session.done():
                    session.step()
                full = N.payload(session)
                result = session.result()
                assert np.array_equal(full['states'][1:], full['next_states'][:-1])
                assert np.array_equal(full['states'][1:,117:119], full['actions'][:-1])
                assert np.array_equal(full['actions'], np.clip(full['raw_actions'], -1, 1).astype(np.float32))
                assert np.array_equal(full['environment_rewards'], full['rewards'])
                assert not full['ownership'].any()
                assert full['stochastic'].all() if q.sample else not full['stochastic'].any()
                assert result['complete'] and not result['administrative_censor']
                a = compact(full)
                row = {k:result[k] for k in ['complete','collision','success','timeout','administrative_censor','remaining_m']}
                row.update(physics=int(counts[1])-before, job_id=job['id'], seed=request['seed'],
                           policy_hash=q.phash(), array_digest=digest(a),
                           full_payload_digest=digest(full), pid=os.getpid(),
                           boundary=bool((np.abs(np.vstack([full['poses'], full['next_poses'][-1]]))[:,:2]>7).any()),
                           actual_unforced=True, task=job, model=request['model'])
                assert row['physics'] == int(a['native_counts'].sum())
                assert not a['end_flags'][:-1].any() and a['end_flags'][-1].sum() == 1
                session.close(); session = None
                pipe.send((a, row))
    except BaseException:
        abort.set()
        failure = {'state':'FAILED', 'error':traceback.format_exc(), 'physics':int(counts[1]), 'request':request}
        if session is not None:
            a = compact(N.payload(session)) if session.rows else {}
            a.update(partial_native_integration=N.E.N.K.R.integration(session.env).copy(),
                     partial_native_steps=np.asarray(session.steps, np.int64),
                     partial_packet=session.packet().copy())
            b = io.BytesIO(); np.savez(b, **a)
            assert b.tell() <= 430000
            with (C.OUT / 'failure_worker.npz').open('xb') as file:
                file.write(b.getvalue())
        C.save(C.OUT / 'worker_failure.json', failure)
        try:
            pipe.send(failure)
        except BaseException:
            pass
    finally:
        if session:
            session.close()
        if wrapper:
            wrapper.close()
        log.close(); pipe.close()

def inspect(p, a, row, model):
    assert digest(a) == row['array_digest']
    assert row['complete'] and row['actual_unforced'] and not row['administrative_censor']
    assert a['states'].dtype == np.float32 and a['states'].shape[1:] == (120,)
    assert len(a['states']) <= 642
    assert int(a['native_counts'].sum()) == row['physics'] <= 64112
    assert (a['native_counts']>0).all() and (a['native_counts']<=100).all()
    assert not a['end_flags'][:-1].any()
    assert a['end_flags'][-1].tolist() == [int(row['collision']),int(row['success']),int(row['timeout'])]
    q = A.frozen(p, model)
    assert q.phash() == row['policy_hash']
    _, _, loc = A.features(q, a)
    if row['seed'] is None:
        assert np.array_equal(loc.numpy(), a['raw_actions'])
    else:
        noise = A.correlated_draws(row['seed'],len(loc))
        assert np.array_equal(loc.numpy()+.15*noise, a['raw_actions'])
    goal = a['task_goal_xy']
    for i in range(len(loc)):
        p0 = a['poses'][i]
        p1 = a['poses'][i+1] if i+1 < len(loc) else a['final_next_pose']
        d0 = np.linalg.norm(p0[:2]-goal); d1 = np.linalg.norm(p1[:2]-goal)
        n = int(a['native_counts'][i]); gamma = p['gamma_native']; z = gamma**n
        flags = a['end_flags'][i]
        reward = -.000002*(1-z)/(1-gamma)+.03*d0-z*.03*d1*(not flags.any())
        if flags.any():
            reward += gamma**(n-1)*(float(flags[1])-float(flags[0])-.5*float(flags[2]))
        assert abs(reward-float(a['rewards'][i])) < 1e-12
    return True
