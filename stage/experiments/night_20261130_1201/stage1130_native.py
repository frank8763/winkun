"""Canonical two-worker physics with the frozen observation/carry residual."""
import contextlib
import copy
import os
from pathlib import Path
import time
import traceback

import mujoco

import stage1130_support as C
import stage1130_model as M
import t771_native as Existing

np, torch, digest = M.np, M.torch, M.digest


def worker(pipe, index, p, counts, abort):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    Existing.N.Legacy.N.G._real_affinity(0,{p['worker_cpus'][index]})
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert not torch.cuda.is_initialized()
    def forbidden(*args,**kwargs):
        raise AssertionError('T779 is frozen')
    torch.Tensor.backward=torch.autograd.grad=forbidden
    torch.optim.Adam.step=torch.optim.SGD.step=torch.optim.LBFGS.step=forbidden
    Existing.C=C
    owner,E=Existing.configure(p)
    folder=Path(p['out'])/p['worker_group']/str(index)
    folder.mkdir(parents=True)
    wrapper=None
    last=0.
    paused=[]
    def guard(physical=False):
        nonlocal last
        E.L.check_stop()
        assert not abort.is_set() and time.time()<p['native_stop_epoch']-3
        assert sum(counts)<p['max_physics']
        if not physical and time.monotonic()-last>5:
            C.resources()
            last=time.monotonic()
    with (folder/'console.log').open('x') as log, contextlib.redirect_stdout(Existing.N.Log(log)), contextlib.redirect_stderr(Existing.N.Log(log)):
        try:
            module,native,create,wrapper,_=owner.C.consistent_reset.setup(Existing.N.Legacy.N.F,folder/'native',p,owner.C.CANONICAL_SETUP)
            original=copy.deepcopy(module.ACTIVE)
            E.L.install_stop_handlers()
            pipe.send(dict(state='READY',pid=os.getpid(),cpu=p['worker_cpus'][index]))
            archived=M.read_npz(p['reference']['path'])
            while (request:=pipe.recv()) is not None:
                guard()
                module.ACTIVE=copy.deepcopy(original)
                if isinstance(request,dict):
                    assert request.get('cancel_probe')
                    episode_run=episode(p,request,owner,E,native,create,wrapper,guard,counts,index,archived)
                    pipe.send(finish(episode_run))
                    continue
                assert 1 <= len(request) <= 2 and not paused
                for run in request:
                    episode_run=episode(p,run,owner,E,native,create,wrapper,guard,counts,index,archived)
                    paused.append(episode_run)
                    pipe.send(next(episode_run))
                while not p['prefix_release'].wait(.15):
                    guard()
                for episode_run in paused:
                    pipe.send(finish(episode_run))
                paused.clear()
        except BaseException:
            abort.set()
            error=dict(state='FAILED',error=traceback.format_exc(),physics=int(counts[index+1]))
            C.save(folder/'failure.json',error)
            try:
                pipe.send(error)
            except (BrokenPipeError,EOFError):
                pass
        finally:
            for episode_run in paused:
                try:
                    episode_run.throw(RuntimeError('prefix barrier or sibling failure'))
                except (RuntimeError,StopIteration):
                    pass
            if wrapper:
                wrapper.close()
            pipe.close()


def finish(episode_run):
    try:
        next(episode_run)
    except StopIteration as done:
        return done.value
    raise AssertionError('episode yielded a second barrier')


def episode(p, request, owner, E, native, create, wrapper, guard, counts, index, old):
    q = M.base_actor(p)
    probe = request.get('cancel_probe', False)
    if p['stage']=='feedback' or request['arm']=='teacher':
        spec=C.read(Path(p.get('teacher_spec',str(C.OUT/'gate.json'))))
        arm=p['teacher_arm'] if request['arm']=='teacher' else request['arm']
        control=M.Continuation(q,p,spec,arm)
    else:
        arrays=M.read_npz(p['learned']['path'])
        _,protected,_=M.protection(q,p)
        original=M.read_npz(p['reference']['path'])
        anchor,_=M.trace(q,original)
        protected=torch.cat([protected,M.projection(anchor[:1],q)])
        arm='query' if request['arm']=='student' else request['arm']
        control=M.Learned(q,p,arrays,protected,arm)
    step = q.step
    trace = []
    xy = np.empty((64112, 2), np.float64)
    count = 0
    session = None
    number = request['number']
    witness = np.empty(0,np.uint8)
    archived = old

    def charge():
        nonlocal count
        counts[index+1] += 1
        xy[count] = session.env.data.qpos[:2]
        count += 1
        assert sum(counts) <= p['max_physics']

    def command(x, h):
        base, mu, h, extra = step(x, h)
        action = base[0].numpy().astype(np.float32)
        a, g, delta = control.command(action, M.input_feature(q, x, h), x[0].numpy())
        trace.append((action, g, delta))
        return torch.from_numpy(a[None]), mu, h, extra

    def fields():
        base, gate, delta = zip(*trace) if trace else ([], [], [])
        return dict(native_xy=xy[:count].copy(), base_command=np.asarray(base, np.float32).reshape(-1,2),
                    gate=np.asarray(gate, np.float64), residual=np.asarray(delta, np.float64).reshape(-1,2),
                    fork_witness=witness)

    try:
        q.step = command
        session = owner.Session(request['job'], native, create, wrapper, guard, charge, q)
        assert session.steps == 0 and not session.rows
        job = request['job']
        actual_pose = np.asarray(session.env._pose()[:3])
        if 'fullfield_start_pose' in job:
            assert np.max(np.abs(actual_pose-job['fullfield_start_pose'])) < 1e-10
            assert np.array_equal(session.goal,job['fullfield_goal_xy'])
        assert not session.hidden.any() and session.env.data.time == 0
        assert not session.env._collision() and not session.done(), 'invalid initial contact'
        geom = mujoco.mj_name2id(session.env.model, mujoco.mjtObj.mjOBJ_GEOM, 'real_circle_obs_9')
        assert geom >= 0
        initial = dict(packet_hash=digest(session.packet()), native_hash=digest(session.initial),
                       scene=session.scene, pose=actual_pose.tolist(),
                       obstacle_x=float(session.env.model.geom_pos[geom,0]))
        if request.get('initial'):
            assert all(initial[k]==v for k,v in request['initial'].items()),('reset contract',initial)
        if probe:
            def cancel(physical=False):
                if physical:
                    raise E.L.StageStop('T779 zero-native cancel')
            session.guard = cancel
            try:
                session.step()
                raise AssertionError('expected cancellation')
            except E.L.StageStop:
                assert count == 0 and session.steps == 0 and not session.rows
                return dict(state='CANCEL_PASS', physics=0, initial=initial)
        start = time.monotonic()
        if request['barrier_steps']:
            session.step()
            assert count == 100 and np.array_equal(session.packet(),archived['states'][1])
            assert M.same_command(session.rows[0][1],archived['actions'][0])
            assert np.array_equal(session.digests[0],archived['hold_sha256'][0])
            if 'native_xy' in archived:
                assert np.array_equal(xy[:count],archived['native_xy'][:count])
        fork = Existing.joint(session,E)
        witness=np.frombuffer(Existing.encode(fork),np.uint8)
        assert len(witness)<8192
        yield dict(state='PREFIX_PASS',number=number,arm=request['arm'],physics=count,
                   fork_digest=digest(fork),hold_digest=digest(np.asarray(session.digests)),initial=initial)
        guard()
        while not session.done():
            session.step()
        full = E.payload(session)
        result = session.result()
        data = Existing.N.compact(full)
        assert len(data['states']) == len(trace) and count == int(data['native_counts'].sum())
        assert np.array_equal(full['states'][1:], full['next_states'][:-1])
        assert np.array_equal(full['states'][1:,117:119], full['actions'][:-1])
        assert not full['ownership'].any() and not full['stochastic'].any()
        assert np.array_equal(full['environment_rewards'], full['rewards'])
        assert np.array_equal(xy[np.cumsum(data['native_counts'])-1], full['next_poses'][:,:2])
        data.update(fields())
        path = Existing.write_record(number, data, p['record_bytes'])
        return dict(number=number, physics=count, collision=bool(result['collision']),
                    success=bool(result['success']), timeout=bool(result['timeout']),
                    boundary=bool((np.abs(xy[:count]) > 7).any()),
                    complete=bool(result['complete'] and not result['administrative_censor']),
                    remaining_m=float(result['remaining_m']), full_payload_digest=digest(full),
                    array_digest=digest(data), path=str(path), sha256=C.sha(path),
                    arm=request['arm'], case=request['case'], job=request['job'], initial=initial, fork_digest=digest(fork), native_seconds=time.monotonic()-start)
    except BaseException:
        path = C.OUT / f'attempt_{number:02d}.npz'
        if session is not None and not probe and not path.exists():
            data = Existing.N.compact(E.payload(session)) if session.rows else {}
            data.update(fields())
            data['partial_witness'] = np.frombuffer(Existing.encode(Existing.joint(session, E, partial=True)), np.uint8)
            Existing.write_record(number, data, p['record_bytes'])
        raise
    finally:
        if session is not None:
            session.close()
