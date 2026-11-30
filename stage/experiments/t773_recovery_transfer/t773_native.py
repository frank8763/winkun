"""Canonical two-worker physics with the frozen observation/carry residual."""
import collections
import time

import mujoco

import t773_common as C
import t773_model as M
import t771_native as Existing

np, torch, digest = M.np, M.torch, M.digest


def worker(pipe, index, p, counts, abort):
    Existing.C = C
    Existing.episode = episode
    Existing.worker(pipe, index, p, counts, abort)


def episode(p, request, owner, E, native, create, wrapper, guard, counts, index, old):
    q = M.base_actor(p)
    probe = request.get('cancel_probe', False)
    control = None
    if not probe:
        delta = M.locked_delta(p) if request['arm'] != 'base' else None
        labels = M.read_npz(C.OUT/'lookup.npz')['labels'] if request['arm'] == 'lookup' else None
        control = M.Control(q, delta, labels, request['arm'])
    step = q.step
    trace = []
    xy = np.empty((64112, 2), np.float64)
    count = 0
    session = None
    number = request['number']
    runtime = E.N.K.R
    factory = runtime.task_env

    def shifted(create_env, job):
        env, _, actual = factory(create_env, job)
        geom = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, 'real_circle_obs_9')
        assert geom >= 0 and env.model.geom_bodyid[geom] == 0
        snapshot = runtime.integration(env).copy()
        original = env.model.geom_pos.copy()
        env.model.geom_pos[geom,0] += job['circle_shift_x_m'] - p['jobs']['anchor']['circle_shift_x_m']
        mujoco.mj_setConst(env.model,env.data)
        mujoco.mj_setState(env.model,env.data,snapshot,mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(env.model,env.data)
        mujoco.mj_setState(env.model,env.data,snapshot,mujoco.mjtState.mjSTATE_INTEGRATION)
        assert np.array_equal(snapshot,runtime.integration(env))
        other = np.arange(env.model.ngeom)!=geom
        assert np.array_equal(original[other],env.model.geom_pos[other])
        # Legacy frames provide genuine reset pose and time. Refresh only
        # their lidar sectors for the actual displaced geometry.
        poses, goals, times = wrapper.get(env)
        frame = env._history_frame(env._lidar48(), *env._goal_state()[1:])
        for history in env.history:
            history[:8] = frame[:8]
        wrapper.events[id(env)] = collections.deque(
            [(history, pose.copy(), goal.copy(), float(stamp))
             for history, pose, goal, stamp in zip(env.history, poses, goals, times, strict=True)],
            maxlen=48,
        )
        obs = np.asarray(env._observation(update_history=False), np.float32)
        assert np.array_equal(snapshot,runtime.integration(env))
        return env,obs,actual

    def charge():
        nonlocal count
        counts[index+1] += 1
        xy[count] = session.env.data.qpos[:2]
        count += 1
        assert sum(counts) <= p['max_physics']

    def command(x, h):
        base, mu, h, extra = step(x, h)
        action = base[0].numpy().astype(np.float32)
        if control is None:
            return base, mu, h, extra
        a, g, delta = control.command(action, M.input_feature(q, x, h))
        trace.append((action, g, delta))
        return torch.from_numpy(a[None]), mu, h, extra

    def fields():
        base, gate, delta = zip(*trace) if trace else ([], [], [])
        return dict(native_xy=xy[:count].copy(), base_command=np.asarray(base, np.float32).reshape(-1,2),
                    gate=np.asarray(gate, np.float64), residual=np.asarray(delta, np.float64).reshape(-1,2))

    try:
        q.step = command
        if request['case'] == 'B':
            runtime.task_env = shifted
        session_type = owner.F.FieldSession if request['case'] == 'B' else owner.Session
        session = session_type(request['job'], native, create, wrapper, guard, charge, q)
        assert session.steps == 0 and not session.rows
        job = request['job']
        actual_pose = np.asarray(session.env._pose()[:3])
        assert np.max(np.abs(actual_pose-job['fullfield_start_pose'])) < 1e-10
        assert np.array_equal(session.goal, job['fullfield_goal_xy'])
        assert not session.hidden.any() and session.env.data.time == 0
        assert not session.env._collision() and not session.done(), 'invalid initial contact'
        geom = mujoco.mj_name2id(session.env.model, mujoco.mjtObj.mjOBJ_GEOM, 'real_circle_obs_9')
        assert geom >= 0
        initial = dict(packet_hash=digest(session.packet()), native_hash=digest(session.initial),
                       scene=session.scene, pose=actual_pose.tolist(),
                       obstacle_x=float(session.env.model.geom_pos[geom,0]))
        if not probe:
            assert initial == request['initial'], ('reset contract', request['case'], initial)
        if probe:
            def cancel(physical=False):
                if physical:
                    raise E.L.StageStop('T773 zero-native cancel')
            session.guard = cancel
            try:
                session.step()
                raise AssertionError('expected cancellation')
            except E.L.StageStop:
                assert count == 0 and session.steps == 0 and not session.rows
                return dict(state='CANCEL_PASS', physics=0, initial=initial)
        start = time.monotonic()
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
                    case=request['case'], arm=request['arm'], initial=initial, native_seconds=time.monotonic()-start)
    except BaseException:
        path = C.OUT / f'attempt_{number:02d}.npz'
        if session is not None and not probe and not path.exists():
            data = Existing.N.compact(E.payload(session)) if session.rows else {}
            data.update(fields())
            data['partial_witness'] = np.frombuffer(Existing.encode(Existing.joint(session, E, partial=True)), np.uint8)
            Existing.write_record(number, data, p['record_bytes'])
        raise
    finally:
        runtime.task_env = factory
        if session is not None:
            session.close()
