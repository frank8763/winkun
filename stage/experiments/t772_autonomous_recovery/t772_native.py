"""Canonical two-worker physics with the frozen observation/carry residual."""
import time
from pathlib import Path

import t772_common as C
import t772_model as M
import t771_native as Existing

np, torch, digest = M.np, M.torch, M.digest


def worker(pipe, index, p, counts, abort):
    Existing.C = C
    Existing.episode = episode
    Existing.worker(pipe, index, p, counts, abort)


def episode(p, request, owner, E, native, create, wrapper, guard, counts, index, old):
    q = M.base_actor(p)
    probe = request.get('cancel_probe', False)
    residual = None if probe else M.Residual(q, M.read_npz(C.OUT / 'candidate.npz'))
    if not probe:
        assert C.sha(C.OUT / 'candidate.npz') == request['candidate_sha']
    step = q.step
    trace = []
    xy = np.empty((64112, 2), np.float64)
    count = 0
    session = None
    number = request['number']

    def charge():
        nonlocal count
        counts[index+1] += 1
        xy[count] = session.env.data.qpos[:2]
        count += 1
        assert sum(counts) <= p['max_physics']

    def command(x, h):
        base, mu, h, extra = step(x, h)
        action = base[0].numpy().astype(np.float32)
        if residual is None:
            return base, mu, h, extra
        a, g, _, delta = residual.command(action, M.input_feature(q, x, h))
        trace.append((action, g, delta))
        return torch.from_numpy(a[None]), mu, h, extra

    def fields():
        base, gate, delta = zip(*trace) if trace else ([], [], [])
        return dict(native_xy=xy[:count].copy(), base_command=np.asarray(base, np.float32).reshape(-1,2),
                    gate=np.asarray(gate, np.float64), residual=np.asarray(delta, np.float64).reshape(-1,2))

    try:
        q.step = command
        session = owner.Session(request['job'], native, create, wrapper, guard, charge, q)
        assert session.steps == 0 and not session.rows
        assert digest(session.initial) == p['initial']['native_hash'] and session.scene == p['initial']['scene']
        assert np.array_equal(session.packet(), old['states'][0])
        if probe:
            def cancel(physical=False):
                if physical:
                    raise E.L.StageStop('T772 zero-native cancel')
            session.guard = cancel
            try:
                session.step()
                raise AssertionError('expected cancellation')
            except E.L.StageStop:
                assert count == 0 and session.steps == 0 and not session.rows
                return dict(state='CANCEL_PASS', physics=0)
        start = time.monotonic()
        session.step()
        assert session.steps == 100 and np.array_equal(session.packet(), old['states'][1])
        assert M.same_command(session.rows[0][1], old['actions'][0])
        assert np.array_equal(session.digests[0], old['hold_sha256'][0])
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
                    candidate_sha=request['candidate_sha'], native_seconds=time.monotonic()-start)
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
