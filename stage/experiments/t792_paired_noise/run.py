"""Common innovations, each policy's own causal recurrent history, frozen weights."""
from pathlib import Path
import fcntl
import io
import os
import sys
import time
import traceback

import numpy as np
import contract as P
import recording
import record_audit

sys.path.insert(0, str(P.HERE.parent / 't786_ppo_retention_baseline'))
import t786_contract as C
import t786_native as Native
import t786_learner as L


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a.shape, a.dtype, a.tobytes()) == (b.shape, b.dtype, b.tobytes())


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def compact(a):
    return dict(states=a['states'], raw=a['raw_actions'], location=a['locations'],
                actions=a['actions'], flags=a['end_flags'], counts=a['native_counts'],
                poses=a['poses'], last_pose=a['next_poses'][-1],
                initial=a['initial_native_integration'], final=a['final_native_integration'],
                goal=a['task_goal_xy'], scene=np.array(bytes(a['scene_sha256']).hex()),
                hold_sha256=a['hold_sha256'])


def verify(q, a, seed, spec, end):
    full='record_schema' in a
    if full:
        record_audit.structure(a)
        record_audit.causal(a,q,L.torch)
    n = len(a['counts'])
    assert 0 < n <= 234 and a['states'].shape == (n, 120) and a['states'].dtype == np.float32
    assert a['actions'].shape == a['raw'].shape == a['location'].shape == (n, 2)
    assert a['counts'].min() > 0 and a['counts'].max() <= 100
    assert int(a['counts'].sum()) <= 23334 and np.all(a['counts'][:-1] == 100)
    assert a['flags'].shape == (n, 3) and not a['flags'][:-1].any() and a['flags'][-1].sum() == 1
    initial = spec['initial_contract']
    assert P.sha(a['states'][0].tobytes()) == initial['initial120_sha256']
    assert P.sha(a['initial'].tobytes()) == initial['integration_sha256']
    assert a['scene'].item() == initial['scene_sha256'] and same(a['goal'], np.array(initial['goal_xy']))
    assert not a['states'][0, 117:119].any() and same(a['states'][1:, 117:119], a['actions'][:-1])
    noise = np.random.default_rng(seed).normal(size=(n, 2))
    assert same(a['raw'], a['location'] + .05 * noise)
    assert same(a['actions'], a['raw'].clip(-1, 1).astype('f4'))
    assert a['hold_sha256'].shape == (n, 32) and a['final'].shape == a['initial'].shape
    assert all(np.isfinite(a[k]).all() for k in ('states', 'raw', 'poses', 'last_pose', 'initial', 'final'))
    q.sample = False
    h = None
    with L.torch.no_grad():
        for x, mu in zip(a['states'], a['location'], strict=True):
            assert time.time() < end
            norm = q.normalized(L.torch.from_numpy(x[None]))
            encoded, h = q.core(q.encoder(norm)[None], h)
            assert same(q.location(encoded[0], norm)[0].numpy(), mu)
    collision, goal, timeout = map(bool, a['flags'][-1])
    boundary = bool(a['max_abs_xy'].max() > 7.) if 'max_abs_xy' in a else False
    return dict(safe=goal and not collision and not timeout and not boundary,
                collision=collision, goal=goal, timeout=timeout, boundary=boundary,
                physics=int(a['counts'].sum()), decisions=n,
                remaining_m=float(np.linalg.norm(a['last_pose'][:2] - a['goal'])))


def collect(slot, seed, weights, end):
    w = Native.worker
    q = w['actor']
    L.set_adapters(q, weights)
    q.sample = True
    q.rng = np.random.default_rng(seed)
    w['module'].ACTIVE = dict(w['original'])
    job = w['contract']['tasks'][P.TASK]['job']
    session = None
    charged = 0
    maxima = []
    current_max = 0.

    def guard(physical=False):
        assert time.time() < end, 'Fixed T792 native stop'

    def charge():
        nonlocal charged, current_max
        charged += 1
        assert charged <= 23334
        current_max = max(current_max, float(np.abs(session.env.data.qpos[:2]).max()))

    try:
        session = w['owner'].Session(job, w['native'], w['create'], w['wrapper'], guard, charge, q)
        while not session.done():
            current_max = float(np.abs(session.env.data.qpos[:2]).max())
            session.step()
            maxima.append(current_max)
        data=recording.capture(session,task=P.TASK,seed=seed,policy=q.phash(),max_abs_xy=maxima)
        recording.persist(P.OUT/f'episode_{slot:02d}.npz',data,P.SLOT)
        # Validation is deliberately after durable capture. Failure cannot
        # discard terminal flags, poses, noise, commands, or any Session array.
        recording.check_capture(data)
        record_audit.structure(data)
        assert session.steps==charged==int(data['native_counts'].sum())
        return data
    except BaseException as error:
        path=P.OUT/f'episode_{slot:02d}.npz'
        if session is not None and not path.exists():
            data=recording.capture(session,task=P.TASK,seed=seed,policy=q.phash(),
                                   max_abs_xy=maxima,error=error)
            recording.persist(P.OUT/f'partial_{slot:02d}.npz',data,P.SLOT)
        P.save(P.OUT/f'failure_{slot:02d}.json',dict(steps_charged=charged,
               error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc(),
               full_record_already_saved=path.exists()))
        raise
    finally:
        if session is not None:
            session.close()


def run(mode, end, *, seed_zero=None, preflight_end=None):
    spec = P.inputs()
    old, current = L.make_actor(), L.make_actor()
    assert old.phash() == spec['t501_behavior_policy_hash']
    checkpoint = L.torch.load(P.checked(spec['candidate']), map_location='cpu', weights_only=False)
    assert checkpoint['base'] == C.LOCK
    weights = checkpoint['adapters']
    L.set_adapters(current, weights)
    assert current.phash() == checkpoint['policy_hash']
    assert all(not p.requires_grad for q in (old, current) for p in q.parameters())
    archived = []
    for row in spec['seeds']:
        original = load(P.checked(row['original']))
        noise = np.random.default_rng(row['seed']).normal(size=original['innovations'].shape)
        assert same(noise, original['innovations'])
        assert not original['ownership'].any() and original['stochastic'].all()
        assert original['end_flags'][-1].tolist() == P.FLAGS[row['old_terminal']]
        score = verify(old, compact(original), row['seed'], spec, end)
        assert score['physics'] == row['physics']
        archived.append(score)
    job = dict(spec['job'], exact_snapshot=str(P.checked(spec['reset_snapshot'])),
               initial_contract=spec['initial_contract'])
    contract = dict(tasks={P.TASK: dict(job=job)})
    C.OUT = C.DOC = P.OUT
    C.requests = lambda: [(P.TASK, None)]
    main = mode == 'main'
    launched = False
    rows, records, replay = [], [], None
    try:
        if main:
            P.save(P.OUT / 'INPUT_CONTRACT.json', contract)
            Native.start(0, end)
            launched = True
            assert Native.collect(0, weights, True) == 'ZERO_STEP_PASS'
            assert time.time() < (end - 120 if preflight_end is None else preflight_end), (
                'Preflight exceeded its 30-second slice')
            P.save(P.OUT / 'PREFLIGHT.json', dict(state='PASS', physics=0, optimizer=0,
                   archived=archived, initial_contract=spec['initial_contract'], excluded='dev_task6_00'))
        else:
            assert P.read(P.OUT / 'PREFLIGHT.json')['state'] == 'PASS'
            assert P.read(P.OUT / 'INPUT_CONTRACT.json') == contract
        for i, row in enumerate(spec['seeds']):
            path = P.OUT / f'episode_{i:02d}.npz'
            reused = i == 0 and seed_zero is not None
            if reused:
                path = P.checked(seed_zero)
            data = collect(i, row['seed'], weights, end) if main and not reused else load(path)
            assert data['seed'].tolist() == row['seed'] and data['policy'].item() == current.phash()
            records.append(data)
            result = verify(current, data, row['seed'], spec, end)
            rows.append(dict(seed=row['seed'], old_terminal=row['old_terminal'], old_safe=archived[i]['safe'],
                             current=result, sha256=P.sha(path.read_bytes())))
        authorization = P.DOC / 'AUTHORIZATION.json'
        partial_matches = {}
        if authorization.is_file():
            for index, witness in P.read(authorization).get('prior_partials', {}).items():
                earlier = load(P.checked(witness))
                complete = records[int(index)]
                comparisons = [('states', 'states'), ('actions', 'actions'),
                               ('hold_sha256', 'hold_sha256'), ('integration', 'final')]
                partial_matches[index] = bool(int(earlier['steps']) == int(complete['steps_charged'])
                    and all(same(earlier[left], complete[right]) for left, right in comparisons))
        losses = P.loss_indices(rows)
        if losses:
            i = losses[0]
            data = collect(4, spec['seeds'][i]['seed'], weights, end) if main else load(P.OUT / 'episode_04.npz')
            result = verify(current, data, spec['seeds'][i]['seed'], spec, end)
            exact = data.keys() == records[i].keys() and all(same(data[k], records[i][k]) for k in data)
            assert exact, 'Conditional failure replay was not bitwise identical'
            replay = dict(source_index=i, seed=spec['seeds'][i]['seed'], exact=exact, **result)
        else:
            assert not (P.OUT / 'episode_04.npz').exists()
    finally:
        if launched:
            assert Native.close() == os.getpid()
    new_rows = rows if seed_zero is None else rows[1:]
    count = len(new_rows) + bool(replay)
    physics = sum(r['current']['physics'] for r in new_rows) + (replay['physics'] if replay else 0)
    max_count = len(new_rows) + 1
    assert count <= max_count and physics <= 23334 * max_count
    assert len(list(P.OUT.glob('episode_*.npz'))) == count
    result = dict(task=P.TASK, paired=rows, loss_indices=losses, lost=len(losses),
                  gained=sum(not r['old_safe'] and r['current']['safe'] for r in rows),
                  replay=replay, confirmed_first_loss=replay['seed'] if replay else None,
                  native=count, physics=physics, commands=3 + count, optimizer=0, backward=0,
                  audit_new_native=0, heldout_used=False,
                  limitation='Selected fixed-noise conditions at one training start; not a population success-rate estimate.')
    if partial_matches:
        result['prior_partial_matches'] = partial_matches
    if not main:
        assert P.read(P.OUT / 'main.json') == result
    P.save(P.OUT / (mode + '.json'), result)


def entry():
    mode = sys.argv[1]
    assert __debug__ and mode in ('main', 'audit')
    assert P.UNITS[mode] in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    a = P.read(P.DOC / 'ACTUAL_ACTION_AUTHORIZATION.json')
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    assert time.time() < end <= a['absolute_end'] and a['optimizer'] == 0 and a['units'] == P.UNITS
    assert P.sha(P.MANIFEST.read_bytes()) == a['manifest_sha256']
    with (P.RUNS / '.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == 'main':
            P.OUT.mkdir()
        P.save(P.OUT / (mode + '_start.json'), dict(pid=os.getpid(), epoch=time.time(), end=end))
        try:
            def forbidden(*args, **kwargs):
                raise RuntimeError('T792 forbids training')
            L.torch.Tensor.backward = L.torch.autograd.grad = L.torch.optim.Adam.step = forbidden
            run(mode, end)
        except BaseException:
            (P.OUT / (mode + '_failure.txt')).write_text(traceback.format_exc())
            raise


if __name__ == '__main__':
    entry()
