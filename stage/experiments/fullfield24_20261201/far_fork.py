"""A fixed steering counterfactual on the T502 far development start."""
import time
import traceback

import panel as field

P = field.P
TASK = 't502_field_sector5_offset3'
FIRST, LAST = 67, 87
BRANCH_SLOT = 1536 * 1024
SAFE = [f't502_field_sector{s}_offset{o}' for s, o in
        [(2, 1), (3, 1), (3, 2), (4, 1), (5, 1), (5, 2), (6, 1)]]
OTHER = [f't502_field_sector{s}_offset3' for s in range(8) if s != 5]
ORDER = [TASK, *SAFE, *OTHER]
PRIOR = field.NIGHT/'paired_panel'
OUT = P.RUNS/'t502_far_steering_fork'
DOC = field.NIGHT/'far_steering_fork'


def inputs():
    assert field.parent.Night.sha(PRIOR/'RESULTS.json') == '96f81ddf2f2a71a8f5d73d4a739a7f7e97c6edfc3d8ee0171528a76939472683'
    assert field.read(PRIOR/'CLOSURE.json')['audit_pass'] and field.read(PRIOR/'CLOSURE.json')['backup_complete']
    spec = field.contract()
    jobs = {j['task']: j for j in spec['jobs'] if j['task'] in ORDER}
    rows = {r['task']: r for r in field.read(PRIOR/'RESULTS.json')['result']['rows']
            if r['arm'] == 'D' and r['task'] in ORDER}
    for row in rows.values():
        P.checked(dict(path=row['record'], sha256=row['raw_sha256']))
    assert set(rows) == set(jobs) == set(ORDER)
    assert sorted(k for k in rows if rows[k]['safe']) == SAFE
    assert rows[TASK]['collision'] and rows[TASK]['physics'] == 8670
    assert sum(rows[k]['decisions'] for k in SAFE) == 1601
    assert sum(j['step_cap'] for j in jobs.values()) + 2*jobs[TASK]['step_cap'] == 1139369
    return spec, jobs, rows


def restore(logic, path):
    return field.panel.restore_record(logic, logic.load(path))


def branch_path(sign):
    assert sign in (-1, 1)
    return OUT/('positive.npz' if sign == 1 else 'negative.npz')


def steer(np, proposal, sign):
    actual = proposal.copy()
    actual[1] = np.clip(float(proposal[1]) + sign*.25, -1., 1.)
    return actual


def prefix(logic, a, original):
    for key in ('initial', 'scene', 'goal'):
        assert logic.same(a[key], original[key]), key
    for key in ('states', 'poses', 'hidden_before', 'history_poses', 'history_goals', 'history_times'):
        assert logic.same(a[key][:FIRST+1], original[key][:FIRST+1]), key
    for key in ('actions', 'counts', 'locations', 'next_states', 'next_poses', 'hold_sha256', 'max_abs_xy'):
        assert logic.same(a[key][:FIRST], original[key][:FIRST]), key
    assert int(a['counts'][:FIRST].sum()) == FIRST*100


def capacity(logic, original):
    np = logic.np
    n = len(original['states'])
    count = 838
    record = {k: np.zeros((count + v.shape[0]-n, *v.shape[1:]), v.dtype)
              if v.ndim and v.shape[0] in (n, n+1) else v for k, v in original.items()}
    record.update(terminal_json=np.zeros(logic.recording.JSON_MAX, np.uint8),
                  applied=np.zeros((count, 2), np.float32), applied_count=np.zeros(count, np.uint8),
                  fork_integration=np.zeros_like(original['initial']))
    size = len(logic.recording.encode(field.panel.store_record(logic, record)))
    assert size <= BRANCH_SLOT
    return size


def collect(logic, q, item, original, sign, end, first_fork=None):
    np, torch = logic.np, logic.L.torch
    worker = logic.Native.worker
    native = worker['native']
    worker['module'].ACTIVE = dict(worker['original'], circle_shift_x_m=item['source_job']['circle_shift_x_m'])
    q.sample, q.rng = False, None
    q.reset_noise()
    step = native.step_checked
    session = fork = actual = None
    sent = 0
    charged = 0
    max_xy = next_check = 0.
    maxima, applied, counts = [], [], []

    def guard(physical=False):
        nonlocal next_check
        assert time.time() < end
        if time.monotonic() >= next_check:
            field.check_cpu(8)
            next_check = time.monotonic()+.4

    def checked(env, command):
        nonlocal sent, actual
        if sent == 0:
            actual = command.copy()
        else:
            assert command.tobytes() == actual.tobytes()
        sent += 1
        return step(env, command)

    def charge():
        nonlocal charged, max_xy
        charged += 1
        assert charged <= item['step_cap']
        max_xy = max(max_xy, float(np.abs(session.env.data.qpos[:2]).max()))

    def save_record(path, error=None):
        a = logic.recording.capture(session, task=TASK, seed=[-1,-1], policy=q.phash(),
                                    max_abs_xy=maxima, error=error)
        a.update(applied=np.asarray(applied, np.float32).reshape(-1, 2),
                 applied_count=np.asarray(counts, np.uint8),
                 fork_integration=np.asarray(fork if fork is not None else [], np.float64))
        logic.recording.persist(path, field.panel.store_record(logic,a), BRANCH_SLOT)
        return a

    path = branch_path(sign)
    try:
        native.step_checked = checked
        session = worker['owner'].Session(field.job(item), native, worker['create'], worker['wrapper'],
                                          guard, charge, q)
        assert logic.same(session.initial, original['initial'])
        while not session.done():
            i = len(session.rows)
            if i <= FIRST:
                assert logic.same(session.packet(), original['states'][i])
                assert logic.same(session.hidden[0,0].numpy(), original['hidden_before'][i])
            if i == FIRST:
                assert session.steps == FIRST*100 and logic.same(np.array(session.digests),original['hold_sha256'][:FIRST])
                fork = worker['owner'].E.N.K.R.integration(session.env).copy()
                if first_fork is not None:
                    assert logic.same(fork, first_fork)
            target = None
            if FIRST <= i < LAST:
                x = torch.from_numpy(session.packet()[None])
                with torch.no_grad():
                    normalized = q.normalized(x)
                    enc, _ = q.core(q.encoder(normalized)[None], session.hidden)
                    own = q.location(enc[0], normalized)[0].clamp(-1,1).float().numpy()
                target = steer(np, own, sign)
                if i == FIRST:
                    assert logic.same(own, original['actions'][i]) and target[1] != own[1]
            sent, actual = 0, None
            max_xy = float(np.abs(session.env.data.qpos[:2]).max())
            row, _ = session.step(forced=target, owner=int(target is not None))
            applied.append(actual)
            counts.append(sent)
            maxima.append(max_xy)
            assert sent == row[2] and logic.same(actual, row[1])
            if target is not None:
                assert logic.same(actual, target) and logic.same(own,q.tape[-1]['raw_actions'].clip(-1,1).astype('f4'))
        a = save_record(path)
        logic.recording.check_capture(a)
        assert int(a['steps_charged']) == charged
        return a
    except BaseException as error:
        field.save(OUT/(path.stem+'_error.json'),dict(physics=charged,error=traceback.format_exc()))
        if session is not None and not path.exists():
            save_record(OUT/(path.stem+'_partial.npz'),error)
        raise
    finally:
        native.step_checked = step
        if session is not None:
            session.close()


def verify(logic, q, a, original, sign):
    np = logic.np
    prefix(logic, a, original)
    logic.recording.check_capture(a)
    assert logic.record_audit.REQUIRED <= a.keys() and a['record_origin'].item() == 'LIVE_NATIVE'
    assert a['task'].item() == TASK and a['seed'].tolist() == [-1,-1]
    n = len(a['states'])
    assert FIRST < n <= 838 and a['states'].shape == a['next_states'].shape == (n,120)
    assert logic.same(a['states'][1:], a['next_states'][:-1])
    assert logic.same(a['states'][1:,117:119], a['actions'][:-1])
    assert logic.same(a['poses'][1:], a['next_poses'][:-1])
    ix = np.arange(FIRST, min(LAST,n))
    assert np.array_equal(np.flatnonzero(a['ownership']),ix)
    proposed = a['raw_actions'].clip(-1,1).astype('f4')
    actual = proposed.copy()
    actual[ix,1] = np.clip(proposed[ix,1].astype('f8') + sign*.25,-1,1)
    assert proposed[FIRST,1] != actual[FIRST,1]
    assert logic.same(actual,a['actions']) and logic.same(actual,a['applied'])
    assert logic.same(a['applied_count'],a['native_counts']) and (a['native_counts'][:-1]==100).all()
    assert 0 < a['native_counts'][-1] <= 100
    assert not a['stochastic'].any() and not a['innovations'].any() and logic.same(a['locations'],a['raw_actions'])
    # Rebuild only the actor proposals on the unaltered REAL execution histories.
    # Ownership, actual commands and the observed simulator calls are checked separately above.
    logic.record_audit.causal(dict(a, actions=proposed),q,logic.L.torch,autonomous=True)
    for k in ('raw_actions','states','poses','next_poses','fork_integration','max_abs_xy','final','history_times'):
        assert np.isfinite(a[k]).all(), k
    assert a['fork_integration'].shape == a['initial'].shape == a['final'].shape == (203,)
    assert abs(a['fork_integration'][0]-a['initial'][0]-.002*FIRST*100)<1e-9
    assert logic.same(a['fork_integration'][1:3],a['poses'][FIRST,:2])
    end = logic.record_audit.read_json(a['terminal_json'])
    physics = int(a['native_counts'].sum())
    assert physics == int(a['steps_charged']) == end['physics_steps'] <= int(a['step_cap']) == 83766
    assert abs(a['final'][0]-a['initial'][0]-physics*.002)<1e-9
    assert logic.same(a['final'][1:3],a['next_poses'][-1,:2])
    assert not a['end_flags'][:-1].any() and a['end_flags'][-1].sum() == 1
    coll,goal,timeout = map(bool,a['end_flags'][-1])
    assert [coll,goal,timeout] == [end['collision'],end['success'],end['timeout']]
    assert (not timeout or physics==83766) and not end['administrative_censor']
    remaining = float(np.linalg.norm(a['next_poses'][-1,:2]-a['goal']))
    assert abs(remaining-end['remaining_m'])<1e-12 and (not goal or remaining<=.2+1e-12)
    endpoints = np.maximum(abs(a['poses'][:,:2]).max(1),abs(a['next_poses'][:,:2]).max(1))
    assert (a['max_abs_xy'] >= endpoints).all()
    boundary = bool(a['max_abs_xy'].max()>7.5)
    return dict(sign=sign,physics=physics,safe=goal and not (boundary or coll or timeout),
                collision=coll,goal=goal,boundary=boundary,timeout=timeout,remaining_m=remaining,
                closest_endpoint_m=float(np.linalg.norm(a['next_poses'][:,:2]-a['goal'],axis=1).min()),
                changed_holds=int((proposed[:,1]!=actual[:,1]).sum()),first_actual=actual[FIRST].tolist(),
                first_proposal=proposed[FIRST].tolist(),prefix_physics=6700,
                fork_hash=P.sha(a['fork_integration'].tobytes()),raw_sha256=field.parent.Night.sha(branch_path(sign)))
