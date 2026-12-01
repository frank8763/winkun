"""One frozen command-only candidate on the four fixed T792 evaluation starts."""
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import outcome_margin as margin


E = margin.experiment
P, R, Parent = E.P, E.R, E.Parent
BASE = E.check.DOC
DOC = BASE / 'outcome_margin_autonomous'
OUT = P.RUNS / 't792_outcome_margin_autonomous'
TASKS = E.EVAL_IDS
CAPS = (23334, 23334, 34697, 34697)
EXPECTED = 'af17b5525674a1bc3dd6023fc5d902a1fe05393171d5cd18d9ba08fca0ee32e7'
PREFIX = 'stage-day-t792-outcome-margin'
UNITS = {key: f'{PREFIX}-{key}.service' for key in ('main', 'audit', 'sync')}
SUPERVISOR = f'{PREFIX}-supervisor.service'
ENTRY = Path(__file__).resolve()
PATHS = [path.relative_to(P.ROOT) for path in
         (DOC, ENTRY, P.HERE / 'outcome_margin.py', P.HERE / 'record_audit.py')]
OWN = 13 * 2**18
ADMISSION = 10721479884 + 17 * 2**20
HARD = 10 * 2**30
LIMITS = dict(main=125, audit=25, sync=45)
P.DOC = Parent.DOC = DOC
P.OUT = Parent.OUT = OUT
P.UNITS = UNITS


def storage():
    own = Parent.Night.used(OUT)
    total = Parent.Night.used(P.RUNS)
    projected = total - own + OWN
    margin = ADMISSION - projected - 128 * 2**20
    free = shutil.disk_usage(P.ROOT).free
    assert own <= OWN and margin > 0 and projected < HARD and free > 40 * 2**30
    return dict(runs_bytes=total, own_bytes=own, projected_bytes=projected,
                admission_remaining_after_margin=margin, filesystem_free=free)


def source_lock():
    result = R.locked_sources()
    paths = (P.ROOT / 'run_stage.sh', Path(Parent.Resources.__file__),
             P.ROOT / 'stage/experiments/completed_run_sync/sync.py',
             Parent.Night.HERE / 'transport.py', Parent.Night.HERE / 'stage1130_support.py')
    result.update({str(path.relative_to(P.ROOT)): P.sha(path.read_bytes()) for path in paths})
    return result


def contract():
    original = E.T786_DOC / 'INPUT_CONTRACT.json'
    assert P.sha(original.read_bytes()) == P.read(E.T786_DOC / 'AUTHORIZATION.json')['input_contract_sha256']
    original_tasks = P.read(original)['tasks']
    tasks = {name: original_tasks[name] for name in TASKS}
    assert tuple(tasks) == ('dev_task6_21', 'hold_task6_06',
                            't502_field_sector2_offset1', 't502_field_sector5_offset1')
    for (name, record), cap in zip(tasks.items(), CAPS, strict=True):
        job = record['job']
        snapshot = Path(job['exact_snapshot'])
        assert job['id'] == name and job['case']['step_cap'] == cap
        assert snapshot.is_absolute() and P.sha(snapshot.read_bytes()) == record['reset_snapshot_sha256']
    return dict(tasks=tasks)


def prior_panel():
    doc = E.INITIAL_DOC / 'isolated_resume'
    assert P.read(doc / 'EVIDENCE_REMOTE_RECEIPT.json')['state'] == 'FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED'
    audit = P.read(doc / 'AUDIT_RECONCILIATION.json')
    assert audit['state'] == 'PASS_AFTER_SERIALIZATION_RECONCILIATION'
    panel = audit['result']['panels']['W']
    assert tuple(row['task'] for row in panel) == TASKS
    assert [row['safe'] for row in panel] == [False, True, True, True]
    return panel


def candidate(logic):
    L = logic.L
    torch = L.torch
    _, base, _, _, _ = E.load_start(logic)
    label = margin.branch_label(logic, base, 'seed3')
    path, sha = margin.projection.WEIGHTED
    saved = torch.load(P.checked(dict(path=path, sha256=sha)), map_location='cpu', weights_only=False)
    actor = L.make_actor()
    L.set_adapters(actor, saved['adapters'])
    assert actor.phash() == saved['policy_hash']
    actor.drive_adapter.requires_grad_(True)
    actor.steer_adapter.requires_grad_(True)
    parameters = L.M.L.variables(actor)
    origin = torch.nn.utils.parameters_to_vector(parameters).detach()
    base_vector = torch.nn.utils.parameters_to_vector(L.M.L.variables(base)).detach()
    result = margin.solve(logic, actor, parameters, origin,
                          margin.action_gradient(L, actor, label, parameters),
                          float((origin-base_vector).norm()), label, margin.commands(logic, actor, label))
    prior = P.read(BASE / 'OUTCOME_MARGIN_MAIN.json')['seed3']['command_only']
    assert dict(result, policy_sha256=actor.phash()) == prior
    assert actor.phash() == EXPECTED and L.M.L.fixed_hash(actor) == L.M.L.fixed_hash(base)
    actor.requires_grad_(False)
    return actor


def capacity(logic):
    np = logic.np
    path = P.checked(dict(
        path='stage/runs/t792_seed1_control_label/branch_0.npz',
        sha256='4bf511490b601c564e4a312961fc4f6567a2725e4a2ab5ae5fdb737e4e4fa5b6'))
    record = logic.load(path)
    n = len(record['states'])
    longest = (max(CAPS) + 99) // 100
    intervention = {'candidate_command', 'candidate_hidden_before', 'candidate_hidden_after',
                    'reference_command', 'reference_hidden_before', 'reference_hidden_after',
                    'innovation', 'intervention_physics', 'intervention_index', 'simulator_command',
                    'fork_integration'}
    shaped = {k: np.zeros((v.shape[0]+longest-n, *v.shape[1:]), v.dtype)
              if v.ndim and v.shape[0] in (n, n+1) else np.zeros_like(v)
              for k, v in record.items() if k not in intervention}
    shaped.update(task=np.asarray(max(TASKS, key=len)), seed=np.array([-1, -1], dtype=np.int64),
                  terminal_json=np.zeros(logic.recording.JSON_MAX, dtype=np.uint8))
    budget = len(logic.recording.encode(store_record(logic, shaped)))
    assert budget <= logic.recording.SLOT, (budget, logic.recording.SLOT)
    return dict(maximum_decisions=longest, worst_record_bytes=budget, slot=logic.recording.SLOT,
                encoding='lossless_next_states_tail')


def store_record(logic, record):
    """Store each repeated observation once and keep the final observation."""
    if not ('next_states' in record and len(record['next_states']) and
            logic.same(record['next_states'][:-1], record['states'][1:])):
        return record
    stored = dict(record)
    stored['next_states_tail'] = stored.pop('next_states')[-1:].copy()
    assert logic.same(restore_record(logic, stored)['next_states'], record['next_states'])
    return stored


def restore_record(logic, stored):
    if 'next_states_tail' not in stored:
        return stored
    record = dict(stored)
    record['next_states'] = logic.np.concatenate(
        (record['states'][1:], record.pop('next_states_tail')), axis=0)
    return record


def collect(logic, actor, task, job, i, end, cancel=False, check_resources=None, record_slot=None,
            policy_seed=None):
    np = logic.np
    worker = logic.Native.worker
    worker['module'].ACTIVE = dict(worker['original'])
    worker['module'].ACTIVE['circle_shift_x_m'] = job.get(
        'circle_shift_x_m', worker['original']['circle_shift_x_m'])
    actor.reset_noise()
    actor.sample = policy_seed is not None
    actor.rng = np.random.default_rng(policy_seed) if actor.sample else None
    session = None
    count, current_max = 0, 0.
    maxima = []
    next_check = time.monotonic()
    check_resources = check_resources or Parent.Resources.require_available
    record_slot = record_slot or logic.recording.SLOT
    policy = actor.phash()

    class Cancel(Exception):
        pass

    def guard(physical=False):
        nonlocal next_check
        assert time.time() < end, 'Fixed autonomous main deadline'
        now = time.monotonic()
        if now >= next_check:
            check_resources()
            next_check = now + .5
        if cancel and physical:
            raise Cancel

    def charge():
        nonlocal count, current_max
        count += 1
        assert count <= job['case']['step_cap']
        current_max = max(current_max, float(np.abs(session.env.data.qpos[:2]).max()))

    def capture(error=None):
        seed = [-1 if policy_seed is None else policy_seed, -1]
        return logic.recording.capture(session, task=task, seed=seed, policy=policy,
                                       max_abs_xy=maxima, error=error)

    try:
        session = worker['owner'].Session(job, worker['native'], worker['create'],
                                          worker['wrapper'], guard, charge, actor)
        if cancel:
            try:
                session.step()
            except Cancel:
                assert count == session.steps == 0 and not session.rows
                return 'ZERO_STEP_PASS'
            raise AssertionError('Zero-step reset reached no cancellation')
        while not session.done():
            current_max = float(np.abs(session.env.data.qpos[:2]).max())
            session.step()
            maxima.append(current_max)
        record = capture()
        assert count == int(record['steps_charged'])
        path = OUT / f'episode_{i:02d}.npz'
        logic.recording.persist(path, store_record(logic, record), limit=record_slot)
        logic.recording.check_capture(record)
    except BaseException as error:
        if not cancel and session is not None and not (OUT / f'episode_{i:02d}.npz').exists():
            logic.recording.persist(OUT / f'partial_{i:02d}.npz',
                                    store_record(logic, capture(error)), limit=record_slot)
        raise
    finally:
        if session is not None:
            session.close()


def read_episode(logic, actor, path, task, job, *, record_slot=None, boundary_limit=7.,
                 policy_seed=None):
    entry = job['initial_contract']
    assert path.stat().st_size <= (record_slot or logic.recording.SLOT)
    record = restore_record(logic, logic.load(path))
    assert record['record_origin'].item() == 'LIVE_NATIVE'
    result = logic.record_audit.structure(record, autonomous_task=task,
                                          step_cap=job['case']['step_cap'], policy_seed=policy_seed)
    logic.record_audit.causal(record, actor, logic.L.torch, autonomous=True, policy_seed=policy_seed)
    assert P.sha(record['states'][0].tobytes()) == entry['initial120_sha256']
    assert P.sha(record['initial'].tobytes()) == entry['integration_sha256']
    assert record['scene'].item() == entry['scene_sha256']
    assert logic.np.array_equal(record['goal'], entry['goal_xy'])
    boundary = boundary_limit is not None and bool(record['max_abs_xy'].max() > boundary_limit)
    result.update(task=task, boundary=boundary, safe=result['goal'] and not (
        result['collision'] or result['timeout'] or boundary),
        remaining_m=logic.record_audit.read_json(record['terminal_json'])['remaining_m'],
        raw_sha256=P.sha(path.read_bytes()))
    return result


def read_panel(logic, actor, inputs):
    rows = [read_episode(logic, actor, OUT / f'episode_{i:02d}.npz', task,
                         inputs['tasks'][task]['job']) for i, task in enumerate(TASKS)]
    assert len(list(OUT.glob('episode_*.npz'))) == 4
    old, new = sum(row['safe'] for row in rows[:2]), sum(row['safe'] for row in rows[2:])
    physics = sum(row['physics'] for row in rows)
    assert physics <= 116062
    return dict(panel=rows, old_safe=old, new_safe=new, pass_gate=old == new == 2,
                baseline_W=prior_panel(), native=4, physics=physics, commands=10,
                actor_optimizer=0, value_optimizer=0, candidate_policy_sha256=EXPECTED)


def scientific(mode):
    Parent.Resources.require_available()
    assert P.read(DOC / 'SOURCE_LOCK.json') == source_lock()
    assert UNITS[mode] in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    logic = R.load_logic()
    actor = candidate(logic)
    evidence = dict(policy_sha256=actor.phash(), **capacity(logic))
    inputs = contract()
    assert inputs == P.read(DOC / 'INPUT_CONTRACT.json')
    with (P.RUNS / '.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == 'main':
            try:
                main_panel(logic, actor, evidence, inputs, end)
            except BaseException:
                if OUT.exists():
                    (OUT / 'main_failure.txt').write_text(traceback.format_exc())
                raise
        else:
            assert evidence == P.read(OUT / 'CANDIDATE_PREFLIGHT.json')
            assert P.read(OUT / 'RESET_PREFLIGHT.json') == list(TASKS)
            saved = logic.L.torch.load(OUT / 'candidate.pt', map_location='cpu', weights_only=True)
            assert saved['policy'] == EXPECTED
            assert logic.L.M.digest(saved['adapters']) == logic.L.M.digest(logic.L.adapters(actor))
            result = read_panel(logic, actor, inputs)
            assert result == P.read(OUT / 'main.json')
            P.save(OUT / 'audit.json', result)


def main_panel(logic, actor, evidence, inputs, end):
    storage()
    OUT.mkdir()
    P.save(OUT / 'CANDIDATE_PREFLIGHT.json', evidence)
    state = dict(policy=EXPECTED, adapters=logic.L.adapters(actor))
    checkpoint = OUT / 'candidate.pt'
    logic.L.torch.save(state, checkpoint)
    assert checkpoint.stat().st_size <= 512 * 1024
    loaded = logic.L.torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert logic.L.M.digest(loaded) == logic.L.M.digest(state)
    logic.C.OUT, logic.C.DOC = OUT, DOC
    logic.Native.start(0, end)
    try:
        assert os.sched_getaffinity(0) == {8}
        for i, task in enumerate(TASKS):
            assert collect(logic, actor, task, inputs['tasks'][task]['job'], i, end,
                           cancel=True) == 'ZERO_STEP_PASS'
        P.save(OUT / 'RESET_PREFLIGHT.json', list(TASKS))
        Parent.Resources.require_available()
        for i, task in enumerate(TASKS):
            collect(logic, actor, task, inputs['tasks'][task]['job'], i, end)
    finally:
        assert logic.Native.close() == os.getpid()
    P.save(OUT / 'main.json', read_panel(logic, actor, inputs))
    storage()


def run_phase(mode, outer_stop):
    Parent.exited(UNITS.values())
    Parent.Resources.require_available()
    end = time.time() + LIMITS[mode]
    assert end < outer_stop
    if mode == 'sync':
        P.save(DOC / 'evidence_sync/AUTHORIZATION.json', dict(transport_stop=end, unit=UNITS[mode]))
        command = ['/usr/bin/python3', str(ENTRY), 'transport']
    else:
        command = [str(P.ROOT / 'run_stage.sh'), str(ENTRY), mode]
    launch = Parent.start(UNITS[mode], end-time.time(), '15' if mode == 'sync' else '14',
                          {'main': '8 14', 'audit': '14', 'sync': '15'}[mode],
                          {'main': '6G', 'audit': '3G', 'sync': '512M'}[mode],
                          command, mode, {'STAGE_NIGHT_ACTION_STOP': end})
    while Parent.show(UNITS[mode])['MainPID'] != '0':
        if Parent.Resources.snapshot()['overlap']:
            R.signal(UNITS[mode], launch['InvocationID'], 'TERM')
            Parent.wait(UNITS[mode], launch, min(end, time.time()+4), mode)
            raise RuntimeError('Physical CPU overlap during fixed action')
        if time.time() > end + 3:
            break
        time.sleep(.5)
    Parent.wait(UNITS[mode], launch, end, mode)


def supervise():
    auth = P.read(DOC / 'AUTHORIZATION.json')
    outer_stop = auth['outer_stop']
    assert SUPERVISOR in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    result, error, audit, backup_error = None, None, False, None
    try:
        run_phase('main', outer_stop)
        result = P.read(OUT / 'main.json')
        run_phase('audit', outer_stop)
        audit = result == P.read(OUT / 'audit.json')
        assert audit
    except Exception:
        error = traceback.format_exc()
    Parent.exited(UNITS.values())
    P.save(DOC / 'RESULTS.json', dict(result=result, independent_audit=audit, error=error))
    try:
        if OUT.exists():
            Parent.publish('Record fixed T792 autonomous panel before backup', PATHS)
            storage()
            run_phase('sync', outer_stop)
            P.save(DOC / 'EVIDENCE_REMOTE_RECEIPT.json', Parent.validate_backup())
    except Exception:
        backup_error = traceback.format_exc()
    Parent.exited(UNITS.values())
    P.save(DOC / 'POST_FINALIZER_CHECK.json', dict(independent_audit=audit,
           backup_complete=(DOC / 'EVIDENCE_REMOTE_RECEIPT.json').is_file(), backup_error=backup_error,
           units={unit: Parent.show(unit) for unit in UNITS.values()}, originals_deleted=0, heldout_used=False))
    Parent.publish('Publish T792 autonomous panel and verified backup receipts', PATHS)


def launch():
    DOC.mkdir(exist_ok=True)
    with (DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (DOC / 'AUTHORIZATION.json').exists() and not OUT.exists()
        units = subprocess.check_output(['systemctl', '--user', 'list-units', 'stage-day-t792-*',
                                         '--all', '--no-legend', '--plain'], text=True)
        Parent.exited([line.split()[0] for line in units.splitlines() if line.split()]
                      + [SUPERVISOR, *UNITS.values()])
        inputs = contract()
        prior_panel()
        started = time.monotonic()
        while True:
            snapshot = Parent.Resources.require_available()
            if time.monotonic()-started >= 30:
                break
            time.sleep(.5)
        P.save(DOC / 'PRE_WINDOW_ISOLATION.json', dict(seconds=time.monotonic()-started, **snapshot))
        checked = P.read(DOC / 'OFFLINE_PREFLIGHT.json')
        assert checked['policy_sha256'] == EXPECTED and checked['worst_record_bytes'] <= checked['slot']
        auth = dict(outer_stop=time.time()+260, native=4, physics=116062, commands=10,
                    science_s=125, audit_s=25, transport_s=45, hard_bytes=HARD,
                    admission_bytes=ADMISSION, admitted_increase_bytes=17*2**20, own_bytes=OWN,
                    units=UNITS, supervisor=SUPERVISOR, heldout_excluded='dev_task6_00',
                    user_source='按这个方案开始，同意本轮准入+17 MiB。只跑直接修正候选的四次自主闭环。',
                    storage=storage())
        P.save(DOC / 'AUTHORIZATION.json', auth)
        P.save(DOC / 'INPUT_CONTRACT.json', inputs)
        P.save(DOC / 'SOURCE_LOCK.json', source_lock())
        P.save(DOC / 'REGISTERED_UNITS.json', dict(units=UNITS, supervisor=SUPERVISOR))
        head = Parent.publish('Register only the T792 frozen direct-correction panel', PATHS)
        P.save(DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=head, lsremote_verified=True))
        assert time.time() + sum(LIMITS.values()) + 20 < auth['outer_stop']
        Parent.Resources.require_available()
        Parent.start(SUPERVISOR, auth['outer_stop']-time.time(), '15', '15', '384M',
                     ['/usr/bin/python3', str(ENTRY), 'supervise'], 'supervisor')


def transport():
    import transport as adapter
    adapter.C.DOC, adapter.C.OUT = DOC, OUT
    adapter.C.IDENTIFIER = 't792-outcome-margin-autonomous'
    adapter.C.exited = Parent.exited
    adapter.main()


def preflight():
    Parent.Resources.require_available()
    logic = R.load_logic()
    actor = candidate(logic)
    assert os.sched_getaffinity(0) == {14}
    contract()
    prior_panel()
    P.save(DOC / 'OFFLINE_PREFLIGHT.json', dict(
        policy_sha256=actor.phash(), **capacity(logic), native=0, physics=0, storage=storage()))


if __name__ == '__main__':
    action = sys.argv[1]
    if action in ('main', 'audit'):
        scientific(action)
    else:
        {'launch': launch, 'supervise': supervise, 'transport': transport, 'preflight': preflight}[action]()
