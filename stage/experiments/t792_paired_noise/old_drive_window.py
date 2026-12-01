"""Deterministic drive-only intervention for the first 25 holds of dev_task6_21."""
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

import two_arm_replay as archived

R, P, Parent = archived.R, archived.P, archived.Parent
BASE = archived.check.DOC
MODE = sys.argv[1] if len(sys.argv) > 1 else ''
RESUME = MODE.startswith('resume-')
MODE_PREFIX = 'resume-' if RESUME else ''
PRIOR_DOC = BASE / 'old_drive_window'
PRIOR_OUT = P.RUNS / 't792_old_drive_window'
DOC = PRIOR_DOC / 'isolated_resume' if RESUME else PRIOR_DOC
OUT = P.RUNS / 't792_old_drive_window_resumed' if RESUME else PRIOR_OUT
TASK, HOLDS, CAP, PEAK = 'dev_task6_21', 25, 23334, 1792*1024
PREFIX = 'stage-day-t792-old-drive-resumed' if RESUME else 'stage-day-t792-old-drive'
UNITS = {mode: f'{PREFIX}-{mode}.service' for mode in ('main', 'audit', 'sync')}
SUPERVISOR = f'{PREFIX}-supervisor.service'
FILES = [Path(__file__), P.HERE / 'record_audit.py', P.HERE / 'align_old_command_prefix.py',
         BASE / 'OLD_COMMAND_PREFIX_3900.json', BASE / 'OLD_COMMAND_WINDOW_PROPOSAL.md', DOC]
PATHS = [p.relative_to(P.ROOT) for p in FILES]
P.DOC = Parent.DOC = DOC
P.OUT = Parent.OUT = OUT
P.UNITS, P.SUPERVISOR = UNITS, SUPERVISOR
R.ENTRY = Path(__file__).resolve()
R.LIMITS = dict(main=70., audit=20., sync=30.)


def locked_inputs():
    alignment = P.read(BASE / 'OLD_COMMAND_PREFIX_3900.json')
    assert alignment['repeat_byte_identical'] and alignment['task'] == TASK
    assert alignment['selected']['channel'] == 'drive' and alignment['selected']['start_decision'] == 0
    assert next(row['decision'] for row in alignment['rows'] if row['w_minus_t786'][0] > -1e-4) == HOLDS
    report = P.read(archived.INITIAL_DOC / 'isolated_resume/AUDIT_RECONCILIATION.json')
    assert report['state'] == 'PASS_AFTER_SERIALIZATION_RECONCILIATION'
    result = report['result']
    row = result['panels']['W'][0]
    assert row['task'] == TASK and row['collision'] and row['physics'] == 14195
    assert row['raw_sha256'] == alignment['failure_sha256']
    folder = P.RUNS / 't792_two_arm_replay_resumed'
    w = dict(path=str((folder / 'after_W.pt').relative_to(P.ROOT)),
             sha256=result['checkpoints']['W']['file_sha256'])
    assert w['sha256'] == alignment['w_checkpoint_sha256']
    parent = dict(path=str((folder / 'episode_08.npz').relative_to(P.ROOT)), sha256=row['raw_sha256'])
    old = dict(path=str((archived.check.BASELINE / 'episode_16.npz').relative_to(P.ROOT)),
               sha256=alignment['reference_success_sha256'])
    manifest = P.read(P.MANIFEST)
    reference = manifest['candidate']
    assert reference['sha256'] == alignment['t786_checkpoint_sha256']
    for item in (w, parent, old, reference):
        P.checked(item)
    job = archived.verified_contract()['tasks'][TASK]['job']
    assert job['id'] == TASK and job['case']['step_cap'] == CAP
    assert Path(job['exact_snapshot']).is_absolute()
    return dict(weighted=w, reference=reference, parent=parent, old=old,
                job=job, first=alignment['rows'][0])


def source_lock():
    return dict(archived.source_lock(), **{
        str(p.relative_to(P.ROOT)): P.sha(p.read_bytes()) for p in FILES if p.is_file()
    })


def check_space(auth):
    own = Parent.Night.used(OUT)
    now = Parent.Night.used(P.RUNS)
    projected = now-own+PEAK
    assert own <= PEAK and projected+128*2**20 < auth['admission_bytes']
    assert projected < auth['hard_bytes'] and shutil.disk_usage(P.ROOT).free > 40*2**30
    return dict(runs_bytes=now, projected_bytes=projected, reservation=PEAK, actual_new_bytes=own)


def launch():
    DOC.mkdir(parents=True, exist_ok=True)
    with (PRIOR_DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (DOC / 'AUTHORIZATION.json').exists() and not OUT.exists()
        units = subprocess.check_output(['systemctl', '--user', 'list-units', 'stage-day-t792-*',
                                         '--all', '--no-legend', '--plain'], text=True)
        Parent.exited(line.split()[0] for line in units.splitlines() if line.split())
        Parent.exited([SUPERVISOR, *UNITS.values()])
        inputs = locked_inputs()
        if RESUME:
            prior = P.read(PRIOR_DOC / 'AUTHORIZATION.json')
            prior_result = P.read(PRIOR_DOC / 'RESULTS.json')
            assert prior_result['result'] is None and not PRIOR_OUT.exists()
            assert 'No stable physically separate CPU admission' in prior_result['error']
            assert not (PRIOR_DOC / 'ACTUAL_MAIN_LAUNCH.json').exists()
            assert not (PRIOR_DOC / 'ACTUAL_AUDIT_LAUNCH.json').exists()
            assert not (PRIOR_DOC / 'ACTUAL_SYNC_LAUNCH.json').exists()
            assert inputs == P.read(PRIOR_DOC / 'INPUTS.json')
            check_space(prior)
            wait_for_isolation(prior)
        now = time.time()
        auth = dict(task=TASK, hold_indices=[0, HOLDS-1], window_physics=[0, HOLDS*100],
                    max_native=2, max_physics=2*CAP, max_commands=5, optimizer=0,
                    science_s=85, audit_s=20, transport_s=30, epoch=now,
                    latest_admission=now+900, outer_stop=now+1200, own_bytes=PEAK,
                    hard_bytes=10*2**30, admission_bytes=10721479884+15*2**20,
                    units=UNITS, supervisor=SUPERVISOR, user_source='开始',
                    heldout_excluded='dev_task6_00', next_root_automatic=False)
        if RESUME:
            for key in ('task', 'hold_indices', 'window_physics', 'max_native', 'max_physics',
                        'max_commands', 'optimizer', 'science_s', 'audit_s', 'transport_s',
                        'own_bytes', 'hard_bytes', 'admission_bytes'):
                assert auth[key] == prior[key], key
            auth.update(latest_admission=now+90, outer_stop=now+390,
                        prior_window_closed=True, prior_native=0, prior_physics=0,
                        prior_commands=0, user_source='等 Phase 物理核连续30秒无重叠后，重新锁定窗口，沿用原额度继续。')
        P.save(DOC / 'AUTHORIZATION.json', dict(auth, storage=check_space(auth)))
        P.save(DOC / 'INPUTS.json', inputs)
        P.save(DOC / 'REGISTERED_UNITS.json', dict(units=UNITS, supervisor=SUPERVISOR))
        P.save(DOC / 'SOURCE_LOCK.json', source_lock())
        source = Parent.publish('Register fixed T792 early drive-only intervention', PATHS)
        P.save(DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=source, lsremote_verified=True))
        Parent.start(SUPERVISOR, auth['outer_stop']-time.time(), '15', '15', '384M',
                     ['/usr/bin/python3', str(R.ENTRY), MODE_PREFIX + 'supervise'], 'supervisor')


def wait_for_isolation(auth):
    cutoff = time.monotonic()+900
    clean = None
    print('Waiting for 30 seconds of Phase/Stage physical-core isolation before locking the run window',
          flush=True)
    while time.monotonic() < cutoff:
        current = time.monotonic()
        state = Parent.Resources.snapshot()
        if state['overlap']:
            clean = None
        elif clean is None:
            clean = current
        elif current-clean >= R.STABLE:
            P.save(DOC / 'PRE_WINDOW_ISOLATION.json', dict(
                resources=state, stable_s=current-clean, storage=check_space(auth),
                native=0, physics=0, commands=0))
            print('Physical isolation verified; locking the run window', flush=True)
            return
        time.sleep(.5)
    P.save(DOC / 'PRE_WINDOW_NOT_ADMITTED.json', dict(
        state='PHYSICAL_ISOLATION_WAIT_EXPIRED', resources=Parent.Resources.snapshot(),
        native=0, physics=0, commands=0, window_locked=False))
    Parent.publish('Record T792 drive window isolation wait without a native launch', PATHS)
    raise TimeoutError('No Phase/Stage physical-core isolation before the fixed metadata wait ended')


def prepare(logic, inputs):
    L, np = logic.L, logic.np
    reference, weighted = L.make_actor(), L.make_actor()
    for actor, key in ((reference, 'reference'), (weighted, 'weighted')):
        checkpoint = L.torch.load(P.checked(inputs[key]), map_location='cpu', weights_only=False)
        assert checkpoint['base'] == L.C.LOCK
        L.set_adapters(actor, checkpoint['adapters'])
        assert actor.phash() == checkpoint['policy_hash']
        assert not any(p.requires_grad for p in actor.parameters())
        actor.sample, actor.rng = False, None
    parent, old = (logic.load(P.checked(inputs[key])) for key in ('parent', 'old'))
    contract = dict(tasks={TASK: dict(job=inputs['job'])})
    for key in ('initial', 'goal', 'scene'):
        assert logic.same(parent[key], old[key])
    assert logic.same(parent['states'][0], old['states'][0])
    assert L.verify(weighted, parent, TASK, None, contract)['collision']
    assert L.verify(reference, old, TASK, None, contract)['safe']
    state = L.torch.from_numpy(parent['states'][0:1])
    for actor, key in ((reference, 't786_on_w_history'), (weighted, 'w_executed')):
        with L.torch.no_grad():
            command, _, _, _ = actor.step(state, None)
        assert logic.same(command[0].numpy(), np.asarray(inputs['first'][key], dtype=np.float32))
    assert inputs['first']['t786_on_w_history'][0] != inputs['first']['w_executed'][0]
    L.C.OUT, L.C.DOC = OUT, OUT
    L.C.requests = lambda: [(TASK, None)]
    return contract, reference, weighted, parent


def sizing(logic):
    np = logic.np
    fixture = logic.load(P.checked(dict(
        path='stage/runs/t792_seed1_control_label/branch_0.npz',
        sha256='4bf511490b601c564e4a312961fc4f6567a2725e4a2ab5ae5fdb737e4e4fa5b6')))
    n = len(fixture['states'])
    # Use the existing full-Session layout only to bound serialization.
    fields = ('candidate_command', 'candidate_hidden_before', 'candidate_hidden_after',
              'reference_command', 'reference_hidden_before', 'reference_hidden_after',
              'innovation', 'intervention_physics', 'intervention_index',
              'simulator_command', 'fork_integration')
    largest = {key: np.zeros((value.shape[0]+234-n, *value.shape[1:]), value.dtype)
               if value.ndim and value.shape[0] in (n, n+1) else np.zeros_like(value)
               for key, value in fixture.items() if key not in fields}
    largest.update(terminal_json=np.zeros(logic.recording.JSON_MAX, np.uint8),
                   reference_commands=np.zeros((HOLDS, 2), np.float32),
                   simulator_commands=np.zeros((HOLDS, 2), np.float32))
    size = len(logic.recording.encode(largest))
    assert size <= P.SLOT
    return size


def collect(logic, reference, weighted, parent, slot, clock):
    np, torch = logic.np, logic.L.torch
    worker = logic.Native.worker
    actor = worker['actor']
    logic.L.set_adapters(actor, logic.L.adapters(weighted))
    actor.sample = reference.sample = False
    actor.rng = reference.rng = None
    reference.reset_noise()
    worker['module'].ACTIVE = dict(worker['original'])
    native = worker['native']
    step_checked = native.step_checked
    session = old_hidden = expected = None
    observed = None
    maxima, reference_tape, simulator_tape = [], [], []
    charged, current_max = 0, 0.

    def checked(env, action):
        nonlocal observed
        if expected is not None:
            assert logic.same(action, expected)
            observed = action.copy()
        return step_checked(env, action)

    def guard(physical=False):
        clock.time()

    def charge():
        nonlocal charged, current_max
        charged += 1
        assert charged <= CAP
        current_max = max(current_max, float(np.abs(session.env.data.qpos[:2]).max()))

    def record(error=None):
        data = logic.recording.capture(session, task=TASK, seed=[-1,-1], policy=actor.phash(),
                                       max_abs_xy=maxima, error=error)
        data.update(reference_commands=np.asarray(reference_tape, dtype=np.float32).reshape(-1,2),
                    simulator_commands=np.asarray(simulator_tape, dtype=np.float32).reshape(-1,2))
        return data

    try:
        native.step_checked = checked
        job = worker['contract']['tasks'][TASK]['job']
        session = worker['owner'].Session(job, native, worker['create'], worker['wrapper'], guard, charge, actor)
        assert logic.same(session.initial, parent['initial'])
        assert logic.same(session.packet(), parent['states'][0]) and not session.hidden.any()
        while not session.done():
            current_max = float(np.abs(session.env.data.qpos[:2]).max())
            index = len(session.rows)
            if index < HOLDS:
                state = torch.from_numpy(session.packet()[None])
                with torch.no_grad():
                    reference_action, _, old_hidden, _ = reference.step(state, old_hidden)
                    normalized = actor.normalized(state)
                    encoded, _ = actor.core(actor.encoder(normalized)[None], session.hidden)
                    proposed = actor.location(encoded[0], normalized)[0].clamp(-1,1).float().numpy()
                target = reference_action[0].numpy().copy()
                expected = proposed.copy()
                expected[0] = target[0]
                if index == 0:
                    assert logic.same(proposed, parent['actions'][0]) and proposed[0] != target[0]
                observed = None
                row, _ = session.step(forced=expected, owner=1)
                assert observed is not None and logic.same(observed, row[1])
                assert logic.same(proposed, actor.tape[-1]['raw_actions'].clip(-1,1).astype('f4'))
                reference_tape.append(target)
                simulator_tape.append(observed)
                expected = None
            else:
                session.step()
            maxima.append(current_max)
        data = record()
        logic.recording.persist(OUT / f'branch_{slot}.npz', data, P.SLOT)
        assert charged == int(data['steps_charged'])
        return data
    except BaseException:
        P.save(OUT / f'failure_{slot}.json', dict(steps_charged=charged, traceback=traceback.format_exc()))
        if session is not None and not (OUT / f'branch_{slot}.npz').exists():
            logic.recording.persist(OUT / f'partial_{slot}.npz', record('partial capture'), P.SLOT)
        raise
    finally:
        native.step_checked = step_checked
        if session is not None:
            session.close()


def verify(logic, data, reference, weighted, parent):
    torch, np = logic.L.torch, logic.np
    status = logic.record_audit.structure(data, initial_drive_window=HOLDS)
    assert logic.same(data['initial'], parent['initial']) and logic.same(data['states'][0], parent['states'][0])
    assert logic.same(data['scene'], parent['scene']) and logic.same(data['goal'], parent['goal'])
    assert logic.same(data['raw'][0].clip(-1,1).astype('f4'), parent['actions'][0])
    logic.record_audit.causal(data, weighted, torch, initial_drive_window=HOLDS)
    reference.reset_noise()
    hidden = None
    with torch.no_grad():
        for state, archived_command in zip(data['states'][:HOLDS], data['reference_commands'], strict=True):
            command, _, hidden, _ = reference.step(torch.from_numpy(state[None]), hidden)
            assert logic.same(command[0].numpy(), archived_command)
    steps = int(data['counts'][:HOLDS].sum())
    assert steps <= HOLDS*100
    boundary = bool(data['max_abs_xy'].max() > 7.)
    terminal = logic.record_audit.read_json(data['terminal_json'])
    changed = data['actions'][:HOLDS,0] != data['raw'][:HOLDS,0].clip(-1,1).astype('f4')
    safe = status['goal'] and not (status['collision'] or status['timeout'] or boundary)
    return dict(safe=safe, collision=status['collision'], goal=status['goal'], timeout=status['timeout'],
                boundary=boundary, physics=status['physics'], remaining_m=terminal['remaining_m'],
                drive_changed_holds=int(np.count_nonzero(changed)), intervention_physics=steps,
                window_complete=steps==HOLDS*100, first_w=data['raw'][0].clip(-1,1).astype('f4').tolist(),
                first_actual=data['actions'][0].tolist())


def scientific(mode):
    logic = R.load_logic()
    assert UNITS[mode] in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    P.save(DOC / f'{mode}_import_ready.json', dict(pid=os.getpid(), physics=0, models_loaded=False))
    clock_path = DOC / f'{mode}_clock.json'
    while P.read(clock_path)['started'] is None:
        assert time.time() < end
        time.sleep(.05)
    clock = R.B.WorkClock(clock_path, end)
    logic.Native.time = clock

    def stop(signum, frame):
        raise TimeoutError(f'Fixed Stage service stop, signal {signum}')

    def forbidden(*args, **kwargs):
        raise RuntimeError('The fixed drive intervention forbids optimization')

    signal.signal(signal.SIGTERM, stop)
    logic.L.torch.Tensor.backward = logic.L.torch.autograd.grad = logic.L.torch.optim.Adam.step = forbidden
    with (P.RUNS / '.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main = mode == 'main'
        if main:
            OUT.mkdir()
        inputs = locked_inputs()
        assert inputs == P.read(DOC / 'INPUTS.json')
        contract, reference, weighted, parent = prepare(logic, inputs)
        preflight = dict(state='PASS', reset_and_source_verified=True, snapshot_record_cap=sizing(logic),
                         first_w=inputs['first']['w_executed'],
                         first_t786=inputs['first']['t786_on_w_history'], zero_physics=True)
        started = False
        try:
            if main:
                P.save(OUT / 'INPUT_CONTRACT.json', contract)
                logic.Native.start(0, R.LIMITS['main'])
                started = True
                assert logic.Native.collect(0, logic.L.adapters(weighted), True) == 'ZERO_STEP_PASS'
                assert clock.time() < 30.
                P.save(OUT / 'PREFLIGHT.json', preflight)
            else:
                assert preflight == P.read(OUT / 'PREFLIGHT.json')
                assert contract == P.read(OUT / 'INPUT_CONTRACT.json')

            def read_branch(index):
                return (collect(logic, reference, weighted, parent, index, clock) if main
                        else logic.load(OUT / f'branch_{index}.npz'))

            first = read_branch(0)
            result = verify(logic, first, reference, weighted, parent)
            replay = None
            if result['safe']:
                second = read_branch(1)
                replay = verify(logic, second, reference, weighted, parent)
                replay['exact'] = first.keys() == second.keys() and all(
                    logic.same(first[key], second[key]) for key in first)
            else:
                assert not (OUT / 'branch_1.npz').exists()
        finally:
            if started:
                assert logic.Native.close() == os.getpid()
        state = ('SAFE_GOAL_EXACT' if replay and replay['exact'] and result['window_complete']
                 else 'SAFE_GOAL_UNCONFIRMED' if result['safe'] else 'NO_SAFE_GOAL')
        count = 1 + bool(replay)
        outcome = dict(task=TASK, state=state, archived_w_collision_physics=14195,
                       branch=result, replay=replay, native=count,
                       physics=result['physics']+(replay['physics'] if replay else 0),
                       commands=3+count, optimizer=0)
        assert outcome['physics'] <= 2*CAP and outcome['commands'] <= 5
        if not main:
            assert outcome == P.read(OUT / 'main.json')
        P.save(OUT / f'{mode}.json', outcome)


def transport():
    import transport as adapter
    adapter.C.DOC, adapter.C.OUT = DOC, OUT
    adapter.C.IDENTIFIER = 't792-old-drive-window-resumed' if RESUME else 't792-old-drive-window'
    adapter.C.exited = Parent.exited
    adapter.main()


def supervise():
    assert SUPERVISOR in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    assert P.read(DOC / 'SOURCE_LOCK.json') == source_lock()
    auth = P.read(DOC / 'AUTHORIZATION.json')
    R.space = check_space
    result, error, backup_error, audited, backed = None, None, None, False, False
    try:
        R.await_stable(auth)
        auth = dict(auth, outer_stop=min(auth['outer_stop'], time.time()+300))
        P.save(DOC / 'ACTUAL_ADMISSION.json', dict(resources=Parent.Resources.require_available(),
               stable_s=R.STABLE, storage=check_space(auth), outer_stop=auth['outer_stop']))
        R.phase('main', dict(auth, outer_stop=auth['outer_stop']-85), MODE_PREFIX)
        result = P.read(OUT / 'main.json')
        R.phase('audit', dict(auth, outer_stop=auth['outer_stop']-42), MODE_PREFIX)
        audited = result == P.read(OUT / 'audit.json')
        assert audited
    except Exception:
        error = traceback.format_exc()
    Parent.exited(UNITS.values())
    P.save(DOC / 'RESULTS.json', dict(result=result, independent_audit=audited, error=error))
    try:
        if OUT.exists():
            Parent.publish('Record T792 early drive-only result before evidence sync', PATHS)
            check_space(auth)
            while Parent.Resources.snapshot()['overlap'] and time.time()+30 < auth['outer_stop']:
                time.sleep(.5)
            R.phase('sync', auth, MODE_PREFIX)
            P.save(DOC / 'EVIDENCE_REMOTE_RECEIPT.json', Parent.validate_backup())
            backed = True
    except Exception:
        backup_error = traceback.format_exc()
    Parent.exited(UNITS.values())
    P.save(DOC / 'POST_FINALIZER_CHECK.json', dict(independent_audit=audited, backup_complete=backed,
           backup_error=backup_error, actual_units={u: Parent.show(u) for u in UNITS.values()},
           originals_deleted=0, heldout_used=False, next_root_automatic=False))
    Parent.publish('Publish T792 drive-only results and evidence receipts', PATHS)


if __name__ == '__main__':
    mode = MODE.removeprefix(MODE_PREFIX)
    if mode == 'check':
        logic = R.load_logic()
        inputs = locked_inputs()
        prepare(logic, inputs)
        print('Zero-physics input and command checks pass. Max record bytes:', sizing(logic))
    elif mode in ('main', 'audit'):
        scientific(mode)
    else:
        {'launch': launch, 'supervise': supervise, 'transport': transport}[mode]()
