"""Fixed common-history command interventions on individually scoped T792 seeds."""
import fcntl
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback


support_spec = importlib.util.spec_from_file_location(
    't792_seed3_control_support', Path(__file__).with_name('recover.py'))
R = importlib.util.module_from_spec(support_spec)
support_spec.loader.exec_module(R)
P = R.P
Parent = R.Parent
BASE = R.BASE_DOC
ENTRY_MODE = sys.argv[1] if len(sys.argv) > 1 else ''
CONTROL = ENTRY_MODE.startswith('seed1-')
REPAIR = ENTRY_MODE.startswith('repair-') or ENTRY_MODE == 'launch-repair'
PROPOSAL = BASE / ('OUTCOME_WEIGHTED_REPLAY_MINIMAL_PLAN.md' if CONTROL else 'SEED3_SINGLE_HOLD_PROPOSAL.md')
PRIOR_DOC = BASE / 'remaining_seeds/runtime_alias_repair'
PRIOR_OUT = P.RUNS / 't792_paired_noise_remaining_seeds_final'
STARTUP_DOC = BASE / 'seed3_single_hold'
STARTUP_OUT = P.RUNS / 't792_seed3_single_hold'
DOC = BASE / 'seed1_control_label' if CONTROL else STARTUP_DOC / 'reset_path_repair' if REPAIR else STARTUP_DOC
OUT = P.RUNS / 't792_seed1_control_label' if CONTROL else P.RUNS / 't792_seed3_single_hold_repaired' if REPAIR else STARTUP_OUT
SEED = [66920261120, 1 if CONTROL else 3]
CUT = 22 if CONTROL else 20
PREFIX_STEPS = CUT * 100
REFERENCE_PHYSICS = 18879 if CONTROL else 18704
PARENT_PHYSICS = 19480 if CONTROL else 15755
CAP = 23334
PEAK = (1280 if CONTROL else 1792) * 1024
PREFIX = ('stage-day-t792-seed1-control' if CONTROL else
          'stage-day-t792-seed3-repaired' if REPAIR else 'stage-day-t792-seed3')
UNITS = {mode: f'{PREFIX}-{mode}.service' for mode in ('main', 'audit', 'sync')}
SUPERVISOR = f'{PREFIX}-supervisor.service'
PATHS = [path.relative_to(P.ROOT) for path in
         (DOC, PROPOSAL, Path(__file__), P.HERE / 'record_audit.py')]
P.DOC, Parent.DOC = DOC, DOC
P.OUT, Parent.OUT = OUT, OUT
P.UNITS, P.SUPERVISOR = UNITS, SUPERVISOR
R.ENTRY = Path(__file__).resolve()
R.LIMITS = dict(main=50. if CONTROL else 64. if REPAIR else 70., audit=20., sync=20. if REPAIR else 30.)


def locked_inputs():
    assert P.sha(P.MANIFEST.read_bytes()) == P.MANIFEST_SHA
    design = P.read(P.MANIFEST)
    assert design['id'] == design['job']['id'] == P.TASK == 'dev_task6_20'
    assert design['job']['case']['step_cap'] == CAP and design['sigma'] == [.05, .05]
    for key in ('candidate', 't501_behavior_model', 'reset_snapshot'):
        P.checked(design[key])
    row = design['seeds'][SEED[1]]
    assert row['seed'] == SEED and row['old_terminal'] == 'SAFE_GOAL' and row['physics'] == REFERENCE_PHYSICS
    assert P.checked(row['original']).read_bytes() == P.checked(row['audit_exact_replay']).read_bytes()
    previous = P.read(PRIOR_DOC / 'RESULTS.json')
    assert previous['independent_audit'] and previous['result']['loss_indices'] == [3]
    result = previous['result']['paired'][SEED[1]]
    assert result['seed'] == SEED and result['current']['physics'] == PARENT_PHYSICS
    assert result['current']['safe' if CONTROL else 'collision']
    receipt = P.read(PRIOR_DOC / 'EVIDENCE_REMOTE_RECEIPT.json')
    assert receipt['state'] == 'FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED'
    parent = PRIOR_OUT / f'episode_{SEED[1]:02d}.npz'
    assert P.sha(parent.read_bytes()) == result['sha256']
    if CONTROL:
        assert result['sha256'] == '53b06f2abb8d4fec1a18ca12cb4037af3bf7246069aa046305069b17073990e1'
        index = P.read(PRIOR_DOC / 'evidence_sync/INVENTORY.json')['files']
        assert any(item['path'] == str(parent.relative_to(P.ROOT)) and item['sha256'] == result['sha256']
                   for item in index)
    else:
        assert previous['result']['replay']['exact']
        assert P.sha((PRIOR_OUT / 'episode_04.npz').read_bytes()) == result['sha256']
    return dict(job=design['job'], initial_contract=design['initial_contract'],
                candidate=design['candidate'], t501_policy_hash=design['t501_behavior_policy_hash'],
                reset_snapshot=design['reset_snapshot'],
                old=row['original'], failure=dict(path=str(parent.relative_to(P.ROOT)), sha256=result['sha256']))


def source_lock():
    result = R.locked_sources()
    for path in (PROPOSAL, P.ROOT / 'run_stage.sh', Path(R.Parent.Resources.__file__),
                 R.Parent.Night.HERE / 'transport.py', R.Parent.Night.HERE / 'stage1130_support.py',
                 P.ROOT / 'stage/experiments/completed_run_sync/sync.py',
                 Path(Parent.__file__), P.ROOT / 'stage/experiments/t381_native_mppi_teacher/run.py'):
        result[str(path.relative_to(P.ROOT))] = P.sha(path.read_bytes())
    return result


def check_space(auth):
    import shutil
    own = Parent.Night.used(OUT)
    startup_bytes = Parent.Night.used(STARTUP_OUT) if REPAIR else 0
    projected = Parent.Night.used(P.RUNS) - own - startup_bytes + PEAK
    assert own + startup_bytes <= PEAK
    assert projected + 128 * 2**20 < auth['admission_bytes']
    assert projected < auth['hard_bytes'] and shutil.disk_usage(P.ROOT).free > 40 * 2**30
    return dict(new_bytes=own, projected_bytes=projected, reservation_bytes=PEAK)


def start():
    DOC.mkdir(parents=True, exist_ok=True)
    with (DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (DOC / 'AUTHORIZATION.json').exists() and not OUT.exists()
        units = subprocess.check_output(['systemctl', '--user', 'list-units', 'stage-day-t792-*',
                                        '--all', '--no-legend', '--plain'], text=True)
        Parent.exited(line.split()[0] for line in units.splitlines() if line.split())
        Parent.exited([SUPERVISOR, *UNITS.values()])
        inputs = locked_inputs()
        now = time.time()
        max_native = 1 if CONTROL else 2
        auth = dict(task=P.TASK, seed=SEED, cut_index=CUT, cut_steps=PREFIX_STEPS, max_native=max_native,
                    max_physics=max_native * CAP, max_commands=3 + max_native, optimizer=0, own_bytes=PEAK,
                    science_s=65 if CONTROL else 85, audit_s=20, transport_s=30,
                    epoch=now, latest_admission=now + 900, outer_stop=now + 1200,
                    hard_bytes=10 * 2**30, admission_bytes=10721479884 + 11 * 2**20,
                    authorized_admission_increase_bytes=11 * 2**20, units=UNITS,
                    supervisor=SUPERVISOR, heldout_excluded='dev_task6_00',
                    other_task_excluded='dev_task6_23', next_root_automatic=False)
        if CONTROL:
            auth.update(scope='One seed-one label check only', require_replay=False,
                        approval='先只补种子1的对照标签，同意本轮准入+11 MiB。')
        if REPAIR:
            approval = os.environ.get('STAGE_T792_COMMAND_APPROVAL')
            assert approval, 'Explicit authorization for three additional commands is required'
            previous = P.read(STARTUP_DOC / 'AUTHORIZATION.json')
            expired_cutoff = P.read(STARTUP_DOC / 'ACTUAL_ADMISSION.json')['outer_stop']
            assert previous['max_commands'] == 5
            assert not (STARTUP_OUT / 'RESET_PREFLIGHT.json').exists()
            assert not list(STARTUP_OUT.glob('*.npz'))
            assert 'FileNotFoundError' in (STARTUP_OUT / 'main_failure.txt').read_text()
            assert P.read(STARTUP_DOC / 'POST_FINALIZER_CHECK.json')['backup_complete']
            prior_main = P.read(STARTUP_DOC / 'main_work_cost.json')['active_seconds']
            prior_sync = P.read(STARTUP_DOC / 'ACTUAL_SYNC_EXIT.json')['observed_s']
            assert prior_main + R.LIMITS['main'] + 15 <= 85
            assert prior_sync + R.LIMITS['sync'] <= 30
            auth.update(max_commands=8, prior_commands=3, approval=approval,
                        prior_science_s=prior_main, prior_transport_s=prior_sync,
                        prior_action_stop=expired_cutoff,
                        scope='One newly authorized reset-path recovery window; original run stays closed',
                        zero_step_preflight_s=30-prior_main)
        P.save(DOC / 'AUTHORIZATION.json', dict(auth, storage=check_space(auth)))
        P.save(DOC / 'REGISTERED_UNITS.json', dict(units=UNITS, supervisor=SUPERVISOR))
        P.save(DOC / 'INPUTS.json', inputs)
        P.save(DOC / 'SOURCE_LOCK.json', source_lock())
        source = Parent.publish(f'Register T792 seed {SEED[1]} single-hold branch', PATHS)
        P.save(DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=source, lsremote_verified=True))
        Parent.start(SUPERVISOR, auth['outer_stop'] - time.time(), '15', '15', '384M',
                     ['/usr/bin/python3', str(R.ENTRY), mode_prefix() + 'supervise'], 'supervisor')


def mode_prefix():
    return 'seed1-' if CONTROL else 'repair-' if REPAIR else ''


def prepare(logic, inputs):
    np, L = logic.np, logic.L
    reference, candidate = L.make_actor(), L.make_actor()
    assert reference.phash() == inputs['t501_policy_hash']
    checkpoint = L.torch.load(P.checked(inputs['candidate']), map_location='cpu', weights_only=False)
    assert checkpoint['base'] == logic.C.LOCK
    weights = checkpoint['adapters']
    L.set_adapters(candidate, weights)
    assert checkpoint['policy_hash'] == candidate.phash()
    old, failure = (logic.load(P.checked(inputs[key])) for key in ('old', 'failure'))
    assert failure['seed'].tolist() == SEED and failure['policy'].item() == candidate.phash()
    logic.record_audit.structure(failure)
    parent_flags = [0, 1, 0] if CONTROL else [1, 0, 0]
    assert failure['end_flags'][-1].tolist() == parent_flags
    assert int(failure['steps_charged']) == PARENT_PHYSICS
    if CONTROL:
        assert failure['max_abs_xy'].max() <= 7.
    assert old['end_flags'][-1].tolist() == [0, 1, 0] and int(old['native_counts'].sum()) == REFERENCE_PHYSICS
    n = min(len(old['poses']), len(failure['poses']))
    assert logic.same(old['innovations'][:n], failure['innovations'][:n])
    assert logic.same(old['native_counts'][:n-1], failure['native_counts'][:n-1])
    assert logic.same(old['initial_native_integration'], failure['initial'])
    assert logic.same(old['task_goal_xy'], failure['goal'])
    assert logic.same(old['scene_sha256'], failure['scene_sha256'])
    gap = np.linalg.norm(old['poses'][:n, :2] - failure['poses'][:n, :2], axis=1)
    assert int(np.flatnonzero(gap >= .01)[0]) == CUT
    assert int(failure['native_counts'][:CUT].sum()) == PREFIX_STEPS
    commands = same_history(logic, failure, reference, candidate)
    assert logic.same(commands['candidate_command'], failure['actions'][CUT])
    assert logic.same(commands['candidate_hidden_before'], failure['hidden_before'][CUT])
    assert logic.same(commands['innovation'], failure['innovations'][CUT])
    return reference, candidate, weights, failure, commands


def same_history(logic, record, reference, candidate):
    np = logic.np
    values = {}
    for name, actor in (('reference', reference), ('candidate', candidate)):
        actor.reset_noise()
        actor.sample, actor.rng = True, np.random.default_rng(SEED)
        hidden = None
        with logic.L.torch.no_grad():
            for state in record['states'][:CUT + 1]:
                before = hidden
                command, _, hidden, _ = actor.step(logic.L.torch.from_numpy(state[None]), hidden)
        values[name + '_command'] = command[0].numpy().copy()
        values[name + '_hidden_before'] = before[0, 0].numpy().copy()
        values[name + '_hidden_after'] = hidden[0, 0].numpy().copy()
        innovation = actor.tape[-1]['innovations'].copy()
        if 'innovation' in values:
            assert logic.same(values['innovation'], innovation)
        values['innovation'] = innovation
    return values


def setup_contract(logic, inputs):
    job = dict(inputs['job'], initial_contract=inputs['initial_contract'],
               exact_snapshot=str(P.checked(inputs['reset_snapshot'])))
    contract = dict(tasks={P.TASK: dict(job=job)})
    logic.C.OUT = logic.C.DOC = OUT
    logic.C.requests = lambda: [(P.TASK, None)]
    return contract


def check_prefix(logic, data, parent):
    for key in ('states', 'next_states', 'actions', 'native_counts', 'poses', 'next_poses',
                'history_poses', 'history_goals', 'history_times', 'hidden_before',
                'innovations', 'raw_actions', 'locations', 'hold_sha256'):
        assert logic.same(data[key][:CUT], parent[key][:CUT]), key
    for key in ('states', 'poses', 'history_poses', 'history_goals', 'history_times', 'hidden_before'):
        assert logic.same(data[key][CUT], parent[key][CUT]), key
    assert logic.same(data['initial'], parent['initial'])


def collect(logic, index, reference, weights, parent, commands, clock):
    np, torch, Native = logic.np, logic.L.torch, logic.Native
    worker = Native.worker
    actor = worker['actor']
    logic.L.set_adapters(actor, weights)
    actor.sample, actor.rng = True, np.random.default_rng(SEED)
    reference.reset_noise()
    reference.sample, reference.rng = True, np.random.default_rng(SEED)
    worker['module'].ACTIVE = dict(worker['original'])
    session = None
    charged, index_max = 0, 0.
    maxima, submitted = [], []
    override_count = 0
    intervention_active = False
    integration = None
    native = worker['native']
    native_step = native.step_checked

    def checked_step(env, action):
        nonlocal override_count
        if intervention_active:
            assert logic.same(action, commands['reference_command'])
            override_count += 1
        return native_step(env, action)

    def guard(physical=False):
        clock.time()

    def charge():
        nonlocal charged, index_max
        charged += 1
        assert charged <= CAP
        index_max = max(index_max, float(np.abs(session.env.data.qpos[:2]).max()))

    def record(error=None):
        data = logic.recording.capture(session, task=P.TASK, seed=SEED, policy=actor.phash(),
                                       max_abs_xy=maxima, error=error)
        data.update(commands, intervention_physics=np.asarray(override_count),
                    intervention_index=np.asarray(CUT), simulator_command=np.asarray(submitted),
                    fork_integration=np.asarray([] if integration is None else integration))
        return data

    try:
        native.step_checked = checked_step
        job = worker['contract']['tasks'][P.TASK]['job']
        session = worker['owner'].Session(job, native, worker['create'], worker['wrapper'], guard, charge, actor)
        assert logic.same(session.initial, parent['initial'])
        old_hidden = None
        while not session.done():
            i = len(session.rows)
            index_max = float(np.abs(session.env.data.qpos[:2]).max())
            if i <= CUT:
                packet = session.packet()
                assert session.steps == i * 100 and logic.same(packet, parent['states'][i])
                with torch.no_grad():
                    old_command, _, old_hidden, _ = reference.step(torch.from_numpy(packet[None]), old_hidden)
            if i == CUT:
                assert logic.same(session.hidden[0, 0].numpy(), parent['hidden_before'][i])
                assert logic.same(session.previous, parent['actions'][i-1])
                assert logic.same(old_command[0].numpy(), commands['reference_command'])
                assert logic.same(reference.tape[-1]['innovations'], commands['innovation'])
                assert not np.array_equal(commands['reference_command'], commands['candidate_command'])
                integration = worker['owner'].E.N.K.R.integration(session.env).copy()
                P.save(OUT / f'fork_{index}.json', dict(index=CUT, physics=session.steps,
                       prefix_bitwise=True, integration_sha256=P.sha(integration.tobytes()),
                       t786=commands['candidate_command'].tolist(), t501=commands['reference_command'].tolist()))
                intervention_active = True
                row, _ = session.step(forced=commands['reference_command'], owner=1)
                intervention_active = False
                submitted = row[1].copy()
                assert logic.same(submitted, commands['reference_command'])
                assert override_count == int(row[2])
                assert logic.same(actor.tape[-1]['raw_actions'].clip(-1,1).astype('f4'),
                                  commands['candidate_command'])
                assert logic.same(row[3][117:119], submitted)
            else:
                row, digest = session.step()
                if i < CUT:
                    for key, val in (('states', row[0]), ('actions', row[1]), ('poses', row[4]),
                                     ('hold_sha256', digest), ('innovations', actor.tape[-1]['innovations'])):
                        assert logic.same(val, parent[key][i]), (key, i)
            maxima.append(index_max)
        data = record()
        logic.recording.persist(OUT / f'branch_{index}.npz', data, P.SLOT)
        assert charged == int(data['steps_charged'])
        return data
    except BaseException as exc:
        if session is not None and not (OUT / f'branch_{index}.npz').exists():
            logic.recording.persist(OUT / f'partial_{index}.npz', record(exc), P.SLOT)
        P.save(OUT / f'failure_{index}.json', dict(steps_charged=charged, traceback=traceback.format_exc()))
        raise
    finally:
        native.step_checked = native_step
        if session is not None:
            session.close()


def independently_check(logic, data, parent, reference, candidate):
    check = logic.record_audit.structure(data, intervention=CUT)
    check_prefix(logic, data, parent)
    expected = same_history(logic, data, reference, candidate)
    for key, value in expected.items():
        assert logic.same(data[key], value), key
    assert logic.same(data['candidate_command'], parent['actions'][CUT])
    assert logic.same(data['actions'][CUT], data['simulator_command'])
    assert logic.same(data['next_states'][CUT, 117:119], data['simulator_command'])
    assert int(data['intervention_physics']) == int(data['counts'][CUT]) <= 100
    assert int(data['intervention_index']) == CUT and int(data['counts'][:CUT].sum()) == PREFIX_STEPS
    assert data['fork_integration'].shape == (203,)
    assert logic.same(data['fork_integration'][1:3], data['poses'][CUT, :2])
    logic.record_audit.causal(data, candidate, logic.L.torch, intervention=CUT)
    terminal = logic.record_audit.read_json(data['terminal_json'])
    boundary = bool(data['max_abs_xy'].max() > 7.)
    safe = check['goal'] and not (check['collision'] or check['timeout'] or boundary)
    return dict(safe=safe, collision=check['collision'], goal=check['goal'], timeout=check['timeout'],
                boundary=boundary, physics=check['physics'], remaining_m=terminal['remaining_m'],
                candidate=data['candidate_command'].tolist(), executed=data['simulator_command'].tolist(),
                intervention_physics=int(data['intervention_physics']), prefix_physics=PREFIX_STEPS)


def sizing(logic, record, commands):
    np = logic.np
    n = len(record['states'])
    largest = {key: np.resize(value, (value.shape[0] + 234 - n, *value.shape[1:]))
               if value.ndim and value.shape[0] in (n, n+1) else value
               for key, value in record.items()}
    largest.update(commands, terminal_json=np.zeros(logic.recording.JSON_MAX, np.uint8),
                   intervention_physics=np.asarray(100), intervention_index=np.asarray(CUT),
                   simulator_command=np.zeros(2, np.float32), fork_integration=np.zeros(203))
    size = len(logic.recording.encode(largest))
    assert size <= P.SLOT
    return size


def run_science(logic, mode, clock):
    inputs = locked_inputs()
    assert inputs == P.read(DOC / 'INPUTS.json')
    reference, candidate, weights, parent, commands = prepare(logic, inputs)
    contract = setup_contract(logic, inputs)
    size = sizing(logic, parent, commands)
    changed = not logic.np.array_equal(commands['candidate_command'], commands['reference_command'])
    preflight = dict(state='COMMAND_DIFFERENT' if changed else 'NO_EXECUTION_DIFFERENCE',
                     candidate=commands['candidate_command'].tolist(), reference=commands['reference_command'].tolist(),
                     cut_index=CUT, prefix_physics=PREFIX_STEPS, max_record_fixture_bytes=size,
                     archived_t786_physics=PARENT_PHYSICS)
    if mode == 'main':
        P.save(OUT / 'COMMAND_PREFLIGHT.json', preflight)
    else:
        assert preflight == P.read(OUT / 'COMMAND_PREFLIGHT.json')
    if not changed:
        result = dict(state=preflight['state'], runs=0, physics=0, commands=0, branch=None, replay=None)
    else:
        started = False
        try:
            if mode == 'main':
                P.save(OUT / 'INPUT_CONTRACT.json', contract)
                logic.Native.start(0, R.LIMITS['main'])
                started = True
                assert logic.Native.collect(0, weights, True) == 'ZERO_STEP_PASS'
                assert clock.time() < P.read(DOC / 'AUTHORIZATION.json').get('zero_step_preflight_s', 30.)
                P.save(OUT / 'RESET_PREFLIGHT.json', dict(state='PASS', native=0, physics=0))
            else:
                assert P.read(OUT / 'RESET_PREFLIGHT.json')['state'] == 'PASS'
                assert contract == P.read(OUT / 'INPUT_CONTRACT.json')
            first = (collect(logic, 0, reference, weights, parent, commands, clock)
                     if started else logic.load(OUT / 'branch_0.npz'))
            score = independently_check(logic, first, parent, reference, candidate)
            replay = None
            if score['safe'] and not CONTROL:
                second = (collect(logic, 1, reference, weights, parent, commands, clock)
                          if started else logic.load(OUT / 'branch_1.npz'))
                replay = independently_check(logic, second, parent, reference, candidate)
                replay['exact'] = first.keys() == second.keys() and all(
                    logic.same(first[key], second[key]) for key in first)
            else:
                assert not (OUT / 'branch_1.npz').exists()
            runs = 1 + bool(replay)
            physics = score['physics'] + (replay['physics'] if replay else 0)
            assert runs <= 2 and physics <= 2 * CAP
            if CONTROL:
                state = 'CONTROL_LABEL_QUALIFIED' if score['safe'] else 'CONTROL_LABEL_NOT_QUALIFIED'
            else:
                state = ('SINGLE_HOLD_RECOVERY' if replay and replay['exact'] else
                         'UNCONFIRMED_RECOVERY' if replay else 'SINGLE_HOLD_NO_RECOVERY')
            result = dict(state=state, runs=runs, physics=physics, commands=3 + runs,
                          branch=score, replay=replay)
        finally:
            if started:
                assert logic.Native.close() == os.getpid()
    result.update(task=P.TASK, seed=SEED, optimizer=0, audit_new_physics=0)
    auth = P.read(DOC / 'AUTHORIZATION.json')
    assert result['runs'] <= auth['max_native'] and result['physics'] <= auth['max_physics']
    assert result['commands'] + auth.get('prior_commands', 0) <= auth['max_commands']
    if mode == 'audit':
        assert P.read(OUT / 'main.json') == result
    P.save(OUT / (mode + '.json'), result)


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
    logic.time = logic.Native.time = clock

    def interrupted(signum, frame):
        raise TimeoutError(f'T792 service stopped by signal {signum}')

    def forbidden(*args, **kwargs):
        raise RuntimeError('T792 single-hold branch forbids learning')

    signal.signal(signal.SIGTERM, interrupted)
    logic.L.torch.Tensor.backward = logic.L.torch.autograd.grad = logic.L.torch.optim.Adam.step = forbidden
    with (P.RUNS / '.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == 'main':
            OUT.mkdir()
        try:
            run_science(logic, mode, clock)
        except BaseException:
            (OUT / f'{mode}_failure.txt').write_text(traceback.format_exc())
            raise


def transport():
    import transport as adapter
    adapter.C.DOC, adapter.C.OUT = DOC, OUT
    adapter.C.IDENTIFIER = ('t792-seed1-control-label' if CONTROL else
                            't792-seed3-single-hold-repaired' if REPAIR else 't792-seed3-single-hold')
    adapter.C.exited = Parent.exited
    adapter.main()


def supervise():
    auth = P.read(DOC / 'AUTHORIZATION.json')
    assert SUPERVISOR in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    assert P.read(DOC / 'SOURCE_LOCK.json') == source_lock()
    R.space = check_space
    error, backup_error, result, audited, backed = None, None, None, False, False
    try:
        R.await_stable(auth)
        auth = dict(auth, outer_stop=min(auth['outer_stop'], time.time() + 300))
        P.save(DOC / 'ACTUAL_ADMISSION.json', dict(
            stable_s=R.STABLE, resources=Parent.Resources.require_available(),
            outer_stop=auth['outer_stop'], storage=check_space(auth)))
        prefix = mode_prefix()
        R.phase('main', dict(auth, outer_stop=auth['outer_stop'] - (70 if REPAIR else 85)), prefix)
        result = P.read(OUT / 'main.json')
        R.phase('audit', dict(auth, outer_stop=auth['outer_stop'] - (30 if REPAIR else 42)), prefix)
        audited = result == P.read(OUT / 'audit.json')
        assert audited
    except Exception:
        error = traceback.format_exc()
    Parent.exited(UNITS.values())
    P.save(DOC / 'RESULTS.json', dict(result=result, independent_audit=audited, error=error))
    try:
        if OUT.exists():
            Parent.publish(f'Record T792 seed {SEED[1]} branch results before evidence sync', PATHS)
            check_space(auth)
            while Parent.Resources.snapshot()['overlap'] and time.time() + 30 < auth['outer_stop']:
                time.sleep(.5)
            R.phase('sync', auth, mode_prefix())
            P.save(DOC / 'EVIDENCE_REMOTE_RECEIPT.json', Parent.validate_backup())
            backed = True
    except Exception:
        backup_error = traceback.format_exc()
    Parent.exited(UNITS.values())
    P.save(DOC / 'POST_FINALIZER_CHECK.json', dict(independent_audit=audited, backup_complete=backed,
           backup_error=backup_error, actual_units={unit: Parent.show(unit) for unit in UNITS.values()},
           originals_deleted=0, heldout_used=False, next_root_automatic=False))
    Parent.publish(f'Publish T792 seed {SEED[1]} branch final evidence receipts', PATHS)


if __name__ == '__main__':
    mode = ENTRY_MODE.removeprefix(mode_prefix()) if mode_prefix() else ENTRY_MODE
    if mode == 'check':
        logic = R.load_logic()
        inputs = locked_inputs()
        _, _, _, parent, commands = prepare(logic, inputs)
        reset = Path(setup_contract(logic, inputs)['tasks'][P.TASK]['job']['exact_snapshot'])
        assert reset.is_absolute() and reset.is_file()
        print({key: commands[key].tolist() for key in ('candidate_command', 'reference_command')},
              'max_record_fixture_bytes', sizing(logic, parent, commands), 'reset_path', reset)
    elif mode.removeprefix('repair-') in ('main', 'audit'):
        scientific(mode.removeprefix('repair-'))
    else:
        {'launch': start, 'launch-repair': start, 'supervise': supervise,
         'transport': transport}[mode.removeprefix('repair-')]()
