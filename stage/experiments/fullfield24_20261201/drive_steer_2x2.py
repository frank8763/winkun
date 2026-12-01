"""Three new deterministic suffix branches for the sector2 drive/steer panel."""
from pathlib import Path
import fcntl
import os
import signal
import subprocess
import sys
import time
import traceback

import panel as field
import low_speed_drive as prior

P, parent = field.P, field.parent
ENTRY = Path(__file__).resolve()
PLAN = field.NIGHT / 'DRIVE_STEER_2X2_PLAN.md'
DOC = field.NIGHT / 'drive_steer_2x2'
OUT = P.RUNS / 't502_sector2_drive_steer_2x2'
TASK = prior.TASK
FIRST, CAP = prior.FIRST, prior.CAP
ORIGINAL = prior.ORIGINAL
RAW_SHA, POLICY, WEIGHTS = prior.RAW_SHA, prior.POLICY, prior.WEIGHTS
PREFIX_SHA = prior.PREFIX_SHA
PRIOR_OUT = prior.OUT
PRIOR_RECORD = prior.RECORD
PRIOR_SHA = 'f506c80e395947fa414d6bee2f85dcef46e82dbf3fbc699bf41505f27673eb78'
SLOT = 1536 * 1024
OWN = 5 * 2**20
ADMISSION = 10721479884 + 56 * 2**20
LIMITS = dict(main=300, audit=35, sync=90)
UNITS = {m: f'stage-t502-sector2-drive-steer-{m}.service' for m in LIMITS}
SUP = 'stage-t502-sector2-drive-steer-supervisor.service'
NEW_BRANCHES = ('first_hold_auto', 'continuous_replay5', 'first_hold_replay5')
BRANCH_PATHS = {name: OUT / f'{name}.npz' for name in NEW_BRANCHES}
parent.OUT = field.panel.OUT = OUT
parent.DOC = DOC
field.panel.OWN = OWN
field.panel.ADMISSION = ADMISSION
read, save, sha = field.read, field.save, parent.Night.sha
PATHS = [p.relative_to(field.ROOT) for p in (ENTRY, PLAN, DOC)]


def source_lock():
    files = [ENTRY, PLAN, Path(prior.__file__), Path(field.__file__),
             Path(field.base.__file__), Path(field.panel.__file__),
             field.DOC / 'RESULTS.json', ORIGINAL, PRIOR_RECORD,
             prior.DOC / 'RESULTS.json', prior.DOC / 'EVIDENCE_REMOTE_RECEIPT.json',
             parent.Night.HERE / 'stage1130_driver.py',
             parent.Night.HERE / 'stage1130_support.py']
    result = {str(p.relative_to(field.ROOT)): sha(p) for p in files}
    return {**field.source(), **result}


def inputs():
    assert sha(PLAN) == 'fbe8393b195076a882e76cdaad6447835d783905b434aa2470f93e99a88fb0b4'
    job = prior.inputs()
    result = read(prior.DOC / 'RESULTS.json')
    assert result['audit_pass']
    assert result['result'] == read(PRIOR_OUT / 'audit.json') == read(PRIOR_OUT / 'main.json')
    old = result['result']
    assert old['policy'] == POLICY and old['collision'] and not old['safe']
    assert sha(PRIOR_RECORD) == old['branch_sha256'] == PRIOR_SHA
    assert read(prior.DOC / 'EVIDENCE_REMOTE_RECEIPT.json')['state'] == 'FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED'
    return job


def branch_config(name):
    assert name in NEW_BRANCHES
    return dict(name=name, continuous=name.startswith('continuous'), replay5=name.endswith('replay5'))


def collect(logic, q, job, original, name, end):
    np, torch = logic.np, logic.L.torch
    cfg = branch_config(name)
    worker = logic.Native.worker
    worker['module'].ACTIVE = dict(worker['original'], circle_shift_x_m=job['source_job']['circle_shift_x_m'])
    native = worker['native']
    original_step = native.step_checked
    q.reset_noise()
    session = fork_integration = None
    submitted_rows, counts, maxima = [], [], []
    sent = charged = 0
    applied = expected = None
    max_xy = next_check = 0.0

    def guard(physical=False):
        nonlocal next_check
        assert time.time() < end - 1.5
        if time.monotonic() >= next_check:
            field.check_cpu(8)
            next_check = time.monotonic() + .4

    def charge():
        nonlocal charged, max_xy
        charged += 1
        assert charged <= CAP
        max_xy = max(max_xy, float(abs(session.env.data.qpos[:2]).max()))

    def observed(env, command):
        nonlocal sent, applied
        if sent == 0:
            applied = command.copy()
            assert logic.same(applied, expected)
        else:
            assert command.tobytes() == applied.tobytes()
        sent += 1
        return original_step(env, command)

    def capture(error=None):
        return logic.recording.capture(session, task=TASK, seed=[-1, -1], policy=POLICY,
                                       max_abs_xy=maxima, error=error)

    def persist(path, error=None):
        data = capture(error)
        data.update(branch_name=np.asarray(name), drive_mode=np.asarray('continuous' if cfg['continuous'] else 'first_hold'),
                    steer_mode=np.asarray('replay5' if cfg['replay5'] else 'auto'),
                    branch_applied=np.asarray(submitted_rows, dtype='f4').reshape(-1, 2),
                    branch_applied_count=np.asarray(counts, dtype='u1'),
                    fork_integration=np.asarray(fork_integration if fork_integration is not None else [], dtype='f8'))
        logic.recording.persist(path, field.panel.store_record(logic, data), SLOT)
        return data

    try:
        native.step_checked = observed
        session = worker['owner'].Session(field.job(job), native, worker['create'], worker['wrapper'],
                                          guard, charge, q)
        assert logic.same(session.initial, original['initial'])
        while not session.done():
            i = len(session.rows)
            if i <= FIRST:
                assert logic.same(session.packet(), original['states'][i])
                assert logic.same(session.hidden[0, 0].numpy(), original['hidden_before'][i])
            if i == FIRST:
                prior.prefix_gate(logic, capture(), original)
                assert session.steps == charged == FIRST * 100
                fork_integration = worker['owner'].E.N.K.R.integration(session.env).copy()
                assert logic.same(fork_integration[1:3], original['poses'][FIRST, :2])
                assert P.sha(fork_integration.tobytes()) == read(PRIOR_OUT / 'PREFIX_PASS.json')['integration']
                save(OUT / f'{name}_PREFIX_PASS.json', dict(physics=charged, holds_sha256=PREFIX_SHA,
                     integration=P.sha(fork_integration.tobytes()), epoch=time.time()))
            if i < FIRST:
                expected = original['actions'][i]
                forced = None
            else:
                with torch.no_grad():
                    x = q.normalized(torch.from_numpy(session.packet()[None]))
                    enc, _ = q.core(q.encoder(x)[None], session.hidden)
                    proposed = q.location(enc[0], x)[0].clamp(-1, 1).float().numpy()
                forced = proposed.copy()
                if cfg['continuous'] or i == FIRST:
                    forced[0] = 1.0
                if cfg['replay5'] and i < FIRST + 5:
                    forced[1] = original['actions'][i, 1]
                expected = forced
                if i == FIRST:
                    assert logic.same(proposed, original['actions'][FIRST]) and proposed[0] != 1
            sent, applied = 0, None
            max_xy = float(abs(session.env.data.qpos[:2]).max())
            row, digest = session.step(forced=forced, owner=int(i == FIRST or (i > FIRST and
                                       (cfg['continuous'] or (cfg['replay5'] and i < FIRST + 5)))))
            submitted_rows.append(applied)
            counts.append(sent)
            maxima.append(max_xy)
            assert sent == row[2] and logic.same(applied, row[1])
            if i < FIRST:
                assert logic.same(digest, original['hold_sha256'][i])
            else:
                assert logic.same(proposed, q.tape[-1]['raw_actions'].clip(-1, 1).astype('f4'))
        data = persist(BRANCH_PATHS[name])
        logic.recording.check_capture(data)
        assert int(data['steps_charged']) == charged
    except BaseException as exc:
        save(OUT / f'{name}_failure.json', dict(physics=charged, error=traceback.format_exc()))
        if session is not None and not BRANCH_PATHS[name].exists():
            persist(OUT / f'{name}_partial.npz', exc)
        raise
    finally:
        native.step_checked = original_step
        if session is not None:
            session.close()


def inspect(logic, q, original, name):
    np = logic.np
    path = BRANCH_PATHS[name]
    a = prior.restore(logic, path)
    prior.prefix_gate(logic, a, original)
    logic.recording.check_capture(a)
    assert a['task'].item() == TASK and a['policy'].item() == POLICY
    assert a['record_origin'].item() == 'LIVE_NATIVE' and logic.record_audit.REQUIRED <= a.keys()
    assert a['seed'].tolist() == [-1, -1]
    n = len(a['states'])
    assert FIRST < n <= 838
    assert logic.same(a['states'][1:], a['next_states'][:-1])
    assert logic.same(a['states'][1:, 117:119], a['actions'][:-1])
    assert logic.same(a['poses'][1:], a['next_poses'][:-1])
    assert logic.same(a['raw_actions'], a['locations'])
    assert not a['stochastic'].any() and not a['innovations'].any()
    assert a['branch_name'].item() == name
    cfg = branch_config(name)
    assert a['drive_mode'].item() == ('continuous' if cfg['continuous'] else 'first_hold')
    assert a['steer_mode'].item() == ('replay5' if cfg['replay5'] else 'auto')
    proposal = a['raw_actions'].clip(-1, 1).astype('f4')
    expected = proposal.copy()
    if cfg['continuous']:
        expected[FIRST:, 0] = 1.
    else:
        expected[FIRST, 0] = 1.
    replay_count = min(5, n - FIRST) if cfg['replay5'] else 0
    if replay_count:
        expected[FIRST:FIRST + replay_count, 1] = original['actions'][FIRST:FIRST + replay_count, 1]
    override = n - FIRST if cfg['continuous'] else max(1, replay_count)
    assert np.flatnonzero(a['ownership']).tolist() == list(range(FIRST, FIRST + override))
    assert logic.same(proposal[FIRST], original['actions'][FIRST]) and proposal[FIRST, 0] != 1
    assert P.sha(a['fork_integration'].tobytes()) == read(PRIOR_OUT / 'PREFIX_PASS.json')['integration']
    assert logic.same(a['fork_integration'][1:3], a['poses'][FIRST, :2])
    gate = read(OUT / f'{name}_PREFIX_PASS.json')
    assert gate['physics'] == FIRST * 100 and gate['holds_sha256'] == PREFIX_SHA
    assert gate['integration'] == P.sha(a['fork_integration'].tobytes())
    assert logic.same(expected, a['actions'])
    assert logic.same(expected, a['branch_applied'])
    assert logic.same(a['branch_applied_count'], a['native_counts'])
    logic.record_audit.causal(dict(a, actions=proposal), q, logic.L.torch, autonomous=True)
    terminal = logic.record_audit.read_json(a['terminal_json'])
    physics = int(a['native_counts'].sum())
    assert physics == int(a['steps_charged']) == terminal['physics_steps'] <= CAP
    assert not a['end_flags'][:-1].any() and a['end_flags'][-1].sum() == 1
    collision, goal, timeout = map(bool, a['end_flags'][-1])
    assert [collision, goal, timeout] == [terminal['collision'], terminal['success'], terminal['timeout']]
    assert not terminal['administrative_censor'] and (not timeout or physics == CAP)
    assert (a['native_counts'][:-1] == 100).all() and 0 < int(a['native_counts'][-1]) <= 100
    assert logic.same(a['final'][1:3], a['next_poses'][-1, :2])
    assert abs(a['final'][0] - a['initial'][0] - .002 * physics) < 1e-9
    endpoints = np.maximum(abs(a['poses'][:, :2]).max(1), abs(a['next_poses'][:, :2]).max(1))
    assert np.all(a['max_abs_xy'] >= endpoints)
    peak = float(a['max_abs_xy'].max())
    dist = np.linalg.norm(a['next_poses'][:, :2] - a['goal'], axis=1)
    complete = min(50, (physics - FIRST * 100) // 100)
    assert abs(dist[-1] - terminal['remaining_m']) < 1e-12
    assert not goal or dist[-1] <= .2 + 1e-12
    contacts = sorted({value for hit in terminal['terminal_contacts']
                       for value in (hit['geom1'], hit['geom2'])
                       if value and value.startswith('real_')})
    return dict(name=name, drive_mode='continuous' if cfg['continuous'] else 'first_hold',
                steer_mode='replay5' if cfg['replay5'] else 'auto', policy=POLICY,
                physics=physics, decisions=n, suffix_physics=physics - FIRST * 100,
                changed_drive=int(np.count_nonzero(expected[FIRST:, 0] != proposal[FIRST:, 0])),
                replayed_steer_holds=replay_count, contacts=contacts,
                steer_changes=int(np.count_nonzero(expected[:, 1] != proposal[:, 1])), first_proposed=proposal[FIRST].tolist(),
                first_executed=expected[FIRST].tolist(), goal=goal, timeout=timeout,
                collision=collision, boundary=peak > 7.5,
                safe=goal and not (collision or timeout or peak > 7.5),
                remaining_m=float(dist[-1]), min_endpoint_m=float(dist.min()), peak_abs_xy=peak,
                original_remaining_m=float(np.linalg.norm(original['last_pose'][:2] - original['goal'])),
                window_s=complete * .2, ten_seconds_complete=complete == 50,
                branch_window=prior.comparison(np, a, complete),
                original_window=prior.comparison(np, original, complete), raw_sha256=sha(path))


def baseline_result(logic, q, original):
    result = prior.inspect(logic, q, original)
    assert result == read(prior.DOC / 'RESULTS.json')['result']
    data = prior.restore(logic, PRIOR_RECORD)
    terminal = logic.record_audit.read_json(data['terminal_json'])
    contacts = sorted({value for hit in terminal['terminal_contacts']
                       for value in (hit['geom1'], hit['geom2'])
                       if value and value.startswith('real_')})
    return dict(result, name='continuous_auto', contacts=contacts, reused=True)


def preflight():
    """Perform the zero-physics contract and resource check before registration."""
    DOC.mkdir(exist_ok=True)
    isolation = field.stable()
    job = inputs()
    logic = field.base.R.load_logic()
    field.pin_all(14)
    q = prior.actor(logic)
    original = prior.restore(logic, ORIGINAL)
    spec = read(field.PANEL)
    assert field.panel.read_episode(logic,q,ORIGINAL,TASK,field.job(job),
                  record_slot=field.slot(spec,job),boundary_limit=7.5)['timeout']
    assert baseline_result(logic,q,original)['collision']
    assert P.sha(original['hold_sha256'][:FIRST].tobytes()) == PREFIX_SHA
    layout = logic.load(ORIGINAL)
    np = logic.np
    layout.update(branch_name=np.asarray(max(NEW_BRANCHES,key=len)),drive_mode=np.asarray('first_hold'),
                  steer_mode=np.asarray('replay5'),branch_applied=np.zeros((838,2),'f4'),
                  branch_applied_count=np.zeros(838,'u1'),fork_integration=np.zeros(203,'f8'),
                  terminal_json=np.zeros(logic.recording.JSON_MAX,'u1'))
    record_bytes = len(logic.recording.encode(layout))
    assert record_bytes < SLOT and 3*SLOT < OWN
    first = original['actions'][FIRST].tolist()
    expected = {
        name: [1.0, first[1]] for name in NEW_BRANCHES
    }
    save(DOC / 'PREFLIGHT.json', dict(state='PASS', physics=0, optimizer=0,
         task=TASK, policy=POLICY, checkpoint=WEIGHTS, initial=job['initial'],
         prefix_physics=FIRST * 100, prefix_sha256=PREFIX_SHA,
         first_proposal=first, first_expected=expected,
         branch_order=list(NEW_BRANCHES), isolation=isolation, max_record_bytes=record_bytes,
         record_slot=SLOT, source_lock=source_lock(),
         storage=field.panel.storage()))


def scientific(mode):
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    with (P.RUNS / '.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        logic = field.base.R.load_logic()
        field.pin_all(14)
        job = inputs()
        q = prior.actor(logic)
        original = prior.restore(logic, ORIGINAL)
        if mode == 'main':
            assert not OUT.exists()
            field.panel.storage()
            OUT.mkdir()
            logic.C.OUT, logic.C.DOC = OUT, field.ZERO
            logic.Native.start(0, end)
            try:
                field.pin_all(8)
                save(OUT / 'worker.json', dict(pid=os.getpid(), cpu=8, policy=POLICY,
                     startticks=Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]))
                with logic.L.torch.no_grad():
                    assert field.panel.collect(logic, q, TASK, field.job(job), 0, end, cancel=True,
                                               check_resources=lambda: field.check_cpu(8)) == 'ZERO_STEP_PASS'
                save(OUT / 'reset.json', dict(task=TASK, physics=0, policy=POLICY, branches=list(NEW_BRANCHES)))
                for name in NEW_BRANCHES:
                    save(OUT / 'progress.json', dict(started=name, epoch=time.time()))
                    with logic.L.torch.no_grad():
                        collect(logic, q, job, original, name, end)
            finally:
                assert logic.Native.close() == os.getpid()
        else:
            assert read(OUT / 'reset.json')['branches'] == list(NEW_BRANCHES)
        rows = [inspect(logic, q, original, name) for name in NEW_BRANCHES]
        result = dict(baseline=baseline_result(logic, q, original), new=rows, commands=6, optimizer=0,
                      prefix_physics=FIRST * 100, total_new_physics=sum(r['physics'] for r in rows),
                      all_new_records=len(rows))
        assert result['total_new_physics'] <= 3 * CAP and time.time() < end
        assert all(r['first_executed'] == result['baseline']['first_executed'] for r in rows)
        if mode == 'audit':
            assert result == read(OUT / 'main.json')
        save(OUT / f'{mode}.json', result)


def action(mode):
    parent.exited(UNITS.values())
    parent.Resources.require_available()
    end = time.time() + LIMITS[mode]
    assert end < (field.NATIVE_STOP if mode == 'main' else field.ALL_STOP)
    cpu, allowed, memory = {'main': ('14', '8 14 15', '4G'), 'audit': ('14', '14 15', '3G'),
                            'sync': ('15', '15', '512M')}[mode]
    if mode == 'sync':
        save(DOC / 'evidence_sync' / 'AUTHORIZATION.json', dict(unit=UNITS[mode], transport_stop=end))
    env = dict(STAGE_NIGHT_ACTION_STOP=end, MESA_SHADER_CACHE_DISABLE='true',
               OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, OMP_NUM_THREADS=1)
    binary = '/usr/bin/python3' if mode == 'sync' else str(field.ROOT / 'run_stage.sh')
    launch = parent.start(UNITS[mode], end - time.time(), cpu, allowed, memory,
                          [binary, str(ENTRY), mode], mode, env)
    parent.wait(UNITS[mode], launch, end, mode)


def register():
    DOC.mkdir(exist_ok=True)
    with (DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (DOC / 'AUTHORIZATION.json').exists() and not OUT.exists()
        parent.exited([SUP, *UNITS.values()])
        assert not subprocess.check_output(['systemctl', '--user', 'list-units', '--state=active,activating',
                                            '--no-legend', '--plain', 'stage-*.service'], text=True).strip()
        pre = read(DOC / 'PREFLIGHT.json')
        assert pre['state'] == 'PASS' and pre['physics'] == 0 and pre['optimizer'] == 0
        assert pre['source_lock'] == source_lock()
        job = inputs()
        space = field.panel.storage()
        save(DOC / 'AUTHORIZATION.json', dict(task=TASK, units=UNITS, supervisor=SUP, limits_seconds=LIMITS,
             initial=job['initial'], source_episode_sha256=RAW_SHA, policy=POLICY, checkpoint=WEIGHTS,
             native_stop=field.NATIVE_STOP, all_stop=field.ALL_STOP, native_runs=3, physics=251298,
             commands=6, optimizer=0, prefix_physics=FIRST * 100, branches=list(NEW_BRANCHES),
             admission_extra_mib=56, own_bytes=OWN, hard_bytes=field.panel.HARD,
             admission_bytes=ADMISSION, storage=space, cpu_only=True, exclude_heldout=True,
             approval='继续；同意按三次对照启动。'))
        save(DOC / 'SOURCE_LOCK.json', source_lock())
        head = parent.publish('Register sector2 drive-steer 2x2 causal panel', PATHS)
        save(DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=head, lsremote_verified=True))
        assert time.time() + sum(LIMITS.values()) + 240 < field.NATIVE_STOP
        parent.start(SUP, field.ALL_STOP - time.time(), '15', '15', '384M',
                     ['/usr/bin/python3', str(ENTRY), 'supervise'], 'supervisor')


def supervise():
    assert SUP in Path('/proc/self/cgroup').read_text()
    error = sync_error = None
    try:
        while time.time() + sum(LIMITS.values()) + 240 < field.NATIVE_STOP:
            try:
                isolation = field.stable()
                break
            except RuntimeError:
                time.sleep(3)
        else:
            raise TimeoutError('No isolated window before cutoff')
        save(DOC / 'PRE_WINDOW_ISOLATION.json', isolation)
        action('main')
        action('audit')
        assert (OUT / 'audit.json').exists()
    except Exception:
        error = traceback.format_exc()
    parent.exited(UNITS.values())
    result = read(OUT / 'audit.json') if error is None else None
    save(DOC / 'RESULTS.json', dict(audit_pass=result is not None, result=result, error=error))
    if OUT.is_dir():
        try:
            parent.publish('Record sector2 drive-steer causal panel before backup', PATHS)
            field.panel.storage()
            action('sync')
            save(DOC / 'EVIDENCE_REMOTE_RECEIPT.json', parent.validate_backup())
        except Exception:
            sync_error = traceback.format_exc()
    parent.exited(UNITS.values())
    save(DOC / 'CLOSURE.json', dict(audit_pass=result is not None, error=error,
         backup_error=sync_error, backup_complete=(DOC / 'EVIDENCE_REMOTE_RECEIPT.json').exists(),
         originals_deleted=0, units={u: parent.show(u) for u in UNITS.values()}))
    parent.publish('Publish sector2 drive-steer causal panel and receipts', PATHS)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'preflight':
        preflight()
    elif mode == 'register':
        register()
    else:
        assert source_lock() == read(DOC / 'SOURCE_LOCK.json')
        if mode == 'supervise':
            supervise()
        else:
            assert UNITS[mode] in Path('/proc/self/cgroup').read_text()
            parent.Resources.require_available()
            if mode == 'sync':
                import transport
                transport.C.DOC, transport.C.OUT, transport.C.IDENTIFIER = DOC, OUT, 't502-sector2-drive-steer-2x2-dec01'
                transport.C.exited = lambda units: (parent.Resources.require_available(), parent.exited(units))
                transport.main()
            else:
                signal.signal(signal.SIGTERM, field.base.runner.fail_on_signal)
                try:
                    scientific(mode)
                except BaseException:
                    if OUT.exists():
                        save(OUT / f'{mode}_failure.json', dict(traceback=traceback.format_exc()))
                    raise
