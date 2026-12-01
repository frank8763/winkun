"""Compare two frozen head swaps and evaluate only the preselected winner."""
import fcntl
import io
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

import autonomous_margin_panel as panel


P, R, Parent, E = panel.P, panel.R, panel.Parent, panel.E
PRIOR_DOC, PRIOR_OUT = panel.DOC, panel.OUT
DOC = panel.BASE / 'hold06_head_swap'
OUT = P.RUNS / 't792_hold06_head_swap'
HOLD = 'hold_task6_06'
FOLLOW = tuple(task for task in panel.TASKS if task != HOLD)
ARMS = ('D', 'S')
PREFIX = 'stage-day-t792-hold06-head'
UNITS = {mode: f'{PREFIX}-{mode}.service' for mode in ('main', 'audit', 'sync')}
SUPERVISOR = f'{PREFIX}-supervisor.service'
ENTRY = Path(__file__).resolve()
ADMISSION = 10721479884 + 18 * 2**20
OWN = 3712 * 1024
LIMITS = dict(main=155, audit=30, sync=50)
STOP_LIMITS = dict(audit=25, sync=45)
POST_LIMITS_BY_NATIVE = {}
PATHS = [path.relative_to(P.ROOT) for path in (ENTRY, Path(panel.__file__), DOC)]
panel.P.DOC = Parent.DOC = DOC
panel.OUT = Parent.OUT = OUT
panel.OWN, panel.ADMISSION = OWN, ADMISSION


def checked(path, sha):
    return P.checked(dict(path=str(path.relative_to(P.ROOT)), sha256=sha))


def prior():
    report = P.read(PRIOR_DOC / 'RESULTS.json')
    final = P.read(PRIOR_DOC / 'POST_FINALIZER_CHECK.json')
    assert report['independent_audit'] and final['backup_complete']
    assert report['result']['candidate_policy_sha256'] == panel.EXPECTED
    assert P.read(PRIOR_DOC / 'EVIDENCE_REMOTE_RECEIPT.json')['state'] == (
        'FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED')
    baseline = P.read(E.INITIAL_DOC / 'isolated_resume/AUDIT_RECONCILIATION.json')
    assert baseline['state'] == 'PASS_AFTER_SERIALIZATION_RECONCILIATION'
    assert panel.prior_panel()[1]['task'] == HOLD
    assert panel.prior_panel()[1]['safe'] and report['result']['panel'][1]['collision']
    return report['result'], baseline['result']


def actors_and_receipt(logic):
    L, torch = logic.L, logic.L.torch
    old, baseline = prior()
    alignment = P.read(PRIOR_DOC / 'HOLD06_COMMAND_ALIGNMENT.json')
    assert alignment['task'] == HOLD and alignment['self_history_actions_bitwise']
    sources = alignment['source_sha256']
    base_out = P.RUNS / 't792_two_arm_replay_resumed'
    assert sources['w_checkpoint'] == baseline['checkpoints']['W']['file_sha256']
    weighted = torch.load(checked(base_out / 'after_W.pt', sources['w_checkpoint']),
                          map_location='cpu', weights_only=False)
    assert L.M.digest(weighted) == baseline['checkpoints']['W']['state_sha256']
    direct = torch.load(checked(PRIOR_OUT / 'candidate.pt', sources['candidate_checkpoint']),
                        map_location='cpu', weights_only=True)
    w, c = L.make_actor(), L.make_actor()
    L.set_adapters(w, weighted['adapters'])
    L.set_adapters(c, direct['adapters'])
    assert w.phash() == weighted['policy_hash']
    assert c.phash() == direct['policy'] == panel.EXPECTED
    fixed = L.M.L.fixed_hash(w)
    assert fixed == L.M.L.fixed_hash(c)

    actors, snapshots = {}, {}
    for name, prefix in (('D', 'drive_adapter.'), ('S', 'steer_adapter.')):
        state = {key: weighted['adapters'][key] if key.startswith(prefix) else val
                 for key, val in direct['adapters'].items()}
        actor = actors[name] = L.make_actor()
        L.set_adapters(actor, state)
        assert L.M.L.fixed_hash(actor) == fixed and not any(p.requires_grad for p in actor.parameters())
        assert actor.phash() not in (w.phash(), c.phash())
        payload = dict(policy=actor.phash(), adapters=L.adapters(actor))
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        assert buffer.tell() <= 128*1024
        snapshots[name] = payload
    assert actors['D'].phash() != actors['S'].phash()

    observed = {}
    for name, path, source, owner in (
        ('success', base_out / 'episode_09.npz', baseline['panels']['W'][1], 'W'),
        ('failure', PRIOR_OUT / 'episode_01.npz', old['panel'][1], 'candidate'),
    ):
        assert source['task'] == HOLD and sources[name] == source['raw_sha256']
        record = logic.load(checked(path, sources[name]))
        states = record['states']
        noise = torch.zeros((len(states), 2), dtype=torch.float64)
        commands = {key: panel.margin.projection.single_row_commands(logic, actor, states, noise).numpy()
                    for key, actor in dict(W=w, candidate=c, **actors).items()}
        assert logic.same(commands[owner], record['actions'])
        counts = {}
        for arm, dim in (('D', 0), ('S', 1)):
            assert logic.same(commands[arm][:, dim], commands['W'][:, dim])
            assert logic.same(commands[arm][:, 1-dim], commands['candidate'][:, 1-dim])
            counts[arm] = int((commands[arm][:, dim] != commands['candidate'][:, dim]).sum())
            assert counts[arm] > 0
        observed[name] = dict(decisions=len(states), changed_restored_channel=counts)
    evidence = dict(policy_sha256={name: actor.phash() for name, actor in actors.items()},
                    input_sha256=sources, channel_checks=observed, **panel.capacity(logic))
    return actors, snapshots, evidence


def confirm_threads(narrow=False):
    """Inspect only this Stage process and Phase resource metadata."""
    snapshot = Parent.Resources.require_available()
    current = []
    for entry in Path('/proc/self/task').iterdir():
        tid = int(entry.name)
        try:
            mask = os.sched_getaffinity(tid)
            if mask - {8, 14} and narrow:
                os.sched_setaffinity(tid, mask & {8, 14} or {8})
                mask = os.sched_getaffinity(tid)
            assert mask and not mask - {8, 14}, (tid, mask)
            current.append(dict(tid=tid, cpus=sorted(mask)))
        except ProcessLookupError:
            continue
    return dict(threads=current, phase_processes=len(snapshot['phase_process_metadata_only']))


def evaluate(logic, actors, jobs, end, main):
    preflights = []
    started = end - LIMITS['main']

    def episode(index, arm, task):
        actor, job = actors[arm], jobs['tasks'][task]['job']
        if main:
            assert panel.collect(logic, actor, task, job, index, end, cancel=True,
                                 check_resources=confirm_threads) == 'ZERO_STEP_PASS'
            preflights.append(dict(arm=arm, task=task, zero_steps=True))
            confirm_threads()
            panel.collect(logic, actor, task, job, index, end, check_resources=confirm_threads)
        path = OUT / f'episode_{index:02d}.npz'
        result = panel.read_episode(logic, actor, path, task, job)
        return dict(result, arm=arm, policy_sha256=actor.phash())

    hold = {arm: episode(i, arm, HOLD) for i, arm in enumerate(ARMS)}
    if main:
        assert time.time() - started < 65, 'Two-contrast work window'
    winner = next((name for name in ARMS if hold[name]['safe']), None)
    tail = [episode(i, winner, task) for i, task in enumerate(FOLLOW, start=2)] if winner else []
    if main:
        P.save(OUT / 'RESET_PREFLIGHT.json', preflights)
    expected = [{'arm': arm, 'task': HOLD, 'zero_steps': True} for arm in ARMS]
    expected.extend({'arm': winner, 'task': task, 'zero_steps': True} for task in FOLLOW if winner)
    assert P.read(OUT / 'RESET_PREFLIGHT.json') == expected
    native = len(hold) + len(tail)
    assert len(list(OUT.glob('episode_*.npz'))) == native
    physics = sum(row['physics'] for row in (*hold.values(), *tail))
    assert native in (2, 5) and physics <= (139396 if winner else 46668)
    old_safe = 1 + int(tail[0]['safe']) if winner else None
    new_safe = sum(row['safe'] for row in tail[1:]) if winner else None
    return dict(hold=hold, selected=winner, followup=tail, old_safe=old_safe, new_safe=new_safe,
                pass_gate=old_safe == new_safe == 2, native=native, physics=physics,
                commands=2+2*native, optimizer=0, heldout_used=False)


def fail_on_signal(signum, frame):
    raise TimeoutError(f'Fixed Stage action stop ({signum})')


def scientific(mode):
    assert UNITS[mode] in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    assert P.read(DOC / 'SOURCE_LOCK.json') == panel.source_lock()
    signal.signal(signal.SIGTERM, fail_on_signal)
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    logic = R.load_logic()
    actors, snapshots, evidence = actors_and_receipt(logic)
    assert evidence == P.read(DOC / 'OFFLINE_PREFLIGHT.json')['candidates']
    jobs = panel.contract()
    assert jobs == P.read(DOC / 'INPUT_CONTRACT.json')
    with (P.RUNS / '.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == 'main':
            main_panel(logic, actors, snapshots, jobs, end)
        else:
            for name, expected in snapshots.items():
                saved = logic.L.torch.load(OUT / f'{name}.pt', map_location='cpu', weights_only=True)
                assert logic.L.M.digest(saved) == logic.L.M.digest(expected)
            result = evaluate(logic, actors, jobs, end, False)
            assert result == P.read(OUT / 'main.json')
            P.save(OUT / 'audit.json', result)


def main_panel(logic, actors, snapshots, jobs, end):
    panel.storage()
    OUT.mkdir()
    for name, payload in snapshots.items():
        checkpoint = OUT / f'{name}.pt'
        logic.L.torch.save(payload, checkpoint)
        assert checkpoint.stat().st_size <= 128*1024
    logic.C.OUT, logic.C.DOC = OUT, DOC
    try:
        logic.Native.start(0, end)
        try:
            assert os.sched_getaffinity(0) == {8}
            P.save(OUT / 'NATIVE_AFFINITY.json', confirm_threads(narrow=True))
            result = evaluate(logic, actors, jobs, end, True)
        finally:
            assert logic.Native.close() == os.getpid()
        P.save(OUT / 'main.json', result)
        panel.storage()
    except BaseException:
        (OUT / 'main_failure.txt').write_text(traceback.format_exc())
        raise


def action(mode, outer_stop, limits):
    Parent.exited(UNITS.values())
    Parent.Resources.require_available()
    end = time.time() + limits[mode]
    assert end < outer_stop
    if mode == 'sync':
        P.save(DOC / 'evidence_sync/AUTHORIZATION.json', dict(transport_stop=end, unit=UNITS[mode]))
        command = ['/usr/bin/python3', str(ENTRY), 'transport']
    else:
        command = [str(P.ROOT / 'run_stage.sh'), str(ENTRY), mode]
    cpu, allowed, memory = {'main': ('14', '8 14', '6G'), 'audit': ('14', '14', '3G'),
                            'sync': ('15', '15', '512M')}[mode]
    launch = Parent.start(UNITS[mode], end-time.time(), cpu, allowed, memory, command, mode,
                          {'STAGE_NIGHT_ACTION_STOP': end, 'MESA_SHADER_CACHE_DISABLE': 'true'})
    while Parent.show(UNITS[mode])['MainPID'] != '0':
        if Parent.Resources.snapshot()['overlap']:
            R.signal(UNITS[mode], launch['InvocationID'], 'TERM')
            Parent.wait(UNITS[mode], launch, min(end, time.time()+4), mode)
            raise RuntimeError('Phase and Stage physical CPU overlap')
        if time.time() > end + 3:
            break
        time.sleep(.5)
    Parent.wait(UNITS[mode], launch, end, mode)


def supervise():
    assert SUPERVISOR in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    end = P.read(DOC / 'AUTHORIZATION.json')['outer_stop']
    result, error, audited, backup_error = None, None, False, None
    limits = LIMITS
    try:
        action('main', end, limits)
        result = P.read(OUT / 'main.json')
        if result['native'] == 2:
            limits = STOP_LIMITS
        limits = POST_LIMITS_BY_NATIVE.get(result['native'], limits)
        action('audit', end, limits)
        audited = result == P.read(OUT / 'audit.json')
        assert audited
    except Exception:
        error = traceback.format_exc()
    Parent.exited(UNITS.values())
    P.save(DOC / 'RESULTS.json', dict(result=result, independent_audit=audited, error=error))
    try:
        if OUT.exists():
            Parent.publish(f'Record {OUT.name} outcomes before backup', PATHS)
            panel.storage()
            action('sync', end, limits)
            P.save(DOC / 'EVIDENCE_REMOTE_RECEIPT.json', Parent.validate_backup())
    except Exception:
        backup_error = traceback.format_exc()
    Parent.exited(UNITS.values())
    P.save(DOC / 'POST_FINALIZER_CHECK.json', dict(independent_audit=audited,
           backup_complete=(DOC / 'EVIDENCE_REMOTE_RECEIPT.json').is_file(),
           backup_error=backup_error, units={unit: Parent.show(unit) for unit in UNITS.values()},
           originals_deleted=0, heldout_used=False))
    Parent.publish(f'Publish {OUT.name} audit and backup receipts', PATHS)


def transport():
    import transport as adapter
    adapter.C.DOC, adapter.C.OUT = DOC, OUT
    adapter.C.IDENTIFIER = OUT.name.replace('_', '-')
    adapter.C.exited = Parent.exited
    adapter.main()


def preflight():
    Parent.Resources.require_available()
    logic = R.load_logic()
    _, _, evidence = actors_and_receipt(logic)
    assert os.sched_getaffinity(0) == {14}
    panel.contract()
    Parent.Resources.require_available()
    P.save(DOC / 'OFFLINE_PREFLIGHT.json', dict(candidates=evidence, storage=panel.storage(),
                                               native=0, physics=0))


def launch():
    with (DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (DOC / 'AUTHORIZATION.json').exists() and not OUT.exists()
        listed = subprocess.check_output(['systemctl', '--user', 'list-units', 'stage-day-t792-*',
                                          '--all', '--no-legend', '--plain'], text=True)
        Parent.exited([line.split()[0] for line in listed.splitlines() if line.split()]
                      + [SUPERVISOR, *UNITS.values()])
        checked_evidence = P.read(DOC / 'OFFLINE_PREFLIGHT.json')['candidates']
        assert checked_evidence['worst_record_bytes'] <= checked_evidence['slot']
        assert set(checked_evidence['policy_sha256']) == set(ARMS)
        started = time.monotonic()
        while True:
            snapshot = Parent.Resources.require_available()
            if time.monotonic() - started >= 30:
                break
            time.sleep(.5)
        P.save(DOC / 'PRE_WINDOW_ISOLATION.json', dict(seconds=time.monotonic()-started, **snapshot))
        auth = dict(outer_stop=time.time()+310, native=5, physics=139396, commands=12,
                    science_s=155, audit_s=30, transport_s=50, own_bytes=OWN,
                    hard_bytes=panel.HARD, admission_bytes=ADMISSION, authorized_increase=18*2**20,
                    first_phase=dict(native=2, physics=46668, commands=6, science_s=65,
                                     audit_s=25, transport_s=45),
                    candidate_policy_sha256=checked_evidence['policy_sha256'],
                    units=UNITS, supervisor=SUPERVISOR, dev_task6_00_excluded=True,
                    user_source='同意本轮准入+18 MiB。先跑D和S，都失败就停，都成功选D。',
                    storage=panel.storage())
        P.save(DOC / 'AUTHORIZATION.json', auth)
        P.save(DOC / 'REGISTERED_UNITS.json', dict(units=UNITS, supervisor=SUPERVISOR))
        P.save(DOC / 'INPUT_CONTRACT.json', panel.contract())
        P.save(DOC / 'SOURCE_LOCK.json', panel.source_lock())
        head = Parent.publish('Register the two fixed T792 hold06 autonomous comparisons', PATHS)
        P.save(DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=head, lsremote_verified=True))
        assert time.time() + sum(LIMITS.values()) + 20 < auth['outer_stop']
        Parent.Resources.require_available()
        Parent.start(SUPERVISOR, auth['outer_stop']-time.time(), '15', '15', '384M',
                     ['/usr/bin/python3', str(ENTRY), 'supervise'], 'supervisor')


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode in ('main', 'audit'):
        scientific(mode)
    else:
        {'preflight': preflight, 'launch': launch, 'supervise': supervise, 'transport': transport}[mode]()
