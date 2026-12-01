"""Explicitly authorized engineering recovery of T792; identical scientific loop."""
from pathlib import Path
import fcntl
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

import contract as P
import budget_clock as B

BASE_DOC = P.DOC
BASE_OUT = P.OUT
P.DOC = BASE_DOC / 'recovery_001'
P.OUT = P.RUNS / 't792_paired_noise_recovery_001'
P.UNITS = {m: f'stage-day-t792-recovery-{m}.service' for m in ('main', 'audit', 'sync')}
P.SUPERVISOR = 'stage-day-t792-recovery-supervisor.service'
sys.path.insert(0, str(P.HERE.parent / 't786_ppo_retention_baseline'))
import overnight as Parent
Parent.DOC, Parent.OUT, Parent.LIMIT = P.DOC, P.OUT, P.LIMIT
PATHS = [P.HERE.relative_to(P.ROOT), P.DOC.relative_to(P.ROOT)]
WAIT = 900
LIMITS = dict(main=120., audit=20., sync=45.)
TOTAL_WORK = 200.
STABLE = 30.
ENTRY = Path(__file__)


def locked_sources():
    folders = (P.HERE, P.HERE.parent / 't786_ppo_retention_baseline')
    paths = [p for folder in folders for p in folder.glob('*.py')] + [P.MANIFEST, P.DESIGN]
    return {str(p.relative_to(P.ROOT)): P.sha(p.read_bytes()) for p in sorted(paths)}


def space(auth):
    prior = Parent.Night.used(BASE_OUT)
    own = Parent.Night.used(P.OUT) if P.OUT.exists() else 0
    total = Parent.Night.used(P.RUNS)
    assert prior + own <= P.LIMIT
    assert total - own + P.LIMIT - prior + 128 * 2**20 < auth['admission_bytes']
    assert total - own + P.LIMIT - prior < auth['hard_bytes']
    assert shutil.disk_usage(P.ROOT).free > 40 * 2**30


def launch():
    P.DOC.mkdir(exist_ok=True)
    with (P.DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (P.DOC / 'AUTHORIZATION.json').exists() and not P.OUT.exists()
        original = P.read(BASE_DOC / 'AUTHORIZATION.json')
        closure = P.read(BASE_DOC / 'ADMINISTRATIVE_PREFLIGHT_CLOSURE.json')
        assert closure['completed_new_episodes'] == 0 and closure['first_physics_step_reached'] is False
        old_units = list(original['units'].values()) + ['stage-day-t792-supervisor.service']
        Parent.exited(old_units + list(P.UNITS.values()) + [P.SUPERVISOR])
        P.inputs()
        space(original)
        now = time.time()
        auth = dict(original, state='EXPLICIT_ENGINEERING_RECOVERY', units=P.UNITS,
                    epoch=now, outer_stop=now + WAIT + TOTAL_WORK,
                    latest_admission=now + WAIT, action_seconds=TOTAL_WORK,
                    limits=LIMITS, resource_stable_s=STABLE, wait_max_s=WAIT,
                    own_bytes=P.LIMIT - Parent.Night.used(BASE_OUT),
                    user_source='先把资源隔离稳定下来，别让等待耗掉预检时间。沿用原4次对照和预算，确认能完整收尾再启动；不碰 dev_task6_00，审计和备份后告诉我结果。',
                    science_prior_upper_s=60., science_recovery_max_s=135.,
                    audit_recovery_max_s=20., transport_prior_upper_s=9.217867851257324,
                    transport_recovery_max_s=45.,
                    budget_interpretation='Original 195 science /20 audit /60 transport is shared across attempts. Prior science conservatively 60s; recovery main120s+finalization15s=135s. Prior transport9.218s+new45s<60s. Resource wait excluded from work budgets but bounded by fixed outer_stop. Native/physics shared, not replenished.',
                    no_new_scientific_root=True, native_total_max=5, physics_total_max=116670,
                    bookkeeping_commands_prior=3, bookkeeping_commands_this_max=8,
                    bookkeeping_cumulative_max=11, global_command_cap_unchanged=120)
        P.save(P.DOC / 'AUTHORIZATION.json', auth)
        P.save(P.DOC / 'SOURCE_LOCK.json', locked_sources())
        ledger = P.read(BASE_DOC / 'LEDGER.json')
        assert ledger['cumulative']['commands_reserved'] == 114
        ledger['cumulative']['commands_reserved'] += 3
        ledger['current_root']['commands'] = 11
        next(r for r in ledger['cumulative']['roots'] if r['id'] == 'T792')['commands'] = 11
        assert ledger['cumulative']['commands_reserved'] <= ledger['caps']['max_commands'] == 120
        P.save(P.DOC / 'LEDGER.json', dict(ledger, new_native_reservations=0,
               new_physics_reservations=0, new_scientific_roots=0,
               science_audit_transport_reservations_unchanged=True,
               bookkeeping_explanation='Original failed attempt used3 reset/start/close commands; authorized recovery keeps its <=8 command envelope. Existing global120 cap remains unchanged.'))
        P.save(P.DOC / 'REGISTERED_UNITS.json', dict(units=P.UNITS, supervisor=P.SUPERVISOR,
               old_night_registry_unchanged=True))
        source = Parent.publish('Recover T792 with stable admission and paused work clocks', PATHS)
        P.save(P.DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=source, lsremote_verified=True))
        actual = Parent.start(P.SUPERVISOR, auth['outer_stop'] - time.time(), '15', '15', '384M',
                              ['/usr/bin/python3', str(P.HERE / 'recover.py'), 'supervise'], 'supervisor')
        print(json.dumps(actual, indent=2))


def signal(unit, identity, name):
    row = Parent.show(unit)
    if row['MainPID'] != '0':
        assert row['InvocationID'] == identity
        subprocess.run(['systemctl', '--user', 'kill', '--kill-whom=all', '--signal=' + name, unit], check=True)


def await_stable(auth):
    clear = None
    while time.time() < auth['latest_admission']:
        snap = Parent.Resources.snapshot()
        clear = None if snap['overlap'] else time.monotonic() if clear is None else clear
        stable = 0. if clear is None else time.monotonic() - clear
        Parent.save(P.DOC / 'ADMISSION_STATUS.json', dict(epoch=time.time(), resources=snap,
                    state='WAITING_STABLE_ISOLATION', stable_seconds=stable, required=STABLE,
                    work_clock_started=False, model_loaded=False, physics=0))
        if stable >= STABLE:
            space(auth)
            return
        time.sleep(1)
    raise TimeoutError('No stable physically separate CPU admission within fixed wait')


def phase(mode, auth, entry_prefix=''):
    Parent.exited(P.UNITS.values())
    clock_path = P.DOC / f'{mode}_clock.json'
    state = dict(started=None, paused_at=None, paused_total=0., limit=LIMITS[mode])
    Parent.save(clock_path, state)
    if mode == 'sync':
        Parent.Resources.require_available()
        # Transport has its own fixed 45s window and already follows a stable
        # pre-admission check; it never borrows the 20s independent-audit slice.
        end = min(time.time() + LIMITS[mode], auth['outer_stop'])
        Parent.save(P.DOC / 'evidence_sync/AUTHORIZATION.json', dict(transport_stop=end, unit=P.UNITS[mode]))
        args = ['/usr/bin/python3', str(ENTRY), entry_prefix + 'transport']
    else:
        args = [str(P.ROOT / 'run_stage.sh'), str(ENTRY), entry_prefix + mode]
        end = auth['outer_stop']
    actual = Parent.start(P.UNITS[mode], end - time.time(), '15' if mode == 'sync' else '14',
                          '8 14-15' if mode == 'main' else '14-15' if mode == 'audit' else '15',
                          '6G' if mode == 'main' else '3G' if mode == 'audit' else '512M',
                          args, mode, {'STAGE_NIGHT_ACTION_STOP': end})
    if mode == 'sync':
        state = dict(state, started=time.monotonic())
        Parent.save(clock_path, state)
    clear, suspended = None, False
    events = []
    while True:
        row = Parent.show(P.UNITS[mode])
        if row['MainPID'] == '0':
            break
        assert row['InvocationID'] == actual['InvocationID']
        now = time.monotonic()
        snap = Parent.Resources.snapshot()
        if snap['overlap']:
            clear = None
            if not suspended:
                state = B.pause(state, now)
                Parent.save(clock_path, state)
                signal(P.UNITS[mode], actual['InvocationID'], 'STOP')
                suspended = True
                events.append(dict(event='STOP', mono=now, snapshot=snap))
        else:
            clear = now if clear is None else clear
            if suspended and now - clear >= 5:
                state = B.resume(state, now)
                Parent.save(clock_path, state)
                signal(P.UNITS[mode], actual['InvocationID'], 'CONT')
                suspended = False
                events.append(dict(event='CONT', mono=now))
        ready = (P.DOC / f'{mode}_import_ready.json').exists()
        if mode != 'sync' and ready and state['started'] is None and not suspended:
            if clear is not None and now - clear >= STABLE:
                state = dict(state, started=now, paused_total=0., paused_at=None)
                Parent.save(clock_path, state)
                events.append(dict(event='WORK_CLOCK_START', mono=now, ready=True, stable_seconds=now-clear))
        Parent.save(P.DOC / f'{mode}_resource_events.json', events)
        over_work = state['started'] is not None and B.elapsed(state, now) >= LIMITS[mode]
        if time.time() >= end or over_work:
            if suspended:
                signal(P.UNITS[mode], actual['InvocationID'], 'CONT')
            subprocess.run(['systemctl', '--user', 'stop', P.UNITS[mode]], check=True)
            break
        time.sleep(.5)
    Parent.save(P.DOC / f'{mode}_work_cost.json', dict(active_seconds=B.elapsed(state,time.monotonic()),
                resource_paused_s=state['paused_total'], limit=LIMITS[mode], imports_before_clock=True))
    Parent.wait(P.UNITS[mode], actual, end, mode)


def load_logic():
    # Import cost and all resource waiting happen before preflight starts.
    # Other historical directories also contain run.py. Resolve this exact
    # frozen source by path rather than Python's mutable historical sys.path.
    spec = importlib.util.spec_from_file_location('t792_frozen_scientific_loop', P.HERE / 'run.py')
    Logic = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Logic)
    return Logic


def scientific(mode, *, seed_zero=None):
    Logic = load_logic()
    auth = P.read(P.DOC / 'AUTHORIZATION.json')
    assert P.UNITS[mode] in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    P.save(P.DOC / f'{mode}_import_ready.json', dict(epoch=time.time(), pid=os.getpid(),
           models_loaded=False, physics=0))
    clock_path = P.DOC / f'{mode}_clock.json'
    while P.read(clock_path)['started'] is None:
        assert time.time() < auth['outer_stop']
        time.sleep(.05)
    clock = B.WorkClock(clock_path, auth['outer_stop'])
    Logic.time = Logic.Native.time = clock
    def forbidden(*args, **kwargs):
        raise RuntimeError('Frozen T792 recovery forbids learning')
    Logic.L.torch.Tensor.backward = Logic.L.torch.autograd.grad = Logic.L.torch.optim.Adam.step = forbidden
    with (P.RUNS / '.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == 'main':
            P.OUT.mkdir()
        P.save(P.OUT / f'{mode}_start.json', dict(epoch=time.time(), pid=os.getpid(), active_limit=LIMITS[mode]))
        try:
            end = (150. if mode == 'main' else 20.) if seed_zero is None else LIMITS[mode]
            Logic.run(mode, end, seed_zero=seed_zero,
                      preflight_end=30. if seed_zero is not None else None)
        except BaseException:
            (P.OUT / f'{mode}_failure.txt').write_text(traceback.format_exc())
            raise


def transport():
    import transport as Adapter
    Adapter.C.DOC, Adapter.C.OUT = P.DOC, P.OUT
    Adapter.C.IDENTIFIER = 't792-recovery001'
    Adapter.C.exited = Parent.exited
    Adapter.main()


def supervise():
    auth = P.read(P.DOC / 'AUTHORIZATION.json')
    assert P.SUPERVISOR in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    assert P.read(P.DOC / 'SOURCE_LOCK.json') == locked_sources()
    error = None
    try:
        await_stable(auth)
        phase('main', auth)
        assert P.read(P.OUT / 'PREFLIGHT.json')['state'] == 'PASS'
        phase('audit', auth)
        assert P.read(P.OUT / 'main.json') == P.read(P.OUT / 'audit.json')
    except Exception:
        error = traceback.format_exc()
    Parent.exited(P.UNITS.values())
    result = P.read(P.OUT / 'main.json') if (P.OUT / 'main.json').exists() else None
    P.save(P.DOC / 'RESULTS.json', dict(state='VERIFIED' if error is None else 'PARTIAL_OR_NOT_ADMITTED',
           result=result, independent_audit=error is None, error=error,
           science_unchanged=True, heldout_used=False, prior_attempt_preserved=True))
    lines = ['# T792 工程恢复后的固定噪声对照', '', '独立审计通过。' if error is None else '独立科学审计未完成。', '']
    if result:
        lines += ['| 种子尾号 | T501原档 | T786当前安全到达 | 碰撞 | 超时 |', '|---|---|---|---|---|']
        for r in result['paired']:
            v = r['current']
            lines.append(f"| {r['seed'][-1]} | {r['old_terminal']} | {v['safe']} | {v['collision']} | {v['timeout']} |")
        lines += ['', f"丢失{result['lost']}，获得{result['gained']}，首失例复现{result['confirmed_first_loss']}。",
                  f"原生{result['native']}，物理{result['physics']}，命令{result['commands']}；0训练。"]
    lines += ['', 'dev_task6_00未触碰；按旧成败选入的四个扰动仅作局部配对诊断，不估计总体成功率，不作算法创新结论。',
              '原失败和成本保留。资源等待不占30秒预检；总等待有固定900秒外层上限。无自动下一轮。']
    (P.DOC / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    Parent.publish('Record T792 recovery outcomes and independent audit', PATHS)
    backed = False
    try:
        if P.OUT.exists():
            space(auth)
            phase('sync', auth)
            P.save(P.DOC / 'EVIDENCE_REMOTE_RECEIPT.json', Parent.validate_backup())
            backed = True
    except Exception:
        P.save(P.DOC / 'BACKUP_FAILURE.json', dict(error=traceback.format_exc(), originals_deleted=0))
    Parent.exited(P.UNITS.values())
    P.save(P.DOC / 'POST_FINALIZER_CHECK.json', dict(audit_pass=error is None, backup_complete=backed,
           actual_units={u:Parent.show(u) for u in P.UNITS.values()}, originals_deleted=0,
           heldout_used=False, new_scientific_root=False, next_root_automatic=False))
    Parent.publish('Publish T792 recovery evidence readback and final receipts', PATHS)


if __name__ == '__main__':
    {'launch':launch, 'supervise':supervise, 'main':lambda:scientific('main'),
     'audit':lambda:scientific('audit'), 'transport':transport}[sys.argv[1]]()
