"""Complete all four fixed-noise pairs under the approved T792 amendment."""
from pathlib import Path
import fcntl
import importlib.util
import json
import shutil
import sys
import time

import contract as P

BASE_DOC = P.DOC
spec = importlib.util.spec_from_file_location('t792_recovery_engine', P.HERE / 'recover.py')
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)

P.DOC = BASE_DOC / 'completion_003'
P.OUT = P.RUNS / 't792_paired_noise_completion_003'
P.UNITS = {m: f'stage-day-t792-completion-{m}.service' for m in ('main', 'audit', 'sync')}
P.SUPERVISOR = 'stage-day-t792-completion-supervisor.service'
R.Parent.DOC = P.DOC
R.Parent.OUT = P.OUT
R.ENTRY = Path(__file__)
R.LIMITS = dict(main=110.0, audit=20.0, sync=30.0)
P.SECONDS = dict(main=150, audit=20, sync=30)
R.PATHS = [P.HERE.relative_to(P.ROOT), P.DOC.relative_to(P.ROOT)]
WAIT = 900
ORIGINAL_SUPERVISOR = P.SUPERVISOR
ORIGINAL_DOC = P.DOC
PRIOR_PARTIALS = {
    0: P.RUNS / 't792_paired_noise_recovery_001/partial_00.npz',
    1: P.RUNS / 't792_paired_noise_continuation_002/partial_01.npz',
}


def source_lock():
    folders = (P.HERE, P.HERE.parent / 't786_ppo_retention_baseline')
    paths = [p for folder in folders for p in folder.glob('*.py')]
    paths += [P.MANIFEST, P.DESIGN, P.ROOT / 'run_stage.sh']
    paths += [R.Parent.Night.HERE / name for name in ('stage1130_resources.py', 'transport.py')]
    return {str(p.relative_to(P.ROOT)): P.sha(p.read_bytes()) for p in sorted(paths)}


def select_repair():
    P.DOC = ORIGINAL_DOC / 'startup_repair'
    P.SUPERVISOR = 'stage-day-t792-completion-repaired-supervisor.service'
    R.Parent.DOC = P.DOC
    R.PATHS = [P.HERE.relative_to(P.ROOT), ORIGINAL_DOC.relative_to(P.ROOT)]


def check_space(auth):
    own = R.Parent.Night.used(P.OUT)
    previous = sum(R.Parent.Night.used(path) for path in (
        R.BASE_OUT,
        *(p.parent for p in PRIOR_PARTIALS.values()),
        P.RUNS / 't792_paired_noise_partial_audit',
    ))
    assert previous + own <= P.LIMIT
    assert auth['own_bytes'] == P.LIMIT - previous
    total = R.Parent.Night.used(P.RUNS) - own + auth['own_bytes']
    assert total + 128 * 2**20 < auth['admission_bytes']
    assert total < auth['hard_bytes']
    assert shutil.disk_usage(P.ROOT).free > 40 * 2**30


def repair_launch():
    original = P.read(ORIGINAL_DOC / 'AUTHORIZATION.json')
    previous_launch = P.read(ORIGINAL_DOC / 'ACTUAL_SUPERVISOR_LAUNCH.json')
    original_result = R.Parent.show(ORIGINAL_SUPERVISOR)
    assert original_result['MainPID'] == '0' and original_result['Result'] == 'exit-code'
    assert "== locked_sources()" in (ORIGINAL_DOC / 'supervisor.log').read_text()
    select_repair()
    P.DOC.mkdir(exist_ok=True)
    with (ORIGINAL_DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        R.Parent.exited([ORIGINAL_SUPERVISOR, P.SUPERVISOR, *P.UNITS.values()])
        assert not (P.DOC / 'AUTHORIZATION.json').exists()
        assert not (ORIGINAL_DOC / 'ACTUAL_MAIN_LAUNCH.json').exists() and not P.OUT.exists()
        inputs = P.inputs()
        assert inputs['id'] == 'dev_task6_20' and inputs['job']['id'] == inputs['id']
        assert [row['seed'] for row in inputs['seeds']] == [[66920261120, i] for i in range(4)]
        old = P.read(BASE_DOC / 'partial_review/CLOSURE.json')
        assert (old['actual_native'], old['actual_physics'], old['actual_native_commands']) == (2, 38496, 11)
        prior_audit = P.read(BASE_DOC / 'partial_review/ACTUAL_AUDIT_EXIT.json')
        assert prior_audit['journal_lifetime_s'] <= 2
        ledger = P.read(ORIGINAL_DOC / 'LEDGER.json')
        assert ledger['current_root']['native_runs'] == 7
        assert ledger['current_root']['physics'] == 155166
        assert ledger['current_root']['commands'] == 19
        assert ledger['current_root']['science_s'] == 305 and ledger['current_root']['audit_s'] == 22
        previous = sum(R.Parent.Night.used(path) for path in (
            R.BASE_OUT,
            *(p.parent for p in PRIOR_PARTIALS.values()),
            P.RUNS / 't792_paired_noise_partial_audit',
        ))
        now = time.time()
        auth = dict(original, now=now, latest_admission=now + WAIT, outer_stop=now + WAIT + 275,
                    supervisor=P.SUPERVISOR, own_bytes=P.LIMIT - previous,
                    state='ENGINEERING_REPAIR_BEFORE_FIRST_NATIVE_LAUNCH',
                    approved_budget_reused=True, remaining_audit_s=20.,
                    previous_attempt_no_native_audit_or_transport=True,
                    prior_partials={str(i):dict(path=str(p.relative_to(P.ROOT)), sha256=P.sha(p.read_bytes()))
                                    for i,p in PRIOR_PARTIALS.items()})
        assert auth['own_bytes'] > 5 * P.SLOT
        check_space(auth)
        P.save(P.DOC / 'AUTHORIZATION.json', auth)
        P.save(P.DOC / 'SOURCE_LOCK.json', source_lock())
        P.save(P.DOC / 'ENGINEERING_STARTUP_RECEIPT.json', dict(
            previous_launch=previous_launch, previous_exit=original_result,
            previous_admission_deadlines_retained_in_original=True,
            reason='Registration and supervision computed different source manifests before any scientific child.',
            native=0, physics=0, audit=0, transport=0, amendments_added=0))
        P.save(P.DOC / 'REGISTERED_UNITS.json', dict(units=P.UNITS, supervisor=P.SUPERVISOR,
                                                    historical_supervisor=ORIGINAL_SUPERVISOR))
        P.save(P.DOC / 'SCHEDULE.json', dict(task=inputs['id'], seeds=[row['seed'] for row in inputs['seeds']],
               one_per_seed=True, conditional_replay='Only the first old-success loss after all four.',
               excluded='dev_task6_00', physics_new_bound=116670, physics_cumulative_bound=155166))
        log = (ORIGINAL_DOC / 'supervisor.log').relative_to(P.ROOT)
        R.Parent.subprocess.run(['git','add','-f','--',str(log)], cwd=P.ROOT, check=True)
        source = R.Parent.publish('Repair T792 source verification before first scientific launch', [*R.PATHS, log])
        P.save(P.DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=source, lsremote_verified=True))
        assert P.read(P.DOC / 'SOURCE_LOCK.json') == source_lock()
        actual = R.Parent.start(P.SUPERVISOR, auth['outer_stop'] - time.time(), '15', '15', '384M',
                               ['/usr/bin/python3', str(R.ENTRY), 'repair-supervise'], 'supervisor')
        print(json.dumps(actual, indent=2))


def transport():
    import transport as adapter
    adapter.C.DOC = P.DOC
    adapter.C.OUT = P.OUT
    adapter.C.IDENTIFIER = 't792-completion003'
    adapter.C.exited = R.Parent.exited
    adapter.main()


def launch():
    P.DOC.mkdir(parents=True, exist_ok=True)
    with (P.DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (P.DOC / 'AUTHORIZATION.json').exists() and not P.OUT.exists()
        assert not any((P.DOC.parent / name / 'ACTUAL_MAIN_LAUNCH.json').exists()
                       for name in ('completion_003',))
        P.inputs()
        night_path = R.Parent.NIGHT / 'AUTHORIZATION.json'
        ledger_path = R.Parent.NIGHT / 'LEDGER.json'
        registry_path = R.Parent.NIGHT / 'REGISTERED_UNITS.json'
        night = P.read(night_path)
        ledger = P.read(ledger_path)
        registry = P.read(registry_path)
        assert not any(row['id'] == 'T792' for row in ledger['roots'])
        assert night['max_runs'] == 48
        assert night['max_commands'] == 120
        R.Parent.exited(registry['units'] + [R.Parent.SUPERVISOR, *P.UNITS.values(), P.SUPERVISOR])
        R.Parent.Resources.require_available()
        total = R.Parent.Night.used(P.RUNS)
        hard = night['hard_bytes'] - 64 * 2**20
        admission = night['admission_bytes'] - 64 * 2**20 + 11 * 2**20
        assert total + P.LIMIT + 128 * 2**20 < admission
        assert total + P.LIMIT < hard
        assert __import__('shutil').disk_usage(P.ROOT).free > 40 * 2**30

        # Amend the existing T792 root with the approved cumulative allowance.
        before_sha = P.sha(night_path.read_bytes())
        night['max_runs'] = 55
        night['scientific_roots_max'] = 10
        night['max_physics'] = 2308032 + 38496
        night['max_commands'] = 125
        amendment = dict(experiment='T792_COMPLETION_003', previous_native=48, new_native=55,
                         previous_roots=9, new_roots=10,
                         previous_physics=2308032, new_physics=2346528,
                         previous_commands=120, new_commands=125,
                         previous_science=9140, new_science=9445,
                         previous_audit=2180, new_audit=2202,
                         user_source='按方案开始，同意增加2次原生、38,496物理步、5条命令、110秒科研和2秒审计，留足20秒独立审计。',
                         before_sha256=before_sha,
                         heldout_excluded='dev_task6_00')
        row = dict(id='T792', science_s=305, audit_s=22, transport_s=60,
                   native_runs=7, physics=155166, commands=19,
                   own_bytes=P.LIMIT, optimizer=0, closed_form_per_role=0)
        ledger['roots'].append(row)
        ledger['science_reserved_s'] += row['science_s']
        ledger['audit_reserved_s'] += row['audit_s']
        ledger['transport_reserved_s'] += row['transport_s']
        ledger['native_runs_reserved'] += row['native_runs']
        ledger['physics_reserved'] += row['physics']
        ledger['commands_reserved'] += row['commands']
        assert ledger['native_runs_reserved'] <= night['max_runs']
        assert ledger['physics_reserved'] <= night['max_physics']
        assert ledger['commands_reserved'] <= night['max_commands']
        assert ledger['science_reserved_s'] <= night['new_science_reserve_s']
        assert ledger['audit_reserved_s'] <= night['new_audit_reserve_s']
        auth = dict(id='T792_COMPLETION_003', state='AUTHORIZED_COMPLETE_FOUR_FIXED_NOISE_PAIRS',
                    epoch=time.time(), latest_admission=time.time() + WAIT,
                    outer_stop=time.time() + WAIT + 275, units=P.UNITS, supervisor=P.SUPERVISOR,
                    manifest_sha256=P.MANIFEST_SHA, own_bytes=P.LIMIT,
                    hard_bytes=hard, admission_bytes=admission, storage_addition_bytes=11 * 2**20,
                    max_native=5, cumulative_native=7, max_physics=116670,
                    cumulative_physics=155166, max_commands=8, cumulative_commands=19,
                    science_s=110, audit_s=20, transport_s=30, optimizer=0, backward=0,
                    user_source=amendment['user_source'], amendment=amendment,
                    old_deadlines_unchanged=True, heldout_excluded='dev_task6_00',
                    no_automatic_success_replay=True,
                    conditional_replay='Only if T501 SAFE_GOAL becomes T786 failure, replay earliest such seed once.')
        P.save(P.DOC / 'AUTHORIZATION.json', auth)
        P.save(P.DOC / 'SOURCE_LOCK.json', source_lock())
        P.save(P.DOC / 'LEDGER.json', dict(amendment=amendment, cumulative=ledger,
               shared_night_ledger_before_sha256=before_sha, current_root=dict(row),
               no_new_root=True))
        P.save(P.DOC / 'REGISTERED_UNITS.json', dict(units=P.UNITS, supervisor=P.SUPERVISOR,
               old_night_registry_unchanged=False, heldout_excluded='dev_task6_00'))
        source = R.Parent.publish('Register T792 complete four fixed-noise pairs with approved quota amendment', R.PATHS)
        P.save(P.DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=source, lsremote_verified=True))
        actual = R.Parent.start(P.SUPERVISOR, auth['outer_stop'] - time.time(), '15', '15', '384M',
                                ['/usr/bin/python3', str(R.ENTRY), 'supervise'], 'supervisor')
        print(json.dumps(actual, indent=2))


def supervise():
    auth = P.read(P.DOC / 'AUTHORIZATION.json')
    assert P.SUPERVISOR in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    assert P.read(P.DOC / 'SOURCE_LOCK.json') == source_lock()
    original_wait = R.await_stable

    def wait_and_open_work_clock(current_auth):
        original_wait(current_auth)
        assert current_auth['outer_stop'] - time.time() >= 245
        P.save(P.DOC / 'ACTUAL_ACTION_AUTHORIZATION.json', dict(
            current_auth, absolute_end=current_auth['outer_stop'],
            native_stop=current_auth['outer_stop']))

    R.await_stable = wait_and_open_work_clock
    R.locked_sources = source_lock
    if P.DOC != ORIGINAL_DOC:
        R.space = check_space
    R.supervise()


def repaired(mode):
    select_repair()
    if mode == 'supervise':
        supervise()
    elif mode == 'transport':
        transport()
    else:
        R.scientific(mode)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'repair-launch':
        repair_launch()
    elif mode == 'launch':
        launch()
    elif mode == 'supervise':
        supervise()
    elif (ORIGINAL_DOC / 'startup_repair/AUTHORIZATION.json').exists():
        repaired(mode.removeprefix('repair-'))
    else:
        {'main': lambda: R.scientific('main'), 'audit': lambda: R.scientific('audit'),
         'transport': transport}[mode]()
