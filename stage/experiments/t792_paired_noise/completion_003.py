"""Complete all four fixed-noise pairs under the approved T792 amendment."""
from pathlib import Path
import fcntl
import importlib.util
import json
import subprocess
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


def source_lock():
    folders = (P.HERE, P.HERE.parent / 't786_ppo_retention_baseline')
    paths = [p for folder in folders for p in folder.glob('*.py')]
    paths += [P.MANIFEST, P.DESIGN, P.ROOT / 'run_stage.sh']
    return {str(p.relative_to(P.ROOT)): P.sha(p.read_bytes()) for p in sorted(paths)}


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
        P.save(P.DOC / 'ACTUAL_ACTION_AUTHORIZATION.json', dict(
            current_auth, absolute_end=current_auth['outer_stop'],
            native_stop=current_auth['outer_stop']))

    R.await_stable = wait_and_open_work_clock
    R.supervise()


if __name__ == '__main__':
    {'launch': launch, 'supervise': supervise, 'main': lambda: R.scientific('main'),
     'audit': lambda: R.scientific('audit'), 'transport': R.transport}[sys.argv[1]]()
