"""Register one T787 evaluation and close it with independent audit and strong backup."""
from pathlib import Path
import fcntl
import json
import shutil
import subprocess
import sys
import time
import traceback

import panel as P

sys.path.insert(0, str(P.HERE.parent / 't786_ppo_retention_baseline'))
import overnight as Night
Night.DOC = P.DOC
Night.OUT = P.OUT
Night.LIMIT = P.LIMIT

PATHS = [path.relative_to(P.ROOT) for path in (
    P.HERE, P.DOC, P.PANEL, P.DESIGN / 'OLD_RETENTION_PROTOCOL.md')]
REGISTRY = P.NIGHT / 'REGISTERED_UNITS.json'
LEDGER = P.NIGHT / 'LEDGER.json'
RESUMED_SUPERVISOR = 'stage-night-t787-admission-resume.service'


def launch():
    with (P.DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Night.controls()
        assert not (P.DOC / 'AUTHORIZATION.json').exists() and not P.OUT.exists()
        assert P.read(P.NIGHT / 'QUEUE_SCIENCE_DONE.json')['state'] == 'FINITE_QUEUE_COMPLETE'
        assert P.load()['limits']['optimizer'] == 0
        a = P.read(P.NIGHT / 'AUTHORIZATION.json')
        registry = P.read(REGISTRY)
        Night.exited(registry['units'] + [P.SUPERVISOR, *P.UNITS.values()])
        total = Night.space(a)
        ledger = P.read(LEDGER)
        assert not any(r['id'] == 'T787' for r in ledger['roots'])
        row = dict(id='T787', science_s=285, audit_s=30, transport_s=90, native_runs=9,
                   physics=324227, commands=21, own_bytes=P.LIMIT, optimizer=0, closed_form_per_role=0)
        for reserved, key, cap in (
            ('science_reserved_s', 'science_s', 'new_science_reserve_s'),
            ('audit_reserved_s', 'audit_s', 'new_audit_reserve_s'),
            ('transport_reserved_s', 'transport_s', 'new_transport_reserve_s'),
            ('native_runs_reserved', 'native_runs', 'max_runs'),
            ('physics_reserved', 'physics', 'max_physics'),
            ('commands_reserved', 'commands', 'max_commands'),
        ):
            ledger[reserved] += row[key]
            assert ledger[reserved] <= a[cap]
        ledger['roots'].append(row)
        assert sum(r['id'] != 'NIGHT_PREPARATION' for r in ledger['roots']) <= a['scientific_roots_max']
        assert time.time() + 405 < min(a['native_stop'], a['all_stop'] - 100)
        registry['units'].extend(P.UNITS.values())
        registry['owners'].update({u: 'native' if mode == 'main' else 'all' for mode, u in P.UNITS.items()})
        registry['queue_supervisor_units'].append(P.SUPERVISOR)
        auth = dict(id='T787', panel_sha256=P.PANEL_SHA, units=P.UNITS, own_bytes=P.LIMIT,
                    absolute_end=a['all_stop'], native_stop=a['native_stop'], optimizer=0,
                    epoch=time.time(), registered_runs_bytes=total,
                    user_source='按这个方案开始。先核对8个起点的初态和T501档案，再跑闭环。有丢失就只复现清单里第一个，审计和备份读回后告诉我旧任务丢了几个。')
        P.save(P.DOC / 'AUTHORIZATION.json', auth)
        Night.save(LEDGER, ledger)
        Night.save(REGISTRY, registry)
        sha = Night.publish('Register sealed T787 old-task closed-loop evaluation',
                            PATHS + [path.relative_to(P.ROOT) for path in (LEDGER, REGISTRY)])
        P.save(P.DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=sha, lsremote_verified=True))
        runtime = min(405 - (time.time() - auth['epoch']), a['all_stop'] - time.time() - 5)
        actual = Night.start(P.SUPERVISOR, runtime, '15', '15', '384M',
                             ['/usr/bin/python3', str(P.HERE / 'control.py'), 'supervise'], 'supervisor')
        print(json.dumps(actual, indent=2))


def phase(mode, hard_stop):
    Night.controls()
    assert not (P.DOC / f'ACTUAL_{mode.upper()}_LAUNCH.json').exists()
    Night.exited(P.UNITS.values())
    end = time.time() + P.SECONDS[mode]
    assert end < hard_stop
    if mode == 'sync':
        Night.save(P.DOC / 'evidence_sync/AUTHORIZATION.json',
                   dict(transport_stop=end, unit=P.UNITS['sync']))
        args = ['/usr/bin/python3', str(P.HERE / 'control.py'), 'transport']
    else:
        args = [str(P.ROOT / 'run_stage.sh'), str(P.HERE / 'run.py'), mode]
    cpu = '15' if mode == 'sync' else '14'
    allowed = {'main': '8-9 14-15', 'audit': '14-15', 'sync': '15'}[mode]
    mem = {'main': '6G', 'audit': '3G', 'sync': '512M'}[mode]
    actual = Night.start(P.UNITS[mode], end - time.time(), cpu, allowed, mem, args, mode,
                         {'STAGE_NIGHT_ACTION_STOP': end})
    Night.wait(P.UNITS[mode], actual, end, mode)


def transport():
    import transport as transport_adapter
    transport_adapter.C.DOC = P.DOC
    transport_adapter.C.OUT = P.OUT
    transport_adapter.C.IDENTIFIER = 't787'
    transport_adapter.C.exited = Night.exited
    transport_adapter.main()


def supervise():
    a = P.read(P.DOC / 'AUTHORIZATION.json')
    resumed = (P.DOC / 'ADMISSION_RESUME.json').exists()
    supervisor = RESUMED_SUPERVISOR if resumed else P.SUPERVISOR
    assert supervisor in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=P.ROOT, text=True).strip()
    source = 'RESUME_SOURCE_REMOTE_RECEIPT.json' if resumed else 'SOURCE_REMOTE_RECEIPT.json'
    assert head == P.read(P.DOC / source)['commit']
    error = None
    try:
        while Night.Resources.snapshot()['overlap']:
            assert time.time() + 405 < a['native_stop'], 'Phase overlap persisted to native cutoff'
            time.sleep(5)
        phase('main', a['native_stop'])
        assert P.read(P.OUT / 'PREFLIGHT.json')['state'] == 'PASS'
        phase('audit', a['absolute_end'])
        assert P.read(P.OUT / 'main.json') == P.read(P.OUT / 'audit.json')
    except Exception:
        error = traceback.format_exc()
    Night.exited(P.UNITS.values())
    result_file = P.OUT / 'main.json'
    data = P.read(result_file) if result_file.exists() else None
    preflight = P.OUT / 'PREFLIGHT.json'
    P.save(P.DOC / 'RESULTS.json', dict(state='VERIFIED' if error is None else 'MISSING_OR_PARTIAL',
            error=error, preflight=P.read(preflight) if preflight.exists() else None,
            independent_audit=error is None, results=data, scientific_source_commit=head))
    if data:
        result_text = (
            f"封存的八条旧任务通过 {data['old_safe']}/8。历史压力组 {data['pressure_safe']}/2，"
            f"六类覆盖组 {data['coverage_safe']}/6。\n\n"
            f"丢失 ID 为 {data['loss_ids']}。首个精确复现确认的 ID 为 {data['confirmed_first_loss']}。"
            f"\n\n原生 {data['native']} 次，物理 {data['physics']} 步，计费命令 {data['commands']} 条，零优化器更新。\n"
        )
    else:
        result_text = '闭环结果缺测，已保留可用证据。\n'
    (P.DOC / 'RESULTS.md').write_text('# T787 旧任务闭环验收\n\n'
                                  + ('独立审计通过。\n\n' if error is None else '独立审计未完成。\n\n')
                                  + result_text)
    Night.publish('Record T787 old-task results and independent audit', PATHS)
    backed_up = False
    try:
        if P.OUT.is_dir():
            assert Night.Night.used(P.OUT) <= P.LIMIT and shutil.disk_usage(P.ROOT).free > 40 * 2**30
            phase('sync', a['absolute_end'])
            P.save(P.DOC / 'EVIDENCE_REMOTE_RECEIPT.json', Night.validate_backup())
            backed_up = True
    except Exception:
        P.save(P.DOC / 'BACKUP_FAILURE.json', dict(error=traceback.format_exc(), originals_deleted=0))
    Night.exited(P.UNITS.values())
    P.save(P.DOC / 'POST_FINALIZER_CHECK.json',
           dict(audit_pass=error is None, backup_complete=backed_up,
                units={unit: Night.show(unit) for unit in P.UNITS.values()}))
    Night.publish('Publish T787 evidence readback and final receipts', PATHS)


def resume_admission():
    with (P.DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Night.controls()
        Night.exited([P.SUPERVISOR, RESUMED_SUPERVISOR, *P.UNITS.values()])
        assert not (P.DOC / 'ADMISSION_RESUME.json').exists()
        assert not (P.DOC / 'ACTUAL_MAIN_LAUNCH.json').exists() and not P.OUT.exists()
        original = P.read(P.DOC / 'RESULTS.json')
        assert original['results'] is None and original['preflight'] is None
        assert 'Stage admission waits for physically separate CPU resources' in original['error']
        a = P.read(P.DOC / 'AUTHORIZATION.json')
        assert time.time() + 405 < a['native_stop']
        retained = P.DOC / 'initial_resource_deferral'
        retained.mkdir()
        for filename in ('RESULTS.json', 'RESULTS.md', 'POST_FINALIZER_CHECK.json'):
            (P.DOC / filename).rename(retained / filename)
        registry = P.read(REGISTRY)
        registry['queue_supervisor_units'].append(RESUMED_SUPERVISOR)
        Night.save(REGISTRY, registry)
        P.save(P.DOC / 'ADMISSION_RESUME.json', dict(epoch=time.time(), original_physics=0,
              original_reset_calls=0, original_candidate_launches=0, science_and_transport_uncharged=True,
              source_failure='Phase overlap deferred the initial supervisor before any action',
              supervisor=RESUMED_SUPERVISOR, native_stop=a['native_stop'],
              no_additional_science_slots=True))
        head = Night.publish('Wait for Stage physical-core isolation before first T787 evaluation',
                             PATHS + [REGISTRY.relative_to(P.ROOT)])
        P.save(P.DOC / 'RESUME_SOURCE_REMOTE_RECEIPT.json', dict(commit=head, lsremote_verified=True))
        runtime = a['absolute_end'] - time.time() - 5
        actual = Night.start(RESUMED_SUPERVISOR, runtime, '15', '15', '384M',
                            ['/usr/bin/python3', str(P.HERE / 'control.py'), 'supervise'], 'admission_resume')
        print(json.dumps(actual, indent=2))


if __name__ == '__main__':
    {'launch': launch, 'resume': resume_admission, 'supervise': supervise,
     'transport': transport}[sys.argv[1]]()
