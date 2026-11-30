"""Register one T789 counterfactual and close it with independent audit and strong backup."""
from pathlib import Path
import fcntl
import json
import shutil
import subprocess
import sys
import time
import traceback

import qualification as P

sys.path.insert(0, str(P.HERE.parent / 't786_ppo_retention_baseline'))
import overnight as Night
Night.DOC = P.DOC
Night.OUT = P.OUT
Night.LIMIT = P.LIMIT

PATHS = [path.relative_to(P.ROOT) for path in (
    P.HERE, P.DOC, P.DESIGN)]
REGISTRY = P.NIGHT / 'REGISTERED_UNITS.json'
LEDGER = P.NIGHT / 'LEDGER.json'
NIGHT_AUTH = P.NIGHT / 'AUTHORIZATION.json'


def launch():
    with (P.DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Night.controls()
        assert not (P.DOC / 'AUTHORIZATION.json').exists() and not P.OUT.exists()
        assert P.read(P.NIGHT / 'QUEUE_SCIENCE_DONE.json')['state'] == 'FINITE_QUEUE_COMPLETE'
        locked_inputs = P.inputs()
        a = P.read(NIGHT_AUTH)
        assert a['max_runs'] == 39 and a['scientific_roots_max'] == 6
        registry = P.read(REGISTRY)
        Night.exited(registry['units'] + [P.SUPERVISOR, *P.UNITS.values()])
        total = Night.space(a)
        ledger = P.read(LEDGER)
        assert not any(r['id'] == 'T789' for r in ledger['roots'])
        amendment = dict(previous_native=39,new_native=44,previous_roots=6,new_roots=7,
                         experiment='T789',user_source=P.APPROVAL,
                         night_authorization_before_sha256=P.sha(NIGHT_AUTH.read_bytes()),
                         stage_deadlines={k:a[k] for k in ('learning_stop','native_stop','all_stop')})
        a['max_runs'] = 44
        a['scientific_roots_max'] = 7
        a['t789_amendment'] = amendment
        row = dict(id='T789', science_s=225, audit_s=30, transport_s=90,native_runs=5,
                   physics=116670, commands=9, own_bytes=P.LIMIT, optimizer=0, closed_form_per_role=0)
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
        assert time.time() + P.TOTAL < min(a['native_stop'], a['all_stop'] - 125)
        registry['units'].extend(P.UNITS.values())
        registry['owners'].update({u: 'native' if mode == 'main' else 'all' for mode, u in P.UNITS.items()})
        registry['queue_supervisor_units'].append(P.SUPERVISOR)
        P.save(P.DOC/'INPUTS.json',locked_inputs)
        auth = dict(id='T789',training_side_tasks=P.TASKS, diagnostic_only=True,
                    inputs_sha256=P.sha((P.DOC/'INPUTS.json').read_bytes()),
                    units=P.UNITS, own_bytes=P.LIMIT,
                    absolute_end=a['all_stop'], native_stop=a['native_stop'], optimizer=0,
                    epoch=time.time(), registered_runs_bytes=total,
                    user_source=P.APPROVAL)
        P.save(P.DOC / 'AUTHORIZATION.json', auth)
        Night.save(NIGHT_AUTH, a)
        Night.save(LEDGER, ledger)
        Night.save(REGISTRY, registry)
        sha = Night.publish('Register T789 training-side recovery qualification and quota amendment',
                            PATHS + [path.relative_to(P.ROOT) for path in (NIGHT_AUTH, LEDGER, REGISTRY)])
        P.save(P.DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=sha, lsremote_verified=True))
        runtime = a['all_stop'] - time.time() - 5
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
    allowed = {'main': '8 14-15', 'audit': '14-15', 'sync': '15'}[mode]
    mem = {'main': '6G', 'audit': '3G', 'sync': '512M'}[mode]
    actual = Night.start(P.UNITS[mode], end - time.time(), cpu, allowed, mem, args, mode,
                         {'STAGE_NIGHT_ACTION_STOP': end})
    Night.wait(P.UNITS[mode], actual, end, mode)


def transport():
    import transport as transport_adapter
    transport_adapter.C.DOC = P.DOC
    transport_adapter.C.OUT = P.OUT
    transport_adapter.C.IDENTIFIER = 't789'
    transport_adapter.C.exited = Night.exited
    transport_adapter.main()


def supervise():
    a = P.read(P.DOC / 'AUTHORIZATION.json')
    assert P.SUPERVISOR in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    head = subprocess.check_output(['git','rev-parse','HEAD'],cwd=P.ROOT,text=True).strip()
    assert head == P.read(P.DOC/'SOURCE_REMOTE_RECEIPT.json')['commit']
    error = None
    try:
        while Night.Resources.snapshot()['overlap']:
            assert time.time() + P.TOTAL < a['native_stop'], 'Phase overlap persisted to native cutoff'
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
    lines = ['# T789 训练侧接管资格', '',
             '独立审计通过。' if error is None else '独立审计未完成。', '']
    if data:
        lines += ['| 起点 | T786 安全到达 | T501 接管安全到达 | 分叉决策 | 实际变更命令 |',
                  '|---|---|---|---:|---:|']
        for row in data['rows']:
            t = row['takeover']
            lines.append(f"| {row['id']} | {row['current']['safe']} | {t['safe'] if t else '缺测'} | "
                         f"{t['cutoff'] if t else '缺测'} | {t['changed'] if t else 0} |")
        lines += ['', f"精确复现确认 {data['confirmed']}。",
                  f"新增原生 {data['native']} 次，物理 {data['physics']} 步，命令 {data['commands']} 条。"]
    else:
        lines.append('闭环结果缺测，已保留可用记录与故障。')
    lines += ['', '本轮使用两个训练侧起点，零训练更新。']
    (P.DOC/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    Night.publish('Record T789 recovery qualification and independent audit', PATHS)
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
    Night.publish('Publish T789 evidence readback and final receipts', PATHS)


if __name__=='__main__':
    {'launch':launch,'supervise':supervise,'transport':transport}[sys.argv[1]]()
