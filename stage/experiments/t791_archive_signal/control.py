"""Register one T791 counterfactual and close it with independent audit and strong backup."""
from pathlib import Path
import fcntl
import json
import shutil
import subprocess
import sys
import time
import traceback

import archive_contract as P

sys.path.insert(0, str(P.HERE.parent / 't786_ppo_retention_baseline'))
import overnight as Night
Night.DOC = P.DOC
Night.OUT = P.OUT
Night.LIMIT = P.LIMIT

PATHS = [path.relative_to(P.ROOT) for path in (
    P.HERE, P.DOC, P.DESIGN, P.MANIFEST)]
REGISTRY = P.NIGHT / 'REGISTERED_UNITS.json'
LEDGER = P.NIGHT / 'LEDGER.json'
NIGHT_AUTH = P.NIGHT / 'AUTHORIZATION.json'


def launch():
    with (P.DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Night.controls()
        assert not (P.DOC / 'AUTHORIZATION.json').exists() and not P.OUT.exists()
        assert P.read(P.NIGHT / 'QUEUE_SCIENCE_DONE.json')['state'] == 'FINITE_QUEUE_COMPLETE'
        P.inputs()
        a = P.read(NIGHT_AUTH)
        assert a['max_runs'] == 48 and a['scientific_roots_max'] == 8
        registry = P.read(REGISTRY)
        Night.exited(registry['units'] + [P.SUPERVISOR, *P.UNITS.values()])
        total = Night.space(a)
        ledger = P.read(LEDGER)
        assert not any(r['id'] == 'T791' for r in ledger['roots'])
        amendment = dict(previous_native=48,new_native=48,previous_roots=8,new_roots=9,
                         experiment='T791',user_source=P.APPROVAL,
                         night_authorization_before_sha256=P.sha(NIGHT_AUTH.read_bytes()),
                         stage_deadlines={k:a[k] for k in ('learning_stop','native_stop','all_stop')})
        a['scientific_roots_max'] = 9
        a['t791_amendment'] = amendment
        row = dict(id='T791', science_s=50, audit_s=20, transport_s=60,native_runs=0,
                   physics=0, commands=0, own_bytes=P.LIMIT, optimizer=0, closed_form_per_role=0)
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
        assert time.time() + P.TOTAL < min(a['learning_stop'], a['all_stop'] - 85)
        registry['units'].extend(P.UNITS.values())
        registry['owners'].update({u: 'all' if mode == 'sync' else 'learning' for mode, u in P.UNITS.items()})
        registry['queue_supervisor_units'].append(P.SUPERVISOR)
        auth = dict(id='T791',training_side_tasks=P.TASKS, diagnostic_only=True,
                    manifest_sha256=P.MANIFEST_SHA,
                    units=P.UNITS, own_bytes=P.LIMIT,
                    absolute_end=a['all_stop'], learning_stop=a['learning_stop'], optimizer=0,
                    epoch=time.time(), registered_runs_bytes=total,
                    user_source=P.APPROVAL)
        P.save(P.DOC / 'AUTHORIZATION.json', auth)
        Night.save(NIGHT_AUTH, a)
        Night.save(LEDGER, ledger)
        Night.save(REGISTRY, registry)
        sha = Night.publish('Register T791 archive-only retention signal comparison and quota amendment',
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
        args = [str(P.ROOT / 'run_stage.sh'), str(P.HERE / 'compare.py'), mode]
    cpu = '15' if mode == 'sync' else '14'
    allowed = {'main': '14-15', 'audit': '14-15', 'sync': '15'}[mode]
    mem = {'main': '3G', 'audit': '3G', 'sync': '512M'}[mode]
    actual = Night.start(P.UNITS[mode], end - time.time(), cpu, allowed, mem, args, mode,
                         {'STAGE_NIGHT_ACTION_STOP': end})
    Night.wait(P.UNITS[mode], actual, end, mode)


def transport():
    import transport as transport_adapter
    transport_adapter.C.DOC = P.DOC
    transport_adapter.C.OUT = P.OUT
    transport_adapter.C.IDENTIFIER = 't791'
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
            assert time.time() + P.TOTAL < a['learning_stop'], 'Phase overlap persisted to offline cutoff'
            time.sleep(5)
        phase('main', a['learning_stop'])
        assert P.read(P.OUT / 'PREFLIGHT.json')['state'] == 'PASS'
        phase('audit', a['learning_stop'])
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
    lines = ['# T791 旧任务档案信号筛查', '',
             '独立审计通过。' if error is None else '独立审计未完成。', '']
    if data:
        lines += ['| 起点 | 成功轨迹分数 | 失败轨迹分数 | 严格方向门 |',
                  '|---|---|---|---|']
        for task in data['tasks']:
            goal = ', '.join(f"{r['score']:.9f}" for r in task['traces'] if r['outcome']=='SAFE_GOAL')
            fail = ', '.join(f"{r['score']:.9f}" for r in task['traces'] if r['outcome']!='SAFE_GOAL')
            lines.append(f"| {task['id']} | {goal} | {fail} | {task['strict_gate']} |")
        candidate = data['priority_for_future_closed_loop']
        lines += ['', f'闭环验证候选为 {candidate}。' if candidate else '两点均未达到候选门槛。']
    else:
        lines.append('离线筛查缺测，已保存阶段记录。')
    lines += ['', '本轮零原生、零物理步、零训练。dev_task6_00 继续留出。']
    (P.DOC/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    Night.publish('Record T791 archive signal and independent audit', PATHS)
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
    Night.publish('Publish T791 evidence readback and final receipts', PATHS)


if __name__=='__main__':
    {'launch':launch,'supervise':supervise,'transport':transport}[sys.argv[1]]()
