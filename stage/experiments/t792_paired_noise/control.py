"""One daytime root, bounded resource wait, independent audit and full backup."""
from pathlib import Path
import fcntl
import json
import shutil
import subprocess
import sys
import time
import traceback

import contract as P

sys.path.insert(0, str(P.HERE.parent / 't786_ppo_retention_baseline'))
import overnight as Parent
Parent.DOC, Parent.OUT, Parent.LIMIT = P.DOC, P.OUT, P.LIMIT
NIGHT = Parent.NIGHT
DAY = P.DOC.parent
WAIT_SECONDS = 900
PATHS = [p.relative_to(P.ROOT) for p in (P.HERE, P.DOC, P.DESIGN, P.MANIFEST)]


def source_manifest():
    folders = [P.HERE, P.HERE.parent / 't786_ppo_retention_baseline']
    paths = [p for folder in folders for p in folder.glob('*.py')]
    paths += [P.MANIFEST, P.DESIGN, P.ROOT / 'run_stage.sh']
    return {str(p.relative_to(P.ROOT)): P.sha(p.read_bytes()) for p in sorted(paths)}


def launch():
    P.DOC.mkdir(parents=True, exist_ok=True)
    with (P.DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (P.DOC / 'AUTHORIZATION.json').exists() and not P.OUT.exists()
        P.inputs()
        night = P.read(NIGHT / 'AUTHORIZATION.json')
        # The latest user authorized daytime work one round at a time. No old
        # science action or overnight native deadline is extended or restarted.
        # User approved only this round's ordinary admission +11 MiB. Do not
        # inherit the expired overnight +64 MiB temporary hard/admission limits.
        registry = P.read(NIGHT / 'REGISTERED_UNITS.json')
        Parent.exited(registry['units'] + [P.SUPERVISOR, *P.UNITS.values()])
        total = Parent.Night.used(P.RUNS)
        hard = night['hard_bytes'] - 64 * 2**20
        admission = night['admission_bytes'] - 64 * 2**20 + 11 * 2**20
        assert total + P.LIMIT + 128 * 2**20 < admission
        assert total + P.LIMIT < hard and shutil.disk_usage(P.ROOT).free > 40 * 2**30
        ledger = P.read(NIGHT / 'LEDGER.json')
        assert night['max_runs'] == 48 and night['scientific_roots_max'] == 9
        assert not any(r['id'] == 'T792' for r in ledger['roots'])
        row = dict(id='T792', science_s=195, audit_s=20, transport_s=60, native_runs=5,
                   physics=116670, commands=8, own_bytes=P.LIMIT, optimizer=0, closed_form_per_role=0)
        amendment = dict(experiment='T792', previous_native=48, new_native=53,
            previous_roots=9, new_roots=10, quota_approval='继续开启',
            daytime_approval='已经是第二天了，一轮一轮的做实验吧',
            storage_approval='同意，仅本轮 admission +11 MiB',
            previous_authorization_sha256=P.sha((NIGHT / 'AUTHORIZATION.json').read_bytes()),
            scope='One new 275-second daytime root after at most 900 seconds of metadata-only resource waiting. Old science actions and controls remain unchanged.')
        caps = dict(night, max_runs=53, scientific_roots_max=10)
        for reserved, key, cap in (
            ('science_reserved_s', 'science_s', 'new_science_reserve_s'),
            ('audit_reserved_s', 'audit_s', 'new_audit_reserve_s'),
            ('transport_reserved_s', 'transport_s', 'new_transport_reserve_s'),
            ('native_runs_reserved', 'native_runs', 'max_runs'),
            ('physics_reserved', 'physics', 'max_physics'),
            ('commands_reserved', 'commands', 'max_commands'),
        ):
            ledger[reserved] += row[key]
            assert ledger[reserved] <= caps[cap]
        ledger['roots'].append(row)
        assert sum(r['id'] != 'NIGHT_PREPARATION' for r in ledger['roots']) == 10
        now = time.time()
        auth = dict(id='T792', state='AUTHORIZED_SINGLE_DAYTIME_ROUND', epoch=now,
                    latest_admission=now + WAIT_SECONDS,
                    supervisor_end=now + WAIT_SECONDS + P.TOTAL,
                    action_seconds=P.TOTAL, native_seconds=195, amendment=amendment,
                    user_source='已经是第二天了，一轮一轮的做实验吧', previous_approval='继续开启',
                    manifest_sha256=P.MANIFEST_SHA, units=P.UNITS, own_bytes=P.LIMIT,
                    optimizer=0, backward=0, max_native=5, max_physics=116670, max_commands=8,
                    science_s=195, audit_s=20, transport_s=60,
                    registered_runs_bytes=total, hard_bytes=hard,
                    admission_bytes=admission, storage_addition_bytes=11 * 2**20,
                    old_deadlines_unchanged=True, heldout_excluded='dev_task6_00', next_root_automatic=False)
        day_registry = dict(units=list(P.UNITS.values()), supervisor=P.SUPERVISOR,
                            old_night_registry_unchanged=True, resource_watchdog='bounded T792 supervisor')
        P.save(P.DOC / 'AUTHORIZATION.json', auth)
        P.save(P.DOC / 'SOURCE_LOCK.json', source_manifest())
        P.save(P.DOC / 'LEDGER.json', dict(cumulative=ledger, caps={k:caps[k] for k in
               ('max_runs','scientific_roots_max','max_physics','max_commands','new_science_reserve_s','new_audit_reserve_s','new_transport_reserve_s')},
               current_root=row, old_night_ledger_unchanged=True))
        P.save(P.DOC / 'REGISTERED_UNITS.json', day_registry)
        source = Parent.publish('Register T792 single daytime common-noise retention test',
                                PATHS)
        P.save(P.DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=source, lsremote_verified=True))
        assert time.time() < auth['latest_admission']
        state = Parent.start(P.SUPERVISOR, auth['supervisor_end'] - time.time(), '15', '15', '384M',
                            ['/usr/bin/python3', str(P.HERE / 'control.py'), 'supervise'], 'supervisor')
        print(json.dumps(state, indent=2))


def phase(mode, auth):
    Parent.exited(P.UNITS.values())
    end = time.time() + P.SECONDS[mode]
    assert end < auth['absolute_end']
    if mode == 'main':
        assert end <= auth['native_stop']
    assert not (P.DOC / f'ACTUAL_{mode.upper()}_LAUNCH.json').exists()
    if mode == 'main':
        Parent.Resources.require_available()
    if mode == 'sync':
        Parent.save(P.DOC / 'evidence_sync/AUTHORIZATION.json', dict(transport_stop=end, unit=P.UNITS[mode]))
        args = ['/usr/bin/python3', str(P.HERE / 'control.py'), 'transport']
    else:
        args = [str(P.ROOT / 'run_stage.sh'), str(P.HERE / 'run.py'), mode]
    cpu = '15' if mode == 'sync' else '14'
    allowed = {'main': '8 14-15', 'audit': '14-15', 'sync': '15'}[mode]
    memory = {'main': '6G', 'audit': '3G', 'sync': '512M'}[mode]
    state = Parent.start(P.UNITS[mode], end - time.time(), cpu, allowed, memory, args, mode,
                         {'STAGE_NIGHT_ACTION_STOP': end})
    paused = False
    while True:
        actual = Parent.show(P.UNITS[mode])
        if actual['MainPID'] == '0':
            break
        assert actual['InvocationID'] == state['InvocationID']
        overlap = Parent.Resources.snapshot()['overlap']
        if overlap != paused:
            subprocess.run(['systemctl', '--user', 'kill', '--kill-whom=all',
                            '--signal=' + ('STOP' if overlap else 'CONT'), P.UNITS[mode]], check=True)
            paused = overlap
        if time.time() > end + 3:
            if paused:
                subprocess.run(['systemctl', '--user', 'kill', '--kill-whom=all', '--signal=CONT', P.UNITS[mode]], check=True)
            subprocess.run(['systemctl', '--user', 'stop', P.UNITS[mode]], check=True)
            break
        time.sleep(1)
    Parent.wait(P.UNITS[mode], state, end, mode)


def transport():
    import transport as Adapter
    Adapter.C.DOC = P.DOC
    Adapter.C.OUT = P.OUT
    Adapter.C.IDENTIFIER = 't792'
    Adapter.C.exited = Parent.exited
    Adapter.main()


def supervise():
    assert P.SUPERVISOR in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    auth = P.read(P.DOC / 'AUTHORIZATION.json')
    source = P.read(P.DOC / 'SOURCE_REMOTE_RECEIPT.json')['commit']
    assert P.read(P.DOC / 'SOURCE_LOCK.json') == source_manifest()
    while True:
        resource = Parent.Resources.snapshot()
        Parent.save(P.DOC / 'ADMISSION_STATUS.json', dict(state='WAITING' if resource['overlap'] else 'READY',
                    epoch=time.time(), latest_admission=auth['latest_admission'], resources=resource,
                    model_loaded=False, physics=0))
        if not resource['overlap']:
            break
        if time.time() >= auth['latest_admission']:
            P.save(P.DOC / 'NOT_ADMITTED.json', dict(state='RESOURCE_WAIT_EXPIRED', epoch=time.time(),
                   native=0, physics=0, optimizer=0, heldout_used=False, resources=resource))
            P.save(P.DOC / 'POST_FINALIZER_CHECK.json', dict(audit_pass=False, backup_complete=False,
                   scientific_result='NOT_ADMITTED', raw_backup='NOT_APPLICABLE_NO_RAW_OUTPUT',
                   units={u: Parent.show(u) for u in P.UNITS.values()}, originals_deleted=0))
            Parent.publish('Close unadmitted T792 after fixed physical-resource wait', PATHS)
            return
        time.sleep(min(5, max(.1, auth['latest_admission'] - time.time())))
    total = Parent.Night.used(P.RUNS)
    assert total + P.LIMIT + 128 * 2**20 < auth['admission_bytes']
    assert total + P.LIMIT < auth['hard_bytes']
    now = time.time()
    auth = dict(auth, absolute_end=now + P.TOTAL, native_stop=now + 195)
    P.save(P.DOC / 'ACTUAL_ACTION_AUTHORIZATION.json', auth)
    error = None
    try:
        phase('main', auth)
        assert P.read(P.OUT / 'PREFLIGHT.json')['state'] == 'PASS'
        phase('audit', auth)
        assert P.read(P.OUT / 'main.json') == P.read(P.OUT / 'audit.json')
    except Exception:
        error = traceback.format_exc()
    Parent.exited(P.UNITS.values())
    data = P.read(P.OUT / 'main.json') if (P.OUT / 'main.json').exists() else None
    P.save(P.DOC / 'RESULTS.json', dict(state='VERIFIED' if error is None else 'MISSING_OR_PARTIAL',
           independent_audit=error is None, error=error, result=data, scientific_source_commit=source))
    lines = ['# T792 固定噪声闭环保持对照', '', '独立审计通过。' if error is None else '独立审计未完成。', '']
    if data:
        lines += ['| 种子尾号 | T501 原档 | T786 当前 | 物理步 |', '|---|---|---|---:|']
        for row in data['paired']:
            r = row['current']
            terminal = 'SAFE_GOAL' if r['safe'] else 'COLLISION' if r['collision'] else 'TIMEOUT' if r['timeout'] else 'BOUNDARY'
            lines.append(f"| {row['seed'][-1]} | {row['old_terminal']} | {terminal} | {r['physics']} |")
        lines += ['', f"固定条件旧成功丢失 {data['lost']}，获得 {data['gained']}；首失例复现 {data['confirmed_first_loss']}。",
                  f"原生 {data['native']}，物理 {data['physics']}，命令 {data['commands']}；零训练。"]
    lines += ['', '单个训练起点、按历史成败选定的四个扰动，不估计总体成功率，不证明抗遗忘算法创新。',
              'dev_task6_00 未运行、未用于学习。本轮无自动后继。']
    (P.DOC / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    Parent.publish('Record T792 paired-noise outcomes and independent audit', PATHS)
    backed_up = False
    try:
        if P.OUT.exists():
            assert Parent.Night.used(P.OUT) <= P.LIMIT and shutil.disk_usage(P.ROOT).free > 40 * 2**30
            phase('sync', auth)
            P.save(P.DOC / 'EVIDENCE_REMOTE_RECEIPT.json', Parent.validate_backup())
            backed_up = True
    except Exception:
        P.save(P.DOC / 'BACKUP_FAILURE.json', dict(error=traceback.format_exc(), originals_deleted=0))
    Parent.exited(P.UNITS.values())
    P.save(P.DOC / 'POST_FINALIZER_CHECK.json', dict(audit_pass=error is None, backup_complete=backed_up,
           units={u: Parent.show(u) for u in P.UNITS.values()}, originals_deleted=0, heldout_used=False))
    Parent.publish('Publish T792 final evidence readback and shutdown receipts', PATHS)


if __name__ == '__main__':
    {'launch': launch, 'supervise': supervise, 'transport': transport}[sys.argv[1]]()
