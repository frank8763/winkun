"""Finish the three outstanding T792 pairs using the verified seed-zero record."""
from pathlib import Path
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

import recover as R

P = R.P
BASE = R.BASE_DOC
SEED0_DOC = BASE / 'completion_003/startup_repair/seed0_evidence/isolated'
DOC = BASE / 'remaining_seeds'
OUT = P.RUNS / 't792_paired_noise_remaining_seeds'
UNITS = {mode: f'stage-day-t792-remaining-{mode}.service' for mode in ('main', 'audit', 'sync')}
SUPERVISOR = 'stage-day-t792-remaining-supervisor.service'
PATHS = [DOC.relative_to(P.ROOT)] + [
    (P.HERE / name).relative_to(P.ROOT)
    for name in ('remaining_seeds.py', 'recover.py', 'run.py', 'test_budget_clock.py')
]
PRIOR_COST = dict(native=4, physics=72386, commands=16,
                  science_s=166.236919 + 26, audit_s=2.8667666890029393,
                  transport_s=37.01907157897949)
PREVIOUS_CAPS = dict(native=7, physics=155166, commands=19, science_s=305, audit_s=22, transport_s=60)
ADDITIONS = dict(native=1, physics=10556, commands=4, science_s=0, audit_s=1, transport_s=8)
CAPS = {key: value + ADDITIONS[key] for key, value in PREVIOUS_CAPS.items()}
RESERVATION = 3 * 2**20

P.DOC = R.Parent.DOC = DOC
P.OUT = R.Parent.OUT = OUT
P.UNITS, P.SUPERVISOR = UNITS, SUPERVISOR
R.ENTRY = Path(__file__).resolve()
R.LIMITS = dict(main=95., audit=20., sync=30.)


def source_lock():
    result = R.locked_sources()
    for path in (P.ROOT / 'run_stage.sh', R.Parent.Night.HERE / 'stage1130_resources.py',
                 R.Parent.Night.HERE / 'transport.py', Path(R.Parent.Resources.__file__),
                 Path(R.Parent.__file__)):
        result[str(path.relative_to(P.ROOT))] = P.sha(path.read_bytes())
    return result


def check_space(auth):
    used = R.Parent.Night.used
    own = used(OUT)
    previous = sum(used(path) for path in P.RUNS.glob('t792_paired_noise*') if path != OUT)
    assert own <= RESERVATION and previous + RESERVATION <= P.LIMIT
    projected = used(P.RUNS) - own + RESERVATION
    assert projected + 128 * 2**20 < auth['admission_bytes'], 'T792 admission storage headroom exhausted'
    assert projected < auth['hard_bytes'] and shutil.disk_usage(P.ROOT).free > 40 * 2**30
    return dict(prior_t792_bytes=previous, current_new_bytes=own,
                projected_runs_bytes=projected, reserved_new_bytes=RESERVATION)


def verified_seed_zero(spec):
    audit = P.read(SEED0_DOC / 'SEED0_AUDIT.json')
    receipt = P.read(SEED0_DOC / 'EVIDENCE_REMOTE_RECEIPT.json')
    assert audit['state'] == 'PASS' and audit['task'] == P.TASK == spec['job']['id']
    assert audit['seed'] == spec['seeds'][0]['seed'] and audit['t501']['collision'] and audit['t786']['safe']
    assert audit['candidate_sha256'] == spec['candidate']['sha256']
    assert receipt['state'] == 'FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED'
    assert receipt['paths'] == len(audit['raw_files_checked']) == 8
    (row,) = [r for r in audit['raw_files_checked'] if r['path'].endswith('/episode_00.npz')]
    P.checked(row)
    return row


def launch():
    DOC.mkdir(parents=True, exist_ok=True)
    with (DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (DOC / 'AUTHORIZATION.json').exists() and not OUT.exists()
        spec = P.inputs()
        seed_zero = verified_seed_zero(spec)
        old = P.read(BASE / 'AUTHORIZATION.json')
        old_units = subprocess.check_output(['systemctl', '--user', 'list-units', 'stage-day-t792-*',
                                             '--all', '--no-legend', '--plain'], text=True)
        R.Parent.exited([line.split()[0] for line in old_units.splitlines() if line.split()])
        R.Parent.exited([SUPERVISOR, *UNITS.values()])
        assert P.read(SEED0_DOC / 'MEASURED_COST_AND_REMAINING.json')['native']['actual_started'] == PRIOR_COST['native']
        assert 110 + PRIOR_COST['science_s'] <= CAPS['science_s']
        assert 20 + PRIOR_COST['audit_s'] <= CAPS['audit_s']
        assert 30 + PRIOR_COST['transport_s'] <= CAPS['transport_s']
        now = time.time()
        auth = dict(epoch=now, latest_admission=now + R.WAIT, outer_stop=now + R.WAIT + 275,
                    scope='T792 remaining conditions under explicit daytime approval', task=P.TASK,
                    units=UNITS, supervisor=SUPERVISOR, manifest_sha256=P.MANIFEST_SHA,
                    seed_zero=seed_zero, scheduled_seeds=[1, 2, 3],
                    replay='One cold-start repeat of the lowest-index old success that fails',
                    prior_cost=PRIOR_COST, previous_caps=PREVIOUS_CAPS, approved_additions=ADDITIONS,
                    cumulative_caps=CAPS, action_windows_s=dict(science=110, audit=20, transport=30),
                    own_bytes=RESERVATION, hard_bytes=old['hard_bytes'],
                    admission_bytes=old['admission_bytes'],
                    heldout_excluded='dev_task6_00', optimizer=0, new_scientific_root=False,
                    next_root_automatic=False)
        storage = check_space(auth)
        P.save(DOC / 'AUTHORIZATION.json', dict(auth, storage=storage))
        P.save(DOC / 'SOURCE_LOCK.json', source_lock())
        P.save(DOC / 'REGISTERED_UNITS.json', dict(units=UNITS, supervisor=SUPERVISOR))
        source = R.Parent.publish('Register T792 remaining seeds and conditional first-loss replay', PATHS)
        P.save(DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=source, lsremote_verified=True))
        R.Parent.start(SUPERVISOR, auth['outer_stop'] - time.time(), '15', '15', '384M',
                       ['/usr/bin/python3', str(R.ENTRY), 'supervise'], 'supervisor')


def transport():
    import transport as adapter
    adapter.C.DOC, adapter.C.OUT = DOC, OUT
    adapter.C.IDENTIFIER = 't792-remaining-seeds'
    adapter.C.exited = R.Parent.exited
    adapter.main()


def supervise():
    auth = P.read(DOC / 'AUTHORIZATION.json')
    assert SUPERVISOR in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    assert P.read(DOC / 'SOURCE_LOCK.json') == source_lock()
    R.space = check_space
    result = None
    error = None
    try:
        R.await_stable(auth)
        isolation = R.Parent.Resources.require_available()
        P.save(DOC / 'ACTUAL_ADMISSION.json', dict(resources=isolation, stable_seconds=R.STABLE,
               storage=check_space(auth)))
        R.phase('main', auth)
        R.phase('audit', auth)
        result = P.read(OUT / 'main.json')
        assert result == P.read(OUT / 'audit.json')
        assert result['native'] == 3 + bool(result['replay'])
        assert not (OUT / 'episode_00.npz').exists()
        for key in ('native', 'physics', 'commands'):
            assert PRIOR_COST[key] + result[key] <= CAPS[key]
    except Exception:
        error = traceback.format_exc()
    R.Parent.exited(UNITS.values())
    P.save(DOC / 'RESULTS.json', dict(state='AUDITED' if error is None else 'PARTIAL_OR_NOT_ADMITTED',
                                     result=result, independent_audit=error is None, error=error))
    summary = ['# T792 固定噪声续跑', '']
    if error is None:
        summary += [f"四对已齐备。旧成功丢失 {result['lost']}，新增安全到达 {result['gained']}。",
                    f"首失例复现种子 {result['confirmed_first_loss']}。独立审计通过。",
                    f"本次新增 {result['native']} 次原生、{result['physics']} 物理步和 {result['commands']} 条命令。"]
    else:
        summary += ['尚无通过独立审计的四对结果。中断或缺失记录保留。']
    (DOC / 'RESULTS.md').write_text('\n'.join(summary) + '\n')
    backed = False
    if OUT.exists():
        try:
            R.Parent.publish('Record T792 remaining-seed results before evidence sync', PATHS)
            check_space(auth)
            R.phase('sync', auth)
            P.save(DOC / 'EVIDENCE_REMOTE_RECEIPT.json', R.Parent.validate_backup())
            backed = True
        except Exception:
            P.save(DOC / 'BACKUP_FAILURE.json', dict(error=traceback.format_exc(), originals_deleted=0))
    R.Parent.exited(UNITS.values())
    P.save(DOC / 'POST_FINALIZER_CHECK.json', dict(audit_pass=error is None, backup_complete=backed,
           actual_units={unit: R.Parent.show(unit) for unit in UNITS.values()},
           originals_deleted=0, heldout_used=False, next_root_automatic=False))
    R.Parent.publish('Publish T792 remaining-seed closure and evidence receipts', PATHS)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode in ('main', 'audit'):
        R.scientific(mode, seed_zero=P.read(DOC / 'AUTHORIZATION.json')['seed_zero'])
    else:
        {'launch': launch, 'supervise': supervise, 'transport': transport}[mode]()
