"""Rank old-task command drift offline, with the D/W checkpoints frozen."""
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from urllib.request import urlopen
from zoneinfo import ZoneInfo

import independent_retention as recent


P, R, Parent, panel = recent.P, recent.R, recent.Parent, recent.panel
DOC = panel.BASE / 'evening_archive'
REFERENCE = P.ROOT / 'stage/docs/day_20261119/innovation_reset/UNIQUE_387_REFERENCE_CONTRACT.json'
T787 = panel.E.T786_DOC.parent / 't787'
T787_PANEL = panel.E.T786_DOC / 'OLD_RETENTION_PANEL.json'
FORBIDDEN = {'dev_task6_00', 'dev_task6_23', 'dev_task6_20'}
ORDER_EXCLUDED = FORBIDDEN | set(panel.TASKS) | set(recent.TASKS)
UNIT = 'stage-day-t792-evening-archive.service'
ENTRY = Path(__file__).resolve()
PATHS = [ENTRY.relative_to(P.ROOT), DOC.relative_to(P.ROOT)]
STOP = datetime.datetime(2026, 12, 1, 20, tzinfo=ZoneInfo('Asia/Shanghai')).timestamp()
DAY_BOUNDS = dict(cpu=14, audit_cpu=15, per_process_s=600, maximum_output_bytes=2**20)


def excluded():
    answer = ORDER_EXCLUDED.copy()
    day = panel.E.T786_DOC.parent
    answer.update(P.read(panel.E.T786_DOC / 'INPUT_CONTRACT.json')['tasks'])
    for sub, file, key in (('t789', 'NEXT_FORGETTING_PANEL.json', 'rows'),
                           ('t790', 'ARCHIVE_SIGNAL_INPUTS.json', 'tasks')):
        for row in P.read(day / sub / file)[key]:
            answer.add(row['id'] if 'id' in row else row['task'])
    return answer


def guard():
    assert time.time() < float(os.environ['STAGE_EVENING_STOP'])
    Parent.Resources.require_available()
    allowed = {14, 15}
    for entry in Path('/proc/self/task').iterdir():
        try:
            affinity = os.sched_getaffinity(int(entry.name))
        except ProcessLookupError:
            continue
        assert affinity and affinity <= allowed


def measure(logic, states, actors, exact=False):
    np, torch = logic.np, logic.L.torch
    with torch.no_grad():
        commands = {name: actor.sequence(torch.from_numpy(states)).clamp(-1, 1).float().numpy()
                    for name, actor in actors.items()}
    if exact:
        noise = torch.zeros((len(states), 2), dtype=torch.float64)
        for name, actor in actors.items():
            recomputed = panel.margin.projection.single_row_commands(logic, actor, states, noise)
            assert logic.same(recomputed.numpy(), commands[name])
    old = commands['T786'].astype('f8')
    result = {}
    for name in ('W', 'D'):
        error = commands[name].astype('f8') - old
        early = error[:25]
        result[name] = dict(early_rms=float(np.sqrt((early**2).mean())),
                            early_rms_by_axis=np.sqrt((early**2).mean(0)).tolist(),
                            all_rms_by_axis=np.sqrt((error**2).mean(0)).tolist(),
                            max_abs_by_axis=np.abs(error).max(0).tolist(),
                            command_sha256=P.sha(commands[name].tobytes()))
    return result, commands['T786']


def archived_successes(logic, actors, banned):
    reference = P.read(REFERENCE)
    sources = [row for row in reference['reference_rows'] if row['origin'] == 'T501_original_success']
    assert len(sources) == 384
    rows, missing = [], []
    for row in sources:
        name = row['task_id']
        if name in banned:
            continue
        guard()
        try:
            path = Path(row['source_path'])
            assert path.is_relative_to(P.RUNS)
            assert P.sha(path.read_bytes()) == row['sha256']
            with logic.np.load(path, allow_pickle=False) as data:
                assert data['end_flags'][-1].tolist() == [0, 1, 0]
                assert not data['ownership'].any() and not data['stochastic'].any()
                states = data['states']
                assert len(states) > 0
                assert logic.same(states[1:, 117:119], data['actions'][:-1])
                assert logic.same(data['actions'], data['raw_actions'].clip(-1, 1).astype('f4'))
        except (OSError, KeyError, AssertionError, ValueError) as error:
            missing.append(dict(task=name, reason=type(error).__name__))
            continue
        scores, _ = measure(logic, states, actors)
        rows.append(dict(task=name, decisions=len(states), source_sha256=row['sha256'], scores=scores))
    assert all(row['task'] not in FORBIDDEN for row in rows)
    return dict(rows=rows, missing=missing, measured=len(rows), opportunities=len(rows)+len(missing),
                decisions=sum(row['decisions'] for row in rows))


def anchored_ranking(logic, actors, banned):
    result = P.read(T787 / 'RESULTS.json')
    assert result['independent_audit'] and P.read(T787 / 'POST_FINALIZER_CHECK.json')['backup_complete']
    contract = P.read(T787_PANEL)
    caps = {row['id']: row['job']['case']['step_cap'] for row in contract['rows'] if row['id'] not in FORBIDDEN}
    rows, controls = [], []
    for row in result['results']['paired_rows']:
        name = row['id']
        if (name in banned and name not in recent.TASKS) or not row['safe']:
            continue
        assert name not in FORBIDDEN
        guard()
        path = recent.P.RUNS / 't787_old_retention' / row['record']
        data = logic.load(recent.runner.checked(path, row['sha256']))
        assert data['task'].item() == name and data['policy'].item() == actors['T786'].phash()
        assert data['flags'][-1].tolist() == [0, 1, 0]
        scores, current = measure(logic, data['states'], actors, exact=True)
        assert logic.same(current, data['actions'])
        entry = dict(task=name, step_cap=caps[name], source_sha256=row['sha256'], scores=scores)
        (controls if name in recent.TASKS else rows).append(entry)
    rows.sort(key=lambda row: (-row['scores']['W']['early_rms'], row['task']))
    assert len(rows) >= 2 and len(controls) == 2
    shortlist = [row['task'] for row in rows[:2]]
    assert not set(shortlist) & banned
    profile = P.read(DOC / 'AUTHORIZATION.json')
    reserve = 4 * 2**20 + 256*1024
    minimum = profile['runs_logical_bytes'] + reserve + 128*2**20 - 10721479884 + 1
    estimate = dict(native=4, commands=8, physical_steps=2*sum(row['step_cap'] for row in rows[:2]),
                    provisional_output_bytes=reserve, temporary_admission_mib=(minimum+2**20-1)//2**20,
                    hard_increase_bytes=0, pending_capacity_and_approval=True)
    return dict(ranked=rows, controls_both_retained=controls, shortlist=shortlist,
                future_native_estimate=estimate)


def main(kind, role):
    guard()
    auth = P.read(DOC / 'AUTHORIZATION.json')
    plan, _ = recent.contract()
    assert P.sha(REFERENCE.read_bytes()) == auth['t501_reference_sha256']
    assert P.sha(T787_PANEL.read_bytes()) == auth['t787_panel_sha256']
    logic = R.load_logic()
    actors = recent.load_actors(logic, plan)
    _, base, _, _, _ = recent.panel.E.load_start(logic)
    actors['T786'] = base.requires_grad_(False)
    banned = excluded()
    assert FORBIDDEN <= banned
    scores = (archived_successes if kind == 'library' else anchored_ranking)(logic, actors, banned)
    guard()
    P.save(DOC / f'{kind}_{role}.json', dict(policy_sha256={k: v.phash() for k, v in actors.items()},
        fixture='fixed recorded histories', native=0, physics=0, optimizer=0, **scores))


def check_locked(auth):
    assert auth['outer_stop'] == STOP and time.time() < STOP
    for path, digest in auth['source_sha256'].items():
        assert P.sha((P.ROOT / path).read_bytes()) == digest


def supervise():
    Parent.DOC = DOC
    auth = P.read(DOC / 'AUTHORIZATION.json')
    check_locked(auth)
    assert UNIT in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    P.save(DOC / 'STATUS.json', dict(
        state='RUNNING', outer_stop=STOP, pid=os.getpid(), native=0, physics=0, optimizer=0))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', STAGE_EVENING_STOP=str(STOP),
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    results = {}
    for kind in ('anchors', 'library'):
        try:
            for role in ('main', 'audit'):
                check_locked(auth)
                Parent.Resources.require_available()
                cpu = DAY_BOUNDS['cpu' if role == 'main' else 'audit_cpu']
                seconds = min(DAY_BOUNDS['per_process_s'], STOP-time.time()-60)
                assert seconds > 0
                with (DOC / f'{kind}_{role}.stderr').open('x') as log:
                    subprocess.run(['taskset', '-c', str(cpu), 'timeout', '-k', '3',
                                    str(seconds), str(P.ROOT/'run_stage.sh'), str(ENTRY), kind, role],
                                   cwd=P.ROOT, env=env, stdout=log, stderr=log, check=True)
            main_file, audit_file = (DOC / f'{kind}_{role}.json' for role in ('main', 'audit'))
            assert main_file.read_bytes() == audit_file.read_bytes()
            results[kind] = dict(audit='BYTE_IDENTICAL', sha256=P.sha(main_file.read_bytes()))
        except Exception:
            results[kind] = dict(audit='MISSING_OR_FAILED', error=traceback.format_exc())
    summary = dict(state=('COMPLETE' if all(row['audit'] == 'BYTE_IDENTICAL' for row in results.values())
                          else 'PARTIAL'),
                   completed_epoch=time.time(), native=0, physics=0, optimizer=0,
                   excluded_heldout=True, runs_new_bytes=0, stages=results)
    if results['anchors']['audit'] == 'BYTE_IDENTICAL':
        anchors = P.read(DOC / 'anchors_main.json')
        summary.update(shortlist=anchors['shortlist'], future_native_estimate=anchors['future_native_estimate'])
    if results['library']['audit'] == 'BYTE_IDENTICAL':
        library = P.read(DOC / 'library_main.json')
        summary.update(library_histories=library['measured'], library_missing=len(library['missing']),
                       archived_decisions=library['decisions'])
    P.save(DOC / 'SUMMARY.json', summary)
    assert sum(path.stat().st_size for path in DOC.iterdir() if path.is_file()) < DAY_BOUNDS['maximum_output_bytes']
    check_locked(auth)
    commit = Parent.publish('Record audited T792 evening archive and fixed shortlist', PATHS)
    rows = []
    for path in sorted(DOC.glob('*')):
        if not path.is_file() or path.suffix not in ('.json', '.md', '.stderr'):
            continue
        url = f'https://raw.githubusercontent.com/frank8763/winkun/{commit}/{path.relative_to(P.ROOT)}'
        local = path.read_bytes()
        with urlopen(url, timeout=10) as remote:
            assert local == remote.read(), path
        rows.append(dict(path=str(path.relative_to(P.ROOT)), sha256=P.sha(local), bytes=len(local)))
    P.save(DOC / 'REMOTE_RECEIPT.json', dict(state='GITHUB_RAW_BYTES_VERIFIED', result_commit=commit, files=rows))
    Parent.publish('Publish T792 evening archive readback receipt', PATHS)


def launch():
    assert time.time()+180 < STOP
    Parent.DOC = DOC
    Parent.exited([UNIT])
    assert not subprocess.check_output(['systemctl', '--user', 'list-units', 'stage-*',
                                        '--state=running', '--no-legend', '--plain'], text=True).strip()
    assert not (DOC / 'AUTHORIZATION.json').exists()
    start = time.monotonic()
    while True:
        snapshot = Parent.Resources.require_available()
        if time.monotonic()-start >= 30:
            break
        time.sleep(.5)
    assert shutil.disk_usage(P.ROOT).free > 40*2**30
    auth = dict(outer_stop=STOP, expires_beijing='2026-12-01T20:00:00+08:00', unit=UNIT,
                phase_overlap=snapshot['overlap'], isolation_observed_s=time.monotonic()-start,
                native=0, optimizer=0, new_run_bytes=0, forbidden_ids=sorted(FORBIDDEN),
                runs_logical_bytes=Parent.Night.used(P.RUNS), **DAY_BOUNDS,
                source_sha256={str(p.relative_to(P.ROOT)): P.sha(p.read_bytes()) for p in
                               (ENTRY, DOC/'PROTOCOL.md', recent.PLAN, REFERENCE, T787_PANEL)},
                t501_reference_sha256=P.sha(REFERENCE.read_bytes()), t787_panel_sha256=P.sha(T787_PANEL.read_bytes()))
    assert auth['runs_logical_bytes'] < 10*2**30
    P.save(DOC / 'AUTHORIZATION.json', auth)
    source = Parent.publish('Register bounded Stage evening archive experiments', PATHS)
    P.save(DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=source, lsremote_verified=True))
    Parent.Resources.require_available()
    result = Parent.start(UNIT, STOP-time.time(), '15', '14-15', '4G',
                          ['/usr/bin/python3', str(ENTRY), 'supervise'], 'supervisor',
                          {'PYTHONDONTWRITEBYTECODE': '1'})
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    if len(sys.argv) == 2:
        {'launch': launch, 'supervise': supervise}[sys.argv[1]]()
    else:
        kind, role = sys.argv[1:]
        assert kind in ('library', 'anchors') and role in ('main', 'audit')
        main(kind, role)
