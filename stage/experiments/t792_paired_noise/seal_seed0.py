"""Independent T792 seed-0 audit and exact eight-file evidence closeout."""
import importlib.util
import os
from pathlib import Path
import sys
import time
import traceback

import completion_003 as completion

completion.select_repair()
P = completion.P
R = completion.R
ATTEMPT = P.DOC
FIRST_CLOSEOUT = ATTEMPT / 'seed0_evidence'
DOC = FIRST_CLOSEOUT / 'isolated' if (FIRST_CLOSEOUT / 'CLOSEOUT.json').exists() else FIRST_CLOSEOUT
P.DOC = R.Parent.DOC = DOC
R.ENTRY = Path(__file__).resolve()
R.LIMITS = dict(audit=20., sync=30.)
PATHS = [DOC.relative_to(P.ROOT), R.ENTRY.relative_to(P.ROOT)]


def exact_inventory():
    recorded = P.read(ATTEMPT / 'FINAL_EVIDENCE_STATUS.json')
    files = recorded['files']
    expected = {item['path'] for item in files}
    present = {str(path.relative_to(P.ROOT)) for path in P.OUT.rglob('*') if path.is_file()}
    assert expected == present and len(files) == 8
    assert sum(item['bytes'] for item in files) == 689853
    for item in files:
        P.checked(item)
    return files


def audit():
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    assert P.UNITS['audit'] in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    spec = importlib.util.spec_from_file_location('t792_seed0_independent_logic', P.HERE / 'run.py')
    logic = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(logic)
    P.save(DOC / 'audit_import_ready.json', dict(native=0, optimizer=0))
    clock_path = DOC / 'audit_clock.json'
    while P.read(clock_path)['started'] is None:
        assert time.time() < end
        time.sleep(.05)
    logic.time = R.B.WorkClock(clock_path, end)
    files = exact_inventory()
    inputs = P.inputs()
    assert inputs['id'] == 'dev_task6_20' and inputs['job']['id'] == inputs['id']
    seed_row = inputs['seeds'][0]
    assert seed_row['seed'] == [66920261120, 0]
    old = logic.L.make_actor()
    assert old.phash() == inputs['t501_behavior_policy_hash']
    prior = logic.load(P.checked(seed_row['original']))
    old_score = logic.verify(old, logic.compact(prior), seed_row['seed'], inputs, 20.)
    assert old_score['collision'] and old_score['physics'] == seed_row['physics']
    candidate = logic.L.make_actor()
    checkpoint = logic.L.torch.load(P.checked(inputs['candidate']), map_location='cpu', weights_only=False)
    assert checkpoint['base'] == logic.C.LOCK
    logic.L.set_adapters(candidate, checkpoint['adapters'])
    assert candidate.phash() == checkpoint['policy_hash']
    assert all(not parameter.requires_grad for parameter in candidate.parameters())
    full = logic.load(P.OUT / 'episode_00.npz')
    assert full['seed'].tolist() == seed_row['seed'] and full['record_origin'].item() == 'LIVE_NATIVE'
    score = logic.verify(candidate, full, seed_row['seed'], inputs, 20.)
    witness = P.read(ATTEMPT / 'AUTHORIZATION.json')['prior_partials']['0']
    earlier = logic.load(P.checked(witness))
    fields = [('states','states'), ('actions','actions'), ('hold_sha256','hold_sha256'), ('integration','final')]
    assert int(earlier['steps']) == score['physics']
    assert all(logic.same(earlier[left], full[right]) for left, right in fields)
    P.save(DOC / 'SEED0_AUDIT.json', dict(
        state='PASS', task=inputs['id'], seed=seed_row['seed'], t501=old_score, t786=score,
        old_partial_fields_bitwise=[left for left, _ in fields], raw_files_checked=files,
        candidate_sha256=inputs['candidate']['sha256'], policy_hash=candidate.phash(),
        native=0, physics=0, optimizer=0, heldout_used=False))


def transport():
    exact_inventory()
    completion.transport()


def close():
    exact_inventory()
    R.Parent.exited([P.SUPERVISOR, completion.ORIGINAL_SUPERVISOR, *P.UNITS.values()])
    if DOC != FIRST_CLOSEOUT:
        previous = P.read(FIRST_CLOSEOUT / 'CLOSEOUT.json')
        for mode in ('audit', 'sync'):
            assert not (FIRST_CLOSEOUT / f'ACTUAL_{mode.upper()}_LAUNCH.json').exists()
            assert previous['units'][P.UNITS[mode]]['ExecMainStartTimestampMonotonic'] == '0'
        R.Parent.Resources.require_available()
    DOC.mkdir(exist_ok=True)
    assert not (DOC / 'AUTHORIZATION.json').exists()
    assert not (ATTEMPT / 'ACTUAL_AUDIT_LAUNCH.json').exists()
    assert not (ATTEMPT / 'ACTUAL_SYNC_LAUNCH.json').exists()
    now = time.time()
    auth = dict(P.read(ATTEMPT / 'AUTHORIZATION.json'), units=P.UNITS, epoch=now,
                latest_admission=now+240, outer_stop=now+365, scope='SEED0_AUDIT_AND_EIGHT_RAW_FILES_ONLY',
                new_native=0, new_physics=0, new_optimizer=0, original_science_deadline_unchanged=True)
    P.save(DOC / 'AUTHORIZATION.json', auth)
    P.save(DOC / 'REGISTERED_UNITS.json', dict(units={m: P.UNITS[m] for m in R.LIMITS}, native_eligible=False))
    head = R.Parent.publish('Register T792 seed-zero independent audit and eight-file backup', PATHS)
    P.save(DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=head, lsremote_verified=True))
    R.space = completion.check_space
    outcome = {}
    for mode in ('audit', 'sync'):
        try:
            R.await_stable(dict(auth, latest_admission=time.time()+max(0., auth['outer_stop']-time.time()-75)))
            R.phase(mode, auth)
            if mode == 'audit':
                outcome['audit'] = P.read(DOC / 'SEED0_AUDIT.json')['state']
            else:
                receipt = R.Parent.validate_backup()
                assert receipt['paths'] == len(exact_inventory()) and receipt['bytes'] == 689853
                P.save(DOC / 'EVIDENCE_REMOTE_RECEIPT.json', receipt)
                outcome['backup'] = receipt['state']
        except Exception:
            outcome[mode + '_error'] = traceback.format_exc()
    R.Parent.exited(P.UNITS.values())
    exact_inventory()
    P.save(DOC / 'CLOSEOUT.json', dict(outcome, original_files_unchanged=True, native=0, physics=0,
          units={unit: R.Parent.show(unit) for unit in P.UNITS.values()}))
    R.Parent.publish('Record T792 seed-zero audit and original evidence readback status', PATHS)


if __name__ == '__main__':
    {'close': close, 'audit': audit, 'transport': transport}[sys.argv[1]]()
