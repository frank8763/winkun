"""Audit and back up the records from the expired completion attempt."""
import importlib.util
import os
from pathlib import Path
import sys
import time
import traceback

import completion_003 as C

C.select_repair()
P = C.P
R = C.R
DOC = P.DOC
SUPERVISOR = P.SUPERVISOR
R.ENTRY = Path(__file__)


def audit():
    import numpy as np
    import record_audit
    spec = importlib.util.spec_from_file_location('t792_run_for_partial_audit', P.HERE / 'run.py')
    logic = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(logic)

    assert P.UNITS['audit'] in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    clock = R.B.WorkClock(DOC / 'audit_clock.json', end)
    while P.read(DOC / 'audit_clock.json')['started'] is None:
        assert time.time() < end
        ready = DOC / 'audit_import_ready.json'
        if not ready.exists():
            P.save(ready, dict(native=0, optimizer=0))
        time.sleep(.05)
    logic.time = clock
    inputs = P.inputs()
    checkpoint = logic.L.torch.load(P.checked(inputs['candidate']), map_location='cpu', weights_only=False)
    candidate = logic.L.make_actor()
    logic.L.set_adapters(candidate, checkpoint['adapters'])
    assert all(not parameter.requires_grad for parameter in candidate.parameters())
    full = logic.load(P.OUT / 'episode_00.npz')
    partial = logic.load(P.OUT / 'partial_01.npz')
    score = logic.verify(candidate, full, inputs['seeds'][0]['seed'], inputs, 20.)
    censor = record_audit.structure(partial, allow_partial=True)
    assert censor['state'] == 'PARTIAL_PRESERVED'
    candidate.reset_noise()
    candidate.sample = True
    candidate.rng = np.random.default_rng(inputs['seeds'][1]['seed'])
    hidden = None
    with logic.L.torch.no_grad():
        for observation, action in zip(partial['states'], partial['actions'], strict=True):
            clock.time()
            command, _, hidden, _ = candidate.step(logic.L.torch.from_numpy(observation[None]), hidden)
            assert logic.same(command[0].numpy(), action)
    assert int(partial['steps_charged']) == P.read(P.OUT / 'failure_01.json')['steps_charged']
    P.save(P.OUT / 'partial_record_audit.json', dict(
        seed0=score, seed1=censor, seed1_completed_holds_commands_exact=True,
        complete_pairs=1, loss_count='NOT_EVALUATED', native=0, optimizer=0))


def prepare():
    R.Parent.exited([SUPERVISOR, C.ORIGINAL_SUPERVISOR, *P.UNITS.values()])
    assert not (DOC / 'ACTUAL_AUDIT_LAUNCH.json').exists()
    assert not (DOC / 'ACTUAL_SYNC_LAUNCH.json').exists()
    assert not (P.OUT / 'main.json').exists()
    main = R.Parent.show(P.UNITS['main'])
    closure = dict(state='ADMINISTRATIVELY_CENSORED', actual_units={
        unit: R.Parent.show(unit) for unit in (SUPERVISOR, *P.UNITS.values())},
        task='dev_task6_20', excluded='dev_task6_00',
        complete_seed_indices=[0], censored_seed_indices=[1], unrun_seed_indices=[2,3],
        replay_launched=False, loss_count='NOT_EVALUATED', terminal_pair_from_seed0='COLLISION_TO_SAFE_GOAL',
        actual_physics_new=19016+14874, actual_native_started_new=2,
        actual_native_completed_new=1, actual_physics_cumulative=38496+19016+14874,
        actual_commands_cumulative=16, main_exit=main,
        reason='Persistent Phase physical CPU overlap exhausted the fixed outer wall.')
    P.save(DOC / 'CENSORED_CLOSURE.json', closure)
    P.save(DOC / 'EVIDENCE_CLOSEOUT_PLAN.json', dict(
        state='EVIDENCE_ONLY', original_science_deadline=P.read(DOC / 'AUTHORIZATION.json')['outer_stop'],
        existing_units=P.UNITS, audit_s=20, transport_s=30, native=0, physics=0, optimizer=0))
    P.save(DOC / 'ORIGINAL_ADMISSION_STATUS.json', P.read(DOC / 'ADMISSION_STATUS.json'))
    paths = [*R.PATHS, Path(__file__).relative_to(P.ROOT)]
    for log in (DOC / 'main.log', DOC / 'supervisor.log'):
        R.Parent.subprocess.run(['git','add','-f','--',str(log.relative_to(P.ROOT))],
                                cwd=P.ROOT,check=True)
        paths.append(log.relative_to(P.ROOT))
    R.Parent.publish('Record censored T792 completion and closeout plan', paths)
    auth = P.read(DOC / 'AUTHORIZATION.json')
    # These are the previously unused evidence stages. The science stop remains
    # attached to the original authorization, and no native service is eligible.
    review = dict(auth, latest_admission=time.time()+180, outer_stop=time.time()+275)
    R.space = C.check_space
    outcome = {}
    try:
        R.await_stable(review)
        R.phase('audit', review)
        outcome['partial_audit'] = P.read(P.OUT / 'partial_record_audit.json')
    except Exception:
        outcome['partial_audit_error'] = traceback.format_exc()
    try:
        R.Parent.Resources.require_available()
        R.phase('sync', review)
        receipt = R.Parent.validate_backup()
        P.save(DOC / 'EVIDENCE_REMOTE_RECEIPT.json', receipt)
        outcome['backup'] = receipt
    except Exception:
        outcome['backup_error'] = traceback.format_exc()
    R.Parent.exited(P.UNITS.values())
    P.save(DOC / 'EVIDENCE_CLOSEOUT_RESULT.json', outcome)
    R.Parent.publish('Publish T792 partial audit and exact backup status', R.PATHS)


if __name__ == '__main__':
    {'audit': audit, 'transport': C.transport, 'prepare': prepare}[sys.argv[1]]()
