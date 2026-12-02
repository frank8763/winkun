"""Prepare and run one prospectively locked retention batch."""
import fcntl
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import multibatch_retention as engine


BASE = engine.panel.BASE
PLAN = BASE / 'MULTIBATCH_FRESH_BATCH_PROTOCOL.md'
LOCK = BASE / 'MULTIBATCH_FRESH_BATCH_LOCK.json'
DOC = BASE / 'fresh_retention_batch'
OUT = engine.P.RUNS / 't792_fresh_retention_batch'
SPEC = engine.read(LOCK)
BATCH = {key: SPEC[key] for key in ('id', 'rollouts', 'arm_eval_order')}
OLD_LOCKED_INPUTS = engine.locked_inputs


def locked_inputs():
    history = engine.read(BASE / 'multibatch_retention/CLOSURE.json')
    assert history['state'] == 'CLOSED_BOTH_BATCHES_TECHNICALLY_MISSING'
    assert history['no_restart'] and history['backup_all_failure_evidence']
    assert SPEC['execution_mode'] == 'immediate_user_supervised'
    assert SPEC['supervisor_s'] == 1020
    assert BATCH['id'] == 'batch_3' and BATCH['arm_eval_order'] == ['W', 'U', 'S', 'D']
    tasks = ['t502_field_sector0_offset1'] * 2 + ['t502_field_sector7_offset2'] * 2
    assert BATCH['rollouts'] == [[task, seed] for task, seed in zip(
        tasks, range(2026120209, 2026120213), strict=True)]
    return OLD_LOCKED_INPUTS()


def configure():
    engine.DOC, engine.OUT = DOC, OUT
    engine.ENTRY = Path(__file__).resolve()
    engine.ENGINE = Path(engine.__file__).resolve()
    engine.EXTRA_SOURCE = (PLAN, LOCK, BASE / 'multibatch_retention/CLOSURE.json')
    engine.BATCHES = [BATCH]
    engine.PREFIX = 'stage-t792-fresh-retention'
    engine.EVIDENCE_PREFIX = 't792-fresh-retention-2026-12-02'
    engine.SUPERVISOR = engine.PREFIX + '-supervisor.service'
    engine.ADMISSION = engine.SPEC['budget']['admission_base_bytes'] + SPEC['admission_delta_mib'] * 2**20
    authorization = DOC / 'AUTHORIZATION.json'
    if authorization.exists():
        current = engine.read(authorization)
        engine.LEARN_STOP, engine.ALL_STOP = current['learning_stop'], current['all_stop']
    engine.PATHS = [p.relative_to(engine.P.ROOT) for p in (
        engine.ENTRY, engine.ENGINE, PLAN, LOCK, DOC)]
    engine.locked_inputs = locked_inputs


def prepare():
    engine.preflight()
    start = time.monotonic()
    isolate = engine.isolated(time.time() + 34)
    with tempfile.TemporaryDirectory(prefix='stage-retention-write-', dir='/dev/shm') as work:
        subprocess.run([sys.executable, __file__, 'check-write', work], check=True, timeout=10)
    engine.save(DOC / 'QUALIFICATION.json', dict(
        status='ZERO_PHYSICS_QUALIFIED_PENDING_ADMISSION', isolation=isolate,
        synthetic_write_probe=dict(parser_readback=True, overwrite_refused=True),
        observed_s=time.monotonic() - start, storage=engine.storage(), source_lock=engine.source_lock(),
        native=0, physics=0, formal_updates=0))


def register(approval):
    assert approval.strip()
    assert not OUT.exists() and not (DOC / 'AUTHORIZATION.json').exists()
    with (DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        units = engine.units(BATCH)
        recovery = engine.unit(BATCH, 'sync-recovery')
        engine.parent.exited([engine.SUPERVISOR, recovery, *units.values()])
        assert not subprocess.check_output(['systemctl', '--user', 'list-units',
            '--state=active,activating', '--no-legend', '--plain', 'stage-*.service'], text=True).strip()
        pre = engine.read(DOC / 'PREFLIGHT.json')
        qualification = engine.read(DOC / 'QUALIFICATION.json')
        source = engine.source_lock()
        assert source == pre['source_lock'] == qualification['source_lock']
        assert qualification['status'] == 'ZERO_PHYSICS_QUALIFIED_PENDING_ADMISSION'
        assert locked_inputs() == engine.read(DOC / 'INPUT_CONTRACT.json')
        begin = time.time()
        stop = begin + SPEC['supervisor_s']
        learning = stop - engine.LIMITS['audit'] - engine.LIMITS['sync'] - 40
        engine.save(DOC / 'SOURCE_LOCK.json', source)
        engine.save(DOC / 'AUTHORIZATION.json', dict(
            approval=approval, budget=engine.COST, own_bytes=engine.OWN, hard_bytes=engine.panel.HARD,
            admission_bytes=engine.ADMISSION, admission_delta_mib=SPEC['admission_delta_mib'],
            storage=engine.storage(), start=begin, learning_stop=learning, native_stop=learning, all_stop=stop,
            supervisor=engine.SUPERVISOR, units=[*units.values(), recovery]))
        engine.save(DOC / BATCH['id'] / 'AUTHORIZATION.json', dict(
            units=units, transport_recovery_unit=recovery, batch=BATCH,
            own_bytes=engine.OWN, budget=engine.COST))
        engine.parent.DOC = DOC
        head = engine.parent.publish('Register fresh single-batch retention comparison', engine.PATHS)
        engine.save(DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=head, lsremote_verified=True))
        assert time.time()+800 < stop
        engine.parent.start(engine.SUPERVISOR, stop-time.time(), '15', '15', '384M',
            ['/usr/bin/python3', str(engine.ENTRY), 'supervise'], 'supervisor',
            {'STAGE_MULTIBATCH_STOP':stop})


if __name__ == '__main__':
    configure()
    mode = sys.argv[1]
    if mode == 'prepare':
        prepare()
    elif mode == 'register':
        register(sys.argv[2])
    elif mode == 'check-write':
        import numpy as np
        import recording
        engine.write_probe(Path(sys.argv[2]) / 'ZERO_PHYSICS_WRITE_PROBE.npz', recording, np)
    else:
        engine.dispatch()
