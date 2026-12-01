"""Finish the audited sector2 archive within the unused transport budget."""
from pathlib import Path
import sys
import time

import drive_steer_2x2 as round_run
import transport

parent = round_run.parent
DOC = round_run.DOC / 'backup_recovery'
UNIT = 'stage-t502-sector2-drive-steer-sync-recovery.service'
read, save, sha = round_run.read, round_run.save, round_run.sha
ENTRY = Path(__file__).resolve()
PATHS = [p.relative_to(round_run.field.ROOT) for p in (DOC, ENTRY)]


def sources():
    return {str(path.relative_to(round_run.field.ROOT)): sha(path) for path in
            (ENTRY, Path(transport.__file__),
             round_run.field.ROOT / 'stage/experiments/completed_run_sync/sync.py',
             round_run.DOC / 'evidence_sync/INVENTORY.json')}


def run():
    assert UNIT in Path('/proc/self/cgroup').read_text().split('/')[-1]
    assert sources() == read(DOC / 'SOURCE_LOCK.json')
    transport.C.DOC, transport.C.OUT = DOC, round_run.OUT
    transport.C.IDENTIFIER = 't502-sector2-drive-steer-2x2-dec01'
    def guard(units):
        parent.Resources.require_available()
        parent.exited(units)
    transport.C.exited = guard
    transport.main()


def recover():
    assert not DOC.exists()
    parent.exited([round_run.SUP, *round_run.UNITS.values(), UNIT])
    parent.Resources.require_available()
    assert read(round_run.DOC / 'RESULTS.json')['audit_pass']
    assert not read(round_run.DOC / 'CLOSURE.json')['backup_complete']
    prior = read(round_run.DOC / 'ACTUAL_SYNC_EXIT.json')
    inventory = read(round_run.DOC / 'evidence_sync/INVENTORY.json')
    failure = read(round_run.DOC / 'evidence_sync/FAILURE.json')
    assert prior['Result'] == 'exit-code' and failure['counts'] == [0, 0]
    assert 'UNEXPECTED_EOF_WHILE_READING' in failure['error']
    assert prior['observed_s'] + 85 <= round_run.LIMITS['sync']
    assert time.time() + 120 < round_run.field.ALL_STOP
    for row in inventory['files']:
        path = round_run.field.ROOT / row['path']
        assert path.stat().st_size == row['bytes'] and sha(path) == row['sha256']
    parent.DOC = DOC
    save(DOC / 'AUTHORIZATION.json', dict(units=round_run.UNITS, own_bytes=round_run.OWN,
         recovery_unit=UNIT, transport_budget_s=85, previous_observed_s=prior['observed_s'],
         initial_transport_stop=read(round_run.DOC / 'evidence_sync/AUTHORIZATION.json')['transport_stop'],
         all_stop=round_run.field.ALL_STOP, native=0, optimizer=0))
    save(DOC / 'SOURCE_LOCK.json', sources())
    save(DOC / 'evidence_sync/INVENTORY.json', inventory)
    parent.publish('Register transport-only recovery using the remaining sector2 budget', PATHS)
    end = time.time() + 85
    save(DOC / 'evidence_sync/AUTHORIZATION.json', dict(unit=UNIT, transport_stop=end))
    launched = parent.start(UNIT, end-time.time(), '15', '15', '512M',
                            ['/usr/bin/python3', str(ENTRY), 'run'], 'sync',
                            {'NO_PROXY': '*', 'no_proxy': '*', 'STAGE_NIGHT_ACTION_STOP': end})
    try:
        parent.wait(UNIT, launched, end, 'sync')
        receipt = parent.validate_backup()
        assert receipt['paths'] == len(inventory['files'])
        save(DOC / 'EVIDENCE_REMOTE_RECEIPT.json', receipt)
    finally:
        parent.exited([UNIT])
        parent.publish('Publish sector2 transport recovery and restore receipts', PATHS)


if __name__ == '__main__':
    {'recover': recover, 'run': run}[sys.argv[1]]()
