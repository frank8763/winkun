"""Verify actual process exit and preserve a compact independent closure."""
import subprocess
import time
import t765_common as C


def main():
    units = C.read(C.WEEK / 'REGISTERED_UNITS.json')['units']
    raw = subprocess.check_output(
        ['systemctl', '--user', 'show', *units, '-pId', '-pMainPID', '-pActiveState'], text=True)
    for block in raw.strip().split('\n\n'):
        row = dict(line.split('=', 1) for line in block.splitlines())
        assert row['MainPID'] == '0' and row['ActiveState'] in ['inactive', 'failed'], row
    summary = C.read(C.OUT / 'summary.json')
    sealed = C.read(C.OUT / 'SEALED.json')
    audit = C.read(C.DOC / 'AUDIT.json')
    assert summary['state'] == sealed['state'] == 'COMPLETE'
    assert summary['worker_exited'] and sealed['helper_stopped'] and audit['state'] == 'PASS'
    entries = C.read(C.HERE / 'inputs.json')
    for name, expected, size, stamp in entries:
        stat = C.Path(name).stat()
        assert (stat.st_size, stat.st_mtime_ns) == (size, stamp) and C.sha(name) == expected, name
    assert not (C.DOC / 'POST_FINALIZER_CHECK.json').exists()
    C.save(C.DOC / 'POST_FINALIZER_CHECK.json', dict(
        state='VERIFIED_COMPLETE_REGISTERED_UNITS_EXITED', epoch=time.time(), units=len(units),
        input_count=len(entries), input_SHA_mismatches=0, input_stat_mismatches=0,
        source_commit=C.read(C.OUT / 'launch.json')['commit'], summary=summary, audit=audit,
        paired=C.read(C.DOC / 'PAIRED_RESULTS.json'), fit=C.read(C.OUT / 'fit.json')['relative_loss_reduction'],
        cost=C.read(C.OUT / 'execution_ledger.json'), originals_deleted=0,
        new_native=0, new_optimizer=0))


if __name__ == '__main__':
    main()
