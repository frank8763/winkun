"""Freeze the qualified corpus, dependencies and protocol before one main launch."""
import subprocess
import time
import t765_common as C


def main():
    C.guard(preparation=True)
    assert C.read(C.DOC / 'PREFLIGHT.json')['state'] == 'PASS'
    assert C.read(C.DOC / 'SOURCE_QUALIFICATION.json')['state'] == 'PASS'
    assert not (C.OUT / 'protocol.json').exists()
    units = C.read(C.WEEK / 'REGISTERED_UNITS.json')['units']
    for unit in units:
        output = subprocess.check_output(
            ['systemctl', '--user', 'show', unit, '-pMainPID', '-pActiveState'], text=True)
        assert 'MainPID=0' in output
        assert 'ActiveState=inactive' in output or 'ActiveState=failed' in output
    protocol = C.read(C.HERE / 'prepared.json')
    assert time.time()+4500+1200+60 < protocol['absolute_learning_stop']
    authorization = C.read(C.DOC / 'AUTHORIZATION.json')
    authorization['state'] = 'REGISTERED_PREFLIGHT_PASS'
    C.save(C.DOC / 'AUTHORIZATION.json', authorization)
    prior = C.read(C.ROOT / 'stage/experiments/t761_shared_native_transfer/inputs.json')
    files = {name: digest for name, digest, *_ in prior}
    source_folders = [C.HERE, C.ROOT / 'stage/experiments/t764_correlated_ppo']
    for folder in source_folders:
        for path in folder.glob('*.py'):
            files[str(path)] = C.sha(path)
    paths = [C.HERE / 'prepared.json', C.DOC / 'AUTHORIZATION.json',
             C.DOC / 'PREFLIGHT.json', C.DOC / 'SOURCE_QUALIFICATION.json',
             C.DOC / 'METHOD_CONTRACT.md', C.EXT / 'AUTHORIZATION.json',
             C.ROOT / 'stage/experiments/weekend_20261127_29_restart/monday_deadline.py',
             C.ROOT / 'stage/experiments/t764_correlated_ppo/protocol.json',
             C.ROOT / 'stage/runs/t764_correlated_ppo/rows.json',
             C.WEEK / 't763/POST_FINALIZER_CHECK.json', C.WEEK / 't764/POST_FINALIZER_CHECK.json']
    for entry in protocol['successful_records']:
        paths.extend([C.Path(entry['path']), C.Path(entry['model_ref']['path'])])
    paths.append(C.ROOT / 'stage/runs/t763_native_ppo_acquisition/rows.json')
    for path in paths:
        files[str(path)] = C.sha(path)
    entries = []
    for name, expected in sorted(files.items()):
        assert C.sha(name) == expected, name
        stat = C.Path(name).stat()
        entries.append([name, expected, stat.st_size, stat.st_mtime_ns])
    C.save(C.HERE / 'inputs.json', entries)
    protocol['input_manifest_sha256'] = C.sha(C.HERE / 'inputs.json')
    protocol['registration_epoch'] = time.time()
    C.save(C.HERE / 'protocol.json', protocol)
    C.save(C.OUT / 'protocol.json', protocol)
    C.guard(full=True)
    C.save(C.DOC / 'REGISTERED.json', dict(
        state='REGISTERED_NOT_LAUNCHED', epoch=time.time(), input_count=len(entries),
        input_SHA_mismatches=0, preflight_native=0, preparation_Actor_each=2,
        preparation_Value_each=0, combined_conservative=authorization['combined_conservative'],
        storage_admission_remaining=C.read(C.EXT / 'AUTHORIZATION.json')['limits']['admission_bytes']
        -C.used(C.ROOT / 'stage/runs')+C.used(C.OUT)-authorization['reserved']['max_bytes']-134217728))


if __name__ == '__main__':
    main()
