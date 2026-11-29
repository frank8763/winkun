"""Bounded transfer of this study's retained originals after actual exit."""
import importlib.util
import time
import traceback
import t765_common as C


def main():
    folder = C.DOC / 'evidence_sync'
    spec = importlib.util.spec_from_file_location(
        't765_evidence_backup', C.ROOT / 'stage/experiments/completed_run_sync/sync.py')
    library = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(library)
    library.DOC = folder
    library.TAG = 'stage-t765-success-consolidation-2026-11-29'

    def guard():
        assert time.time() < C.read(folder / 'AUTHORIZATION.json')['transport_stop']
        assert not (C.EXT / 'USER_STOP.json').exists()
        units = [unit for unit in C.read(C.WEEK / 'REGISTERED_UNITS.json')['units']
                 if unit != 'stage-t765-evidence-sync.service']
        raw = C.subprocess.check_output(
            ['systemctl', '--user', 'show', *units, '-pMainPID', '-pActiveState'], text=True)
        assert raw.count('MainPID=0') == len(units)
        assert raw.count('ActiveState=inactive')+raw.count('ActiveState=failed') == len(units)

    def inventory():
        guard()
        rows = []
        for path in sorted(C.OUT.rglob('*')):
            if not path.is_file() or path.is_symlink() or path.suffix in ['.lock', '.pyc']:
                continue
            stat = path.stat()
            rows.append(dict(path=str(path.relative_to(C.ROOT)), bytes=stat.st_size,
                             mtime_ns=stat.st_mtime_ns, sha256=library.file_sha(path), prior_verified=False))
        library.save(folder / 'INVENTORY.json', dict(epoch=time.time(), files=rows,
                                                    originals_deleted=0, scope='T765 originals'))
        return rows

    library.guard = guard
    library.inventory = inventory
    request = library.request

    def retry(method, url, *args, **kwargs):
        attempts = 3 if method == 'GET' else 1
        for attempt in range(attempts):
            guard()
            try:
                return request(method, url, *args, **kwargs)
            except (OSError, TimeoutError):
                if attempt+1 == attempts:
                    raise
                time.sleep(1+attempt)

    library.request = retry
    try:
        library.main()
    except BaseException:
        library.save(folder / 'FAILURE.json', dict(
            epoch=time.time(), error=traceback.format_exc(), originals_deleted=0,
            original_fixed_stop=C.read(folder / 'AUTHORIZATION.json')['transport_stop']))
        raise


if __name__ == '__main__':
    main()
