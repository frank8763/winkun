"""Upload only new T767 diagnostic originals with inherited strong readback."""
from pathlib import Path
import importlib.util
import json
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
WEEK = ROOT / 'stage/docs/weekend_20261127_29'
OUT = ROOT / 'stage/runs/t767_joint_success_replay'
DOC = WEEK / 't767/evidence_sync'


def read(path):
    return json.loads(Path(path).read_text())


def main():
    spec = importlib.util.spec_from_file_location('t767_backup', ROOT / 'stage/experiments/completed_run_sync/sync.py')
    library = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(library)
    library.DOC = DOC
    library.TAG = 'stage-t767-joint-success-replay-2026-11-29'

    def guard():
        assert time.time() < read(DOC / 'AUTHORIZATION.json')['transport_stop']
        assert not (WEEK / 'extension_until_monday/USER_STOP.json').exists()
        units = [u for u in read(WEEK / 'REGISTERED_UNITS.json')['units'] if u != 'stage-t767-evidence-sync.service']
        text = subprocess.check_output(['systemctl', '--user', 'show', *units, '-pMainPID', '-pActiveState'], text=True)
        assert text.count('MainPID=0') == len(units)
        assert text.count('ActiveState=inactive') + text.count('ActiveState=failed') == len(units)

    def inventory():
        guard()
        files = []
        for path in sorted(OUT.rglob('*')):
            if not path.is_file() or path.is_symlink() or path.suffix in ['.lock', '.pyc']:
                continue
            stat = path.stat()
            files.append(dict(path=str(path.relative_to(ROOT)), bytes=stat.st_size,
                         mtime_ns=stat.st_mtime_ns, sha256=library.file_sha(path), prior_verified=False))
        library.save(DOC / 'INVENTORY.json', dict(epoch=time.time(), files=files, originals_deleted=0, scope='T767 originals only'))
        return files

    library.guard = guard
    library.inventory = inventory
    request = library.request

    def retry(method, url, *args, **kwargs):
        for attempt in range(3 if method == 'GET' else 1):
            guard()
            try:
                return request(method, url, *args, **kwargs)
            except (OSError, TimeoutError):
                if method != 'GET' or attempt == 2:
                    raise
                time.sleep(1+attempt)

    library.request = retry
    try:
        library.main()
    except BaseException:
        library.save(DOC / 'FAILURE.json', dict(epoch=time.time(), error=traceback.format_exc(),
            originals_deleted=0, partial_assets_preserved=True,
            original_fixed_stop=read(DOC / 'AUTHORIZATION.json')['transport_stop']))
        raise


if __name__ == '__main__':
    main()
