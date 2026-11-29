"""Bounds and immutable inputs for one success-consolidation experiment."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'stage/runs/t765_success_consolidation'
WEEK = ROOT / 'stage/docs/weekend_20261127_29'
DOC = WEEK / 't765'
EXT = WEEK / 'extension_until_monday'


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.writing')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def used(path):
    return sum((Path(folder) / name).stat().st_size
               for folder, _, names in os.walk(path) for name in names
               if not (Path(folder) / name).is_symlink())


def resources():
    sys.path.insert(0, str(ROOT / 'stage/experiments/t698_cross_representation_success'))
    import t698_resources
    return t698_resources.resources()


def controls():
    units = read(EXT / 'CONTROL_UNITS.json')['units']
    result = subprocess.check_output(
        ['systemctl', '--user', 'show', *units, '-pId', '-pMainPID', '-pActiveState'], text=True)
    entries = []
    for block in result.strip().split('\n\n'):
        row = dict(line.split('=', 1) for line in block.splitlines())
        assert row['ActiveState'] == 'active' and int(row['MainPID']) > 0
        process = Path('/proc') / row['MainPID']
        assert (process / 'cgroup').read_text().strip().endswith('/' + row['Id'])
        row['start_ticks'] = (process / 'stat').read_text().rsplit(')', 1)[1].split()[19]
        entries.append(row)
    assert len(entries) == 2
    return entries


def guard(preparation=False, full=False):
    authorization = read(DOC / 'AUTHORIZATION.json')
    stop = authorization['preparation_stop' if preparation else 'absolute_learning_stop']
    assert time.time() < stop
    assert not (EXT / 'USER_STOP.json').exists()
    limits = read(EXT / 'AUTHORIZATION.json')['limits']
    own = used(OUT)
    assert own < authorization['reserved']['max_bytes']
    total = used(ROOT / 'stage/runs')
    assert total - own + authorization['reserved']['max_bytes'] + limits['margin_bytes'] < limits['admission_bytes']
    assert total < limits['hard_bytes'] and shutil.disk_usage(ROOT).free > limits['free_min_bytes']
    controls()
    while True:
        try:
            resources()
            break
        except AssertionError as error:
            assert error.args and isinstance(error.args[0], tuple)
            assert str(error.args[0][0]).startswith('Phase physical CPU overlap')
            assert time.time() < stop
            time.sleep(.5)
    if (HERE / 'inputs.json').exists():
        for name, digest, size, stamp in read(HERE / 'inputs.json'):
            stat = Path(name).stat()
            assert (stat.st_size, stat.st_mtime_ns) == (size, stamp), name
            if full:
                assert sha(name) == digest, name


def runtime(protocol):
    template = read(ROOT / 'stage/experiments/t761_shared_native_transfer/protocol.json')
    reference = template['_study_data']
    assert sha(reference['path']) == reference['sha256']
    template.update(read(reference['path']))
    template.update(protocol)
    template.update(out=str(OUT), stage_cpus=list(range(8, 16)), worker_log_bytes=32768,
                    failure_file_bytes=430000, raw_sigma=[.15, .15],
                    native_stop_epoch=protocol['absolute_native_stop'])
    return template
