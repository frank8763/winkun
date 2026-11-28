"""T763 bounds and exact local source receipts. No historical root mutation."""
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
OUT = ROOT / 'stage/runs/t763_native_ppo_acquisition'
WEEK = ROOT / 'stage/docs/weekend_20261127_29'
DOC = WEEK / 't763'
EXT = WEEK / 'extension_until_monday'

def read(path):
    return json.loads(Path(path).read_text())

def save(path, value):
    path = Path(path)
    temp = Path(str(path) + '.writing')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

def used(path):
    return sum((Path(root) / name).stat().st_size for root, _, files in os.walk(path)
               for name in files if not (Path(root) / name).is_symlink())

def resources():
    sys.path.insert(0, str(ROOT / 'stage/experiments/t698_cross_representation_success'))
    import t698_resources
    return t698_resources.resources()

def controls():
    units = read(EXT / 'CONTROL_UNITS.json')['units']
    result = subprocess.check_output(['systemctl', '--user', 'show', *units,
                                      '-p', 'Id', '-p', 'MainPID', '-p', 'ActiveState'], text=True)
    assert result.count('ActiveState=active') == 2 and 'MainPID=0\n' not in result
    return result

def guard(preparation=False, full=False):
    auth = read(DOC / 'AUTHORIZATION.json')
    now = time.time()
    assert now < (auth['preparation_stop'] if preparation else auth['absolute_learning_stop'])
    assert not (EXT / 'USER_STOP.json').exists()
    limits = read(EXT / 'AUTHORIZATION.json')['limits']
    own = used(OUT)
    assert own < auth['reserved']['max_bytes']
    assert used(ROOT / 'stage/runs') - own + auth['reserved']['max_bytes'] + limits['margin_bytes'] < limits['admission_bytes']
    assert used(ROOT / 'stage/runs') < limits['hard_bytes']
    assert shutil.disk_usage(ROOT).free > limits['free_min_bytes']
    controls()
    while True:
        try:
            resources()
            break
        except AssertionError as error:
            if not isinstance(error.args[0], tuple) or not str(error.args[0][0]).startswith('Phase physical CPU overlap'):
                raise
            assert time.time() < (auth['preparation_stop'] if preparation else auth['absolute_learning_stop'])
            time.sleep(.5)
    if not preparation:
        assert sha(HERE/'protocol.json') == sha(OUT/'protocol.json')
        protocol = read(HERE/'protocol.json')
        assert time.time() < protocol['absolute_learning_stop']
        assert sha(HERE/'inputs.json') == protocol['input_manifest_sha256']
    if (HERE / 'inputs.json').exists():
        for path, digest, size, stamp in read(HERE / 'inputs.json'):
            st = Path(path).stat()
            assert (st.st_size, st.st_mtime_ns) == (size, stamp), path
            if full:
                assert sha(path) == digest, path

def runtime(p):
    # This is a read-only compatibility template, never launch authority.
    template = read(ROOT / 'stage/experiments/t761_shared_native_transfer/protocol.json')
    ref = template['_study_data']
    assert sha(ref['path']) == ref['sha256']
    template.update(read(ref['path']))
    template.update(p)
    template.update(out=str(OUT), stage_cpus=list(range(8, 16)), worker_log_bytes=32768,
                    failure_file_bytes=2400000, max_physics=p['max_physics'],
                    native_stop_epoch=min(p['absolute_learning_stop'],p['absolute_native_stop']), raw_sigma=[.15, .15])
    return template
