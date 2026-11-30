"""Fixed root contracts for the unattended Stage queue."""
from pathlib import Path
import json
import os
import shutil
import sys
import time
import stage1130_resources as Isolation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NIGHT = ROOT/'stage/docs/night_20261130_1201'
IDENTIFIER = os.environ.get('STAGE_NIGHT_JOB', 't782')
assert IDENTIFIER in ('t782', 't783', 't784', 't785')
DOC = ROOT/'stage/docs/day_20261130'/IDENTIFIER
OUT = ROOT/'stage/runs'/f'{IDENTIFIER}_overnight'
sys.path.insert(0, str(ROOT/'stage/experiments/t779_aprime_feedback'))
import t779_common as Parent

read, save, sha, used = Parent.read, Parent.save, Parent.sha, Parent.used
exited, CACHE = Parent.exited, Parent.CACHE
_last_check = 0.


def resources():
    return Isolation.require_available()


def guard(*args):
    global _last_check
    assert time.time() < float(os.environ['STAGE_NIGHT_ACTION_STOP']), 'Fixed action stop'
    if time.monotonic() - _last_check > 5:
        resources()
        _last_check = time.monotonic()


def resources_and_space():
    resources()
    a = read(DOC/'AUTHORIZATION.json')
    total, own = used(ROOT/'stage/runs'), used(OUT)
    assert own <= a['own_bytes']
    assert total < a['global_hard_bytes']
    assert total - own + a['own_bytes'] + 128*2**20 < a['admission_bytes']
    assert shutil.disk_usage(ROOT).free > 40*2**30


def verify_inputs():
    registered = read(DOC/'REGISTERED.json')
    assert sha(DOC/'AUTHORIZATION.json') == registered['authorization_sha256']
    assert sha(DOC/'INPUT_MANIFEST.json') == registered['input_manifest_sha256']
    for name, row in read(DOC/'INPUT_MANIFEST.json').items():
        path = Path(name)
        st = path.stat()
        assert [st.st_size, st.st_mtime_ns] == row['stat'] and sha(path) == row['sha256'], name


def protocol():
    p=dict(Parent.protocol(), **read(DOC/'AUTHORIZATION.json'))
    derived=DOC/'DERIVED_INPUT.json'
    if derived.exists():
        learned=read(derived)['learned']
        assert sha(Path(learned['path']))==learned['sha256']
        p['learned']=learned
    return p
