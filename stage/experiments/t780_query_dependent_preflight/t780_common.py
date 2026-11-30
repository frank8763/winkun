"""T780 fixed offline bounds and read-only Stage dependencies."""
from pathlib import Path
import os
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DOC = ROOT/'stage/docs/day_20261130/t780'
OUT = ROOT/'stage/runs/t780_query_dependent_preflight'
sys.path.insert(0, str(ROOT/'stage/experiments/t779_aprime_feedback'))
import t779_common as Parent

read, save, sha, used = Parent.read, Parent.save, Parent.sha, Parent.used
exited, resources, CACHE = Parent.exited, Parent.resources, Parent.CACHE
CAPS = dict(main=130, audit=130, sync=90)


def guard(*args):
    assert time.time() < float(os.environ['T780_ACTION_STOP']), 'T780 fixed cutoff'


def verify_inputs():
    reg = read(DOC/'REGISTERED.json')
    assert sha(DOC/'AUTHORIZATION.json') == reg['authorization_sha256']
    assert sha(DOC/'INPUT_MANIFEST.json') == reg['input_manifest_sha256']
    assert sha(DOC/'RECOVERY_INPUT_MANIFEST.json') == read(DOC/'RECOVERY.json')['input_manifest_sha256']
    for name, row in read(DOC/'RECOVERY_INPUT_MANIFEST.json').items():
        st = Path(name).stat()
        assert [st.st_size, st.st_mtime_ns] == row['stat'] and sha(name) == row['sha256'], name


def resources_and_space():
    resources()
    a = read(DOC/'AUTHORIZATION.json')
    total, own = used(ROOT/'stage/runs'), used(OUT)
    assert own <= a['own_bytes'] and total < a['global_hard_bytes']
    assert total-own+a['own_bytes']+128*2**20 < a['admission_bytes']
    assert shutil.disk_usage(ROOT).free > 40*2**30


def protocol():
    return dict(Parent.protocol(), **read(DOC/'AUTHORIZATION.json'))
