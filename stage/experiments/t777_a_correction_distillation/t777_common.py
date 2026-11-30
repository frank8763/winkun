"""Bounded offline diagnostic control and local paths."""
import os
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DOC = ROOT/'stage/docs/day_20261130/t777'
OUT = ROOT/'stage/runs/t777_a_correction_distillation'
PARENT = DOC.parent/'t776'
sys.path.insert(0, str(ROOT/'stage/experiments/t773_recovery_transfer'))
sys.path.insert(0, str(ROOT / 'stage/experiments/t775_a_second_decision'))
sys.path.insert(0, str(ROOT/'stage/experiments/t776_a_sustained_feedback'))
import t776_common as Parent

read, save, sha, used = Parent.read, Parent.save, Parent.sha, Parent.used
exited, resources = Parent.exited, Parent.resources
CACHE = Parent.CACHE
CAPS = dict(preflight=35,main=180,audit=110,sync=90)


def verify_inputs():
    reg = read(DOC/'REGISTERED.json')
    assert sha(DOC/'AUTHORIZATION.json') == reg['authorization_sha256']
    manifest = DOC/'INPUT_MANIFEST.json'
    assert sha(manifest) == reg['input_manifest_sha256']
    for name,row in read(manifest).items():
        path = Path(name)
        st = path.stat()
        assert [st.st_size,st.st_mtime_ns] == row['stat'] and sha(path)==row['sha256'],name


def resources_and_space():
    resources()
    a = read(DOC/'AUTHORIZATION.json')
    total, own = used(ROOT/'stage/runs'), used(OUT)
    assert own<=a['own_bytes'] and total<a['global_hard_bytes']
    assert total-own+a['own_bytes']+128*2**20<a['admission_bytes']
    assert shutil.disk_usage(ROOT).free>40*2**30


def guard(mode=None):
    assert time.time()<float(os.environ['T777_ACTION_STOP'])


def protocol():
    parent=Parent.protocol()
    return dict(parent,**read(DOC/'AUTHORIZATION.json'))
