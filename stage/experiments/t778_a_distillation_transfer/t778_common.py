"""Immutable inputs, elapsed-time bounds, and Stage resource checks."""
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DOC = ROOT / 'stage/docs/day_20261130/t778'
OUT = ROOT / 'stage/runs/t778_a_distillation_transfer'
PREVIOUS = DOC.parent / 't777'
PROTOCOL = ROOT / 'stage/runs/t703_projected_local/protocol.json'
CACHE = ROOT / 'stage/runs/t699_matched_value/DATA.pt.gz'
sys.path.insert(0, str(ROOT / 'stage/experiments/t769_overlap_support_native'))
sys.path.insert(0, str(ROOT / 'stage/experiments/t771_sustained_feedback'))
sys.path.insert(0, str(ROOT / 'stage/experiments/t772_autonomous_recovery'))
for dependency in ('t773_recovery_transfer','t775_a_second_decision','t776_a_sustained_feedback','t777_a_correction_distillation'):
    sys.path.insert(0,str(ROOT/'stage/experiments'/dependency))
from t769_common import exited, read, resources, save, sha, used

CAPS = dict(preflight=45, main=240, audit=40, sync=100)
_last = 0.0


def guard(mode, full=False):
    global _last
    end = float(os.environ['T778_ACTION_STOP'])
    assert time.time() < end, ('fixed deadline', mode)
    if not full and time.monotonic() - _last < 5:
        return
    a = read(DOC / 'AUTHORIZATION.json')
    own, total = used(OUT), used(ROOT / 'stage/runs')
    assert own <= a['own_bytes'] and total < a['global_hard_bytes']
    assert total - own + a['own_bytes'] + 128 * 2**20 < a['admission_bytes']
    assert shutil.disk_usage(ROOT).free > 40 * 2**30
    resources()
    manifest = DOC / 'INPUT_MANIFEST.json'
    reg = read(DOC / 'REGISTERED.json')
    assert sha(manifest) == reg['input_manifest_sha256']
    assert sha(DOC / 'AUTHORIZATION.json') == reg['authorization_sha256']
    for name, row in read(manifest).items():
        st = Path(name).stat()
        assert [st.st_size, st.st_mtime_ns] == row['stat'], name
        if full:
            assert sha(name) == row['sha256'], name
    _last = time.monotonic()


def protocol():
    p = read(PROTOCOL)
    for key in ('_input_manifest', 'inputs', 'input_stats'):
        p.pop(key, None)
    return dict(p, **read(DOC / 'AUTHORIZATION.json'))
