"""Resource and input contracts for the single supervised round."""
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DOC = ROOT / 'stage/docs/day_20261130/t771'
OUT = ROOT / 'stage/runs/t771_sustained_feedback'
sys.path.insert(0, str(ROOT/'stage/experiments/t769_overlap_support_native'))
from t769_common import read, save, sha, used, resources, exited

last = float('-inf')


def guard(mode, full=False):
    global last
    a = read(DOC/'AUTHORIZATION.json')
    limit = min(a['absolute_all_stop'], float(os.environ['T771_ACTION_STOP']))
    assert time.time() < limit, ('T771 action stop', mode)
    if not full and time.monotonic()-last < 5:
        return
    last = time.monotonic()
    own = used(OUT)
    total = used(ROOT/'stage/runs')
    assert own <= a['own_bytes'] and total < a['global_hard_bytes']
    assert total-own+a['own_bytes']+128*2**20 < a['admission_bytes']
    assert shutil.disk_usage(ROOT).free > 40*2**30
    resources()
    manifest = DOC/'INPUT_MANIFEST.json'
    assert sha(manifest) == read(DOC/'REGISTERED.json')['input_manifest_sha256']
    for name, row in read(manifest).items():
        path = Path(name)
        stat = path.stat()
        assert [stat.st_size,stat.st_mtime_ns] == row['stat'], name
        if full:
            assert sha(path) == row['sha256'], name
