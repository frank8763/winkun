"""Four preselected common-noise conditions; no fitting or held-out navigation."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT / 'stage/runs'
DOC = ROOT / 'stage/docs/day_20261201/t792'
OUT = RUNS / 't792_paired_noise'
DESIGN = ROOT / 'stage/docs/day_20261130/t791/PAIRED_NOISE_PROTOCOL.md'
MANIFEST = DESIGN.with_name('PAIRED_NOISE_INPUTS.json')
MANIFEST_SHA = '647b5e1a17a4ab05d3ee2b52b7846f092c9f6bfddfb9ca368fd7048adcdfe681'
TASK = 'dev_task6_20'
LIMIT = 4 * 2**20
SLOT = 640 * 1024
SECONDS = dict(main=150, audit=20, sync=60)
TOTAL = 275
UNITS = {m: f'stage-day-t792-{m}.service' for m in SECONDS}
SUPERVISOR = 'stage-day-t792-supervisor.service'
FLAGS = {'SAFE_GOAL': [0, 1, 0], 'COLLISION': [1, 0, 0], 'TIMEOUT': [0, 0, 1]}


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def checked(row):
    path = ROOT / row['path']
    assert sha(path.read_bytes()) == row['sha256'], path
    if 'bytes' in row:
        assert path.stat().st_size == row['bytes']
    return path


def inputs():
    assert sha(MANIFEST.read_bytes()) == MANIFEST_SHA
    s = read(MANIFEST)
    assert s['id'] == TASK and s['optimizer'] == 0
    assert s['native_max'] == 5 and s['physics_max'] == 116670 and s['commands_max'] == 8
    for key in ('candidate', 't501_behavior_model', 'reset_snapshot', 'locked_exclusion_index'):
        checked(s[key])
    panel = read(checked(s['locked_exclusion_index']))
    assert TASK in panel['excluded_ids'] and TASK not in {r['id'] for r in panel['rows']}
    assert TASK != 'dev_task6_00'
    for row in s['sources']:
        checked(row)
    assert read(ROOT / 'stage/runs/t669_old_task_onpolicy_signal/audit.json')['state'] == 'PASS'
    assert [r['seed'] for r in s['seeds']] == [[66920261120, i] for i in range(4)]
    assert [r['old_terminal'] for r in s['seeds']] == ['COLLISION', 'SAFE_GOAL', 'COLLISION', 'SAFE_GOAL']
    for row in s['seeds']:
        assert checked(row['original']).read_bytes() == checked(row['audit_exact_replay']).read_bytes()
    return s


def loss_indices(rows):
    return [i for i, r in enumerate(rows) if r['old_safe'] and not r['current']['safe']]
