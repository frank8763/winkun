"""Read-only verification of the locked two-start screen."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT/'stage/runs'
OUT = RUNS/'t790_forgetting_screen'
NIGHT = ROOT/'stage/docs/night_20261130_1201'
DOC = ROOT/'stage/docs/day_20261130/t790'
PLAN = DOC.parent/'t789'
DESIGN = PLAN/'NEXT_FORGETTING_PROTOCOL.md'
MANIFEST = PLAN/'NEXT_FORGETTING_PANEL.json'
MANIFEST_SHA = '190b2323881c665f7565638fe7faccd19fcdf60eef88157334b43c162dcdd87d'
TASKS = ('dev_task6_03','dev_task6_25')
LIMIT = 4 * 2**20
SLOT = 512*1024
SECONDS = dict(main=135,audit=20,sync=60)
TOTAL = 260
UNITS = {mode:f'stage-night-t790-{mode}.service' for mode in SECONDS}
SUPERVISOR = 'stage-night-t790-supervisor.service'
APPROVAL = '同意，准备好就启动'


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    with Path(path).open('x') as file:
        json.dump(data,file,indent=2,ensure_ascii=False,allow_nan=False)
        file.write('\n')


def check_file(item):
    path = ROOT/item['path']
    assert sha(path.read_bytes()) == item['sha256'], path
    return path


def inputs():
    assert sha(MANIFEST.read_bytes()) == MANIFEST_SHA
    lock = read(MANIFEST)
    assert tuple(r['id'] for r in lock['rows']) == TASKS
    assert set(TASKS).isdisjoint(lock['excluded_ids']) and 'dev_task6_00' in lock['excluded_ids']
    for source in [*lock['sources'],lock['candidate'],lock['base_actor']]:
        check_file(source)
    rows = []
    for row in lock['rows']:
        assert row['id'] == min(row['eligible_ids']) and row['library_role'] == 'training_side_only'
        ref = check_file(row['reference'])
        snap = check_file(row['reset_snapshot'])
        job = dict(row['job'],exact_snapshot=str(snap),initial_contract=row['initial_contract'])
        assert job['case']['step_cap']==23334
        rows.append(dict(id=row['id'],job=job,reference=dict(source_path=str(ref))))
    return dict(checkpoint=lock['candidate'],base_actor=lock['base_actor'],tasks=rows)
