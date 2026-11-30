"""Frozen old-policy takeover on two predeclared training-side starts."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT/'stage/runs'
OUT = RUNS/'t789_recovery_qualification'
NIGHT = ROOT/'stage/docs/night_20261130_1201'
DOC = ROOT/'stage/docs/day_20261130/t789'
DESIGN = DOC/'PROTOCOL.md'
T786 = DOC.parent/'t786'
TASKS = ('dev_task6_20','dev_task6_23')
LIMIT = 5*2**20
SLOT = 512*1024
SECONDS = dict(main=180,audit=30,sync=90)
TOTAL = 345
UNITS = {mode:f'stage-night-t789-{mode}.service' for mode in SECONDS}
SUPERVISOR = 'stage-night-t789-supervisor.service'
APPROVAL = '同意，预检通过后启动'
MODEL = '2ce98eb607d9806ba9aa497e1d98b3b69ed869ccd7196051aad2d34d656fb45c'
SOURCES = {
    'dev_task6_20':'c3fbb73cfcc084a7d602ad777b1a6358b5ae7c12d1930d653ea39daef5e84602',
    'dev_task6_23':'009bec3b7c41147b446c642b0d68d676ec3d2b404923580880d69a392f811430',
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path,data):
    with Path(path).open('x') as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')


def inputs():
    design = T786/'OLD_RETENTION_PANEL.json'
    assert sha(design.read_bytes()) == '2838b6420157fe22d6801524845cf183537b90f6eda34f659d253d5226504588'
    panel = read(design)
    assert set(TASKS).isdisjoint(r['id'] for r in panel['rows'])
    assert set(TASKS) <= set(panel['excluded_ids'])
    assert panel['candidate']['sha256'] == MODEL
    for key in ('candidate','base_actor','job_dictionary','baseline_contract','t786_result'):
        entry = panel[key]
        assert sha((ROOT/entry['path']).read_bytes()) == entry['sha256']
    candidates = read(ROOT/panel['job_dictionary']['path'])
    jobs = {job['id']:job for job in candidates['evaluation_jobs']}
    refs = {row['task_id']:row for row in read(ROOT/panel['baseline_contract']['path'])['reference_rows']}
    rows = []
    for task in TASKS:
        ref = refs[task]
        assert ref['source_policy'] == panel['base_policy_hash'] and ref['sha256'] == SOURCES[task]
        assert sha(Path(ref['source_path']).read_bytes()) == SOURCES[task]
        job = jobs[task]
        assert task in candidates['before_success_ids'] and job['case']['step_cap']==23334
        reset = Path(job['exact_snapshot'])
        assert reset.is_file()
        rows.append(dict(id=task,job=job,reference=ref,reset_sha256=sha(reset.read_bytes())))
    return dict(checkpoint=panel['candidate'], base_actor=panel['base_actor'], tasks=rows)


def load_locked():
    registered = read(DOC/'AUTHORIZATION.json')
    locked = DOC/'INPUTS.json'
    assert sha(locked.read_bytes()) == registered['inputs_sha256']
    current = inputs()
    assert current == read(locked)
    return current
