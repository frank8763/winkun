"""Sealed T787 old-task counterfactual. Read-only input qualification."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT / 'stage/runs'
OUT = RUNS / 't788_retention_windows'
NIGHT = ROOT / 'stage/docs/night_20261130_1201'
DOC = ROOT / 'stage/docs/day_20261130/t788'
PREVIOUS = DOC.parent / 't787'
DESIGN = PREVIOUS / 'DEV_TASK6_00_WINDOW_PROTOCOL.md'
SCHEDULE = {'10': ((35,55),), '01': ((123,143),), '11': ((35,55),(123,143))}
TASK = 'dev_task6_00'
LIMIT = 3 * 2**20
SLOT = 512 * 1024
SECONDS = dict(main=120, audit=20, sync=60)
UNITS = {mode: f'stage-night-t788-{mode}.service' for mode in SECONDS}
SUPERVISOR = 'stage-night-t788-supervisor.service'


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    with Path(path).open('x') as file:
        json.dump(data,file,indent=2,ensure_ascii=False,allow_nan=False)
        file.write('\n')


def checked(entry):
    path = ROOT / entry['path']
    assert sha(path.read_bytes()) == entry['sha256'], path
    return path


def inputs():
    panel_path = DOC.parent / 't786/OLD_RETENTION_PANEL.json'
    assert sha(panel_path.read_bytes()) == '2838b6420157fe22d6801524845cf183537b90f6eda34f659d253d5226504588'
    assert sha(DESIGN.read_bytes()) == 'aad35e8160ca4f43590fb8c1f7c860bdaeed08ca78b9875d1e2a733655bc565d'
    panel = read(panel_path)
    row = panel['rows'][0]
    assert row['id'] == TASK and row['job']['case']['step_cap'] == 23334 and row['fullfield_decision_boundary_m'] is None
    audit = read(PREVIOUS / 'RESULTS.json')
    assert audit['independent_audit'] and audit['results']['confirmed_first_loss'] == TASK
    control = audit['results']['paired_rows'][0]
    repeat = audit['results']['first_loss_replay']
    assert control['physics'] == repeat['physics'] == 14233 and control['collision'] and repeat['exact']
    assert sha((RUNS/'t787_old_retention'/control['record']).read_bytes()) == control['sha256'] == repeat['sha256']
    assert (RUNS/'t787_old_retention'/repeat['record']).read_bytes() == (RUNS/'t787_old_retention'/control['record']).read_bytes()
    assert read(PREVIOUS/'EVIDENCE_REMOTE_RECEIPT.json')['state'] == 'FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED'
    for entry in (panel['job_dictionary'], row['reference'], row['reset_snapshot'], panel['candidate'], panel['base_actor']):
        checked(entry)
    return panel, row, control
