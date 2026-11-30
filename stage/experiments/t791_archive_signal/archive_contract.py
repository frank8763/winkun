"""Locked eight-trace archive-only comparison."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT/'stage/runs'
OUT = RUNS/'t791_archive_signal'
NIGHT = ROOT/'stage/docs/night_20261130_1201'
DOC = ROOT/'stage/docs/day_20261130/t791'
PLAN = DOC.parent/'t790'
DESIGN = PLAN/'ARCHIVE_SIGNAL_PROTOCOL.md'
MANIFEST = PLAN/'ARCHIVE_SIGNAL_INPUTS.json'
MANIFEST_SHA = 'cab02552e02b25eb7c422858abed98ee04a838f7656eb7774f25a7db184abb85'
TASKS = ('dev_task6_04','dev_task7_14')
LIMIT = 2**20
SECONDS = dict(main=20,audit=20,sync=60)
TOTAL = 130
UNITS = {mode:f'stage-night-t791-{mode}.service' for mode in SECONDS}
SUPERVISOR = 'stage-night-t791-supervisor.service'
APPROVAL = '我现在要回去了，我叫你开启通宵的实验怎么还不开启？老桂的'


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    with Path(path).open('x') as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')


def check(entry):
    path = ROOT/entry['path']
    assert sha(path.read_bytes())==entry['sha256'],path
    if 'bytes' in entry:
        assert path.stat().st_size==entry['bytes']
    return path


def inputs():
    assert sha(MANIFEST.read_bytes())==MANIFEST_SHA
    manifest = read(MANIFEST)
    assert tuple(r['id'] for r in manifest['tasks'])==TASKS
    assert set(TASKS).isdisjoint(manifest['excluded_ids']) and 'dev_task6_00' in manifest['excluded_ids']
    assert manifest['native']==manifest['optimizer']==0 and manifest['decisions_per_episode']==100
    for key in ('candidate','base_actor','support_index','exclusion_source'):
        check(manifest[key])
    for row in manifest['tasks']:
        assert row['id']==min(row['eligible_pool'])
        for key in ('nominal_reference','independent_audit','case_index'):
            check(row[key])
        assert read(ROOT/row['independent_audit']['path'])['state']=='PASS'
        assert len({tuple(t['distinct_seed']) for t in row['samples']})==4
        assert sum(t['outcome']=='SAFE_GOAL' for t in row['samples'])==2
        for trace in row['samples']:
            assert trace['decisions']>=100
            check(trace['original'])
            check(trace['exact_replay'])
    return manifest
