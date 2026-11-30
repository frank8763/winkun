"""Read the preselected T786 holdback panel. Nothing here launches a runner."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT / 'stage/runs'
OUT = RUNS / 't787_old_retention'
NIGHT = ROOT / 'stage/docs/night_20261130_1201'
DOC = ROOT / 'stage/docs/day_20261130/t787'
DESIGN = DOC.parent / 't786'
PANEL = DESIGN / 'OLD_RETENTION_PANEL.json'
PANEL_SHA = '2838b6420157fe22d6801524845cf183537b90f6eda34f659d253d5226504588'
WORKER_PAIRS = ((7, 6), (5, 0), (1, 4), (3, 2))
LIMIT = 6 * 2**20
SECONDS = dict(main=240, audit=30, sync=90)
UNITS = {mode: f'stage-night-t787-{mode}.service' for mode in SECONDS}
SUPERVISOR = 'stage-night-t787-supervisor.service'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(file):
    return json.loads(Path(file).read_text())


def save(file, data):
    with Path(file).open('x') as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def verify_file(entry):
    path = ROOT / entry['path']
    assert digest(path.read_bytes()) == entry['sha256'], path
    return path


def load():
    assert digest(PANEL.read_bytes()) == PANEL_SHA
    panel = read(PANEL)
    for entry in [panel['candidate'], panel['base_actor'], panel['job_dictionary'],
                  panel['baseline_contract'], panel['t786_result'], *panel['prior_stress_sources']]:
        verify_file(entry)
    checkpoint = read(ROOT / panel['t786_result']['path'])
    assert checkpoint['independent_audit'] and checkpoint['baseline']['gained'] == panel['same_checkpoint_new_success_ids']
    remote = read(DESIGN / 'science_backup/evidence_sync/INVENTORY.json')['files']
    assert any(all(r[k] == panel['candidate'][k] for k in ('path', 'sha256')) for r in remote)
    assert read(DESIGN / 'EVIDENCE_REMOTE_RECEIPT.json')['state'] == 'FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED'
    job_dictionary = read(ROOT / panel['job_dictionary']['path'])
    jobs = {job['id']: job for job in job_dictionary['evaluation_jobs']}
    canonical = {r['task_id']: r for r in read(ROOT / panel['baseline_contract']['path'])['reference_rows']}
    keys = set()
    for row in panel['rows']:
        name = row['id']
        pool = row['eligible_ids']
        assert not set(pool).intersection(panel['excluded_ids'])
        assert name not in keys and name in pool and row['baseline_terminal'] == 'SAFE_GOAL'
        assert all(canonical[key]['source_policy'] == panel['base_policy_hash'] for key in pool)
        ordering = (lambda k: k) if 'stress' in row['stratum'] else (
            lambda k: (digest(('stage-old-retention-v1\n' + k).encode()), k))
        assert name == min(pool, key=ordering)
        baseline = canonical[name]
        assert ROOT / row['reference']['path'] == Path(baseline['source_path'])
        assert row['reference']['sha256'] == baseline['sha256']
        verify_file(row['reference'])
        snapshot = verify_file(row['reset_snapshot'])
        proposed_job = dict(row['job'], exact_snapshot=str(snapshot))
        canonical_job = jobs[name]
        if 'initial_contract' not in canonical_job:
            del proposed_job['initial_contract']
        assert canonical_job == proposed_job
        keys.add(name)
    caps = [r['job']['case']['step_cap'] for r in panel['rows']]
    assert len(keys) == 8 and sum(caps) == 260115 and sum(caps) + max(caps) == 324227
    assert sum(max(caps[a], caps[b]) for a, b in WORKER_PAIRS) == 146113
    return panel
