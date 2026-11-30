"""T786 A only. Building the contract opens archives, never the simulator."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RUNS = ROOT / 'stage/runs'
DOC = ROOT / 'stage/docs/day_20261130/t786'
OUT = RUNS / 't786_ppo_retention_baseline'
NIGHT = ROOT / 'stage/docs/night_20261130_1201'
BASE = RUNS / 't665_remaining_verification/protocol.json'
LOCK = '6c8cf7128cd096801aed3a20c672791bcfa64ca0c50cc7bf1c4e3e77bea18187'
TRAIN = ['t502_field_sector0_offset1', 't502_field_sector7_offset2']
OLD = ['dev_task6_21', 'hold_task6_06', 'dev_task6_13', 'dev_task3_00']
NEW = ['t502_field_sector2_offset1', 't502_field_sector5_offset1']
LIMIT = 15 * 2**20
SLOT = 448 * 1024


def read(path):
    return json.loads(Path(path).read_text())


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    return hash_bytes(Path(path).read_bytes())


def requests():
    training = [(name, 2026113010 + 4*k + 2*j + r)
                for k in range(4) for j, name in enumerate(TRAIN) for r in range(2)]
    return training + [(name, None) for name in OLD + NEW]


def build():
    p = read(BASE)
    assert file_sha(p['initial']['path']) == p['initial']['sha256'] == LOCK
    cases = RUNS / 't502_fullfield_probe/probe/cases.jsonl'
    fields = {r['job_id']: r for line in cases.read_text().splitlines()
              if (r := json.loads(line))['role'] == 'FROZEN_FULLFIELD24'}
    refs = {r['task_id']: r for r in read(p['reference_contract'])['reference_rows']}
    jobs = {j['id']: j for j in p['evaluation_jobs']}
    chosen = {}
    for name in TRAIN + OLD + NEW:
        job = jobs[name]
        if name in OLD:
            row = refs[name]
            assert row['source_policy'] == p['initial']['policy_hash'] and name in p['before_success_ids']
            source = row['source_path']
        else:
            row = fields[name]
            assert row['loaded_model_sha256'] == LOCK and row['complete'] and row['seed'] is None
            assert row['request']['job'] == {k:v for k,v in job.items() if k != 'initial_contract'}
            source = row['path']
        assert file_sha(source) == row['sha256']
        with np.load(source, allow_pickle=False) as a:
            flags = a['end_flags']
            assert not flags[:-1].any() and flags[-1].sum() == 1
            assert not a['ownership'].any() and not a['stochastic'].any()
            assert np.array_equal(a['actions'], a['raw_actions'].clip(-1, 1).astype('f4'))
            assert np.array_equal(a['states'][1:,117:119], a['actions'][:-1])
            assert bool(flags[-1,1]) == (name in OLD)
            if name in OLD:
                assert np.abs(a['poses'][:,:2]).max() < 7 and np.abs(a['next_poses'][:,:2]).max() < 7
            reset = dict(scene_sha256=bytes(a['scene_sha256']).hex(),
                         initial120_sha256=hash_bytes(a['states'][0].tobytes()),
                         integration_sha256=hash_bytes(a['initial_native_integration'].tobytes()),
                         goal_xy=a['task_goal_xy'].tolist())
            assert job.get('initial_contract', reset) == reset
            chosen[name] = dict(job=dict(job, initial_contract=reset), reference=source,
                                sha256=row['sha256'], reset_snapshot_sha256=file_sha(job['exact_snapshot']),
                                final_flags=flags[-1].tolist())
    physics = sum(chosen[name]['job']['case']['step_cap'] for name, _ in requests())
    assert len(requests()) == 22 and physics == 943868
    return dict(model_sha256=LOCK, t665_protocol_sha256=file_sha(BASE), tasks=chosen,
                ordered_requests=requests(), max_native=22, max_physics=physics, max_commands=28,
                actor_steps_per_role=16, value_steps_per_role=64, own_bytes=LIMIT)


def verdict(gained, lost):
    if gained:
        return 'ACQUISITION_AND_FORGETTING' if lost else 'ACQUISITION_WITHOUT_OBSERVED_FORGETTING'
    return 'FORGETTING_WITHOUT_ACQUISITION' if lost else 'NEITHER_OBSERVED'


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
