"""Saved T763 decision arrays only: no simulator, policy forward, or optimizer."""
from pathlib import Path
import hashlib
import json
import os
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'stage/runs/t763_native_ppo_acquisition'
OUT = ROOT / 'stage/runs/t763_collision_review_20261129'
START = time.time()
STOP = START + 180


def guard():
    assert time.time() < STOP
    assert os.sched_getaffinity(0) == {15}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    guard()
    OUT.mkdir(exist_ok=False)
    rows = json.loads((SOURCE / 'rows.json').read_text())
    protocol = json.loads((SOURCE / 'protocol.json').read_text())
    rounds = json.loads((SOURCE / 'rounds.json').read_text())
    refs = []
    all_arrays = []
    for row in rows:
        guard()
        p = Path(row['path'])
        assert sha(p) == row['sha256']
        refs.append({'path':str(p.relative_to(ROOT)), 'sha256':row['sha256']})
        with np.load(p, allow_pickle=False) as z:
            a = {k:z[k] for k in z.files}
        assert int(a['native_counts'].sum()) == row['physics']
        assert a['end_flags'][-1].tolist() == [int(row['collision']),int(row['success']),int(row['timeout'])]
        assert np.array_equal(a['actions'],np.clip(a['raw_actions'],-1,1).astype(np.float32))
        assert abs((a['final_native_integration'][0]-a['initial_native_integration'][0]) / row['physics']-.002)<1e-12
        all_arrays.append(a)

    def describe(i):
        guard()
        a, row = all_arrays[i], rows[i]
        counts = a['native_counts'].astype(np.int64)
        t = np.r_[0,np.cumsum(counts)]*.002
        poses = np.vstack([a['poses'],a['final_next_pose']])
        dist = np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1)
        speed = dist/(counts*.002)
        # First48 observations are the normalized original lidar; source max_range=6m.
        clearance = a['states'][:,:48].min(axis=1).astype(float)*6.
        near = t[:-1] >= t[-1]-1.
        alerts = {}
        for threshold in [.5,.3,.15]:
            hit = np.flatnonzero(clearance < threshold)
            alerts[str(threshold)] = None if not len(hit) else {
                'first_decision':int(hit[0]),'seconds_before_end':float(t[-1]-t[hit[0]]),
                'recorded_decisions_below':int(len(hit))}
        ret = np.empty(len(counts),np.float64)
        future = 0.
        for k in range(len(ret)-1,-1,-1):
            future = float(a['rewards'][k])+protocol['gamma_native']**int(counts[k])*future
            ret[k] = future
        return dict(row=i, job=row['job_id'], sector=row['task']['start_sector'],
            collision=row['collision'],success=row['success'],boundary=row['boundary'],timeout=row['timeout'],
            seconds=float(t[-1]),remaining_m=row['remaining_m'],endpoint_xy=poses[-1,:2].tolist(),
            path_m=float(dist.sum()),last_hold_seconds=float(counts[-1]*.002),
            last1s=dict(decisions=int(near.sum()),lidar_min_m=float(clearance[near].min()),
                lidar_start_m=float(clearance[near][0]),
                mean_executed_action=a['actions'][near].mean(axis=0).astype(float).tolist(),
                last_action=a['actions'][-1].astype(float).tolist(),
                mean_speed_mps=float(np.average(speed[near],weights=counts[near])),
                steering_clipped_count=int((np.abs(a['raw_actions'][near,1])>=1).sum()),
                speed_clipped_count=int((np.abs(a['raw_actions'][near,0])>=1).sum())),
            clearance_alerts=alerts,
            return_stats=dict(start=float(ret[0]),terminal_hold_reward=float(a['rewards'][-1]),
                negative_fraction=float((ret<0).mean()),min=float(ret.min()),max=float(ret.max())),
            last6=[dict(time=float(t[k]),lidar_min_m=float(clearance[k]),
                        action=a['actions'][k].astype(float).tolist(),speed_mps=float(speed[k]))
                   for k in range(max(0,len(counts)-6),len(counts))])

    described = [describe(i) for i in range(34)]
    pairs = []
    for old,new in zip(range(8),range(25,33)):
        a,b = described[old],described[new]
        common = min(len(all_arrays[old]['actions']),len(all_arrays[new]['actions']))
        pairs.append(dict(job=a['job'],normal=a,candidate=b,
            delta_seconds=b['seconds']-a['seconds'],
            endpoint_distance_m=float(np.linalg.norm(np.array(a['endpoint_xy'])-b['endpoint_xy'])),
            first_action_delta=(all_arrays[new]['actions'][0]-all_arrays[old]['actions'][0]).astype(float).tolist(),
            trajectory_action_delta_mean_abs=np.abs(all_arrays[new]['actions'][:common]-all_arrays[old]['actions'][:common]).mean(axis=0).astype(float).tolist(),
            same_state_counterfactual=False))
    training = []
    for sector in [0,2,4,6]:
        rr = [described[i] for rd in rounds for i in rd['rows'] if described[i]['sector']==sector]
        training.append(dict(sector=sector,episodes=len(rr),success=sum(x['success'] for x in rr),
            collision=sum(x['collision'] for x in rr),timeout=sum(x['timeout'] for x in rr),
            decisions=sum(len(all_arrays[x['row']]['states']) for x in rr),rows=rr))
    collision_pairs = [p for p in pairs if p['candidate']['collision']]
    assert len(collision_pairs)==6 and [p['candidate']['sector'] for p in collision_pairs]==[2,2,4,4,6,6]
    assert sum(x['success'] for x in described[9:25])==2
    # Source/schema receipts are read-only and do not load any model weights.
    for p in [SOURCE/'rows.json', SOURCE/'rounds.json', SOURCE/'protocol.json',
              ROOT/'stage/experiments/t763_native_ppo_acquisition/t763_actor.py',
              ROOT/'stage/experiments/t763_native_ppo_acquisition/t763_native.py',
              ROOT/'stage/runtime/mk-mini/training/e2e_phase10_lidar_v1/phase10_scene_e2e_env.py',
              ROOT/'stage/runtime/mk-mini/training/e2e_phase10_lidar_v7_curriculum/phase10_strict_mujoco_env.py']:
        refs.append({'path':str(p.relative_to(ROOT)),'sha256':sha(p)})
    result = dict(state='SAVED_ARRAY_DIAGNOSIS_COMPLETE',epoch=time.time(),input_receipts=refs,
        script_sha256=sha(__file__),pairs=pairs,training=training,
        update_norms=[dict(round=rd['round'],rows=rd['rows'],
            actor=[x['actor_norm'] for x in rd['trace']],value=[x['value_norm'] for x in rd['trace']]) for rd in rounds],
        limits=dict(new_native=0,new_policy_forward=0,new_optimizer=0,originals_deleted=0,
            source_geometry_contact_ids='MISSING_FROM_COMPACT_RECORD',
            causal_avoidance_or_braking='NOT_MEASURED',
            value_prediction_advantage_or_KL='NOT_RECONSTRUCTED_WITHOUT_POLICY_FEATURE_FORWARD',
            action_comparison='Different on-policy trajectories; not a same-state weight-only effect',
            lidar_distance='Ray range from sensor, not chassis clearance or braking distance'),
        actual_seconds=time.time()-START,action_stop=STOP,metadata_science_upper_once=180)
    blob=json.dumps(result,indent=2,allow_nan=False)+'\n'
    assert len(blob.encode())<196608
    guard()
    (OUT/'analysis.json').write_text(blob)
    report={'collision_pairs':[dict(job=p['job'],normal_s=p['normal']['seconds'],candidate_s=p['candidate']['seconds'],
        endpoint_delta_m=p['endpoint_distance_m'],near=p['candidate']['last1s'],alerts=p['candidate']['clearance_alerts']) for p in collision_pairs],
        'training':[dict(sector=x['sector'],episodes=x['episodes'],success=x['success'],collision=x['collision'],timeout=x['timeout'],
                        negative_returns=[round(z['return_stats']['negative_fraction'],3) for z in x['rows']],
                        rows=[z['row'] for z in x['rows']]) for x in training],
        'sha256':sha(OUT/'analysis.json'),'actual_seconds':time.time()-START}
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    main()
