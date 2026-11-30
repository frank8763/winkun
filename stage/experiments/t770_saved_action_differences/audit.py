"""Independent small saved-data arithmetic check. No analyze.py import."""
from pathlib import Path
import hashlib,json,math,time,os
import numpy as np
ROOT=Path(__file__).resolve().parents[3];DOC=ROOT/'stage/docs/day_20261130/t770';OUT=ROOT/'stage/runs/t770_saved_action_differences'
def read(p):return json.loads(Path(p).read_text())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    start=time.monotonic();assert os.sched_getaffinity(0)=={15}
    a=read(DOC/'AUTHORIZATION.json');result=read(OUT/'differences.json');by={c['id']:c for c in result['cases']}
    for pair in a['pairs']:
        assert time.monotonic()-start<8 and time.time()<a['absolute_all_stop']
        new,old=pair['candidate'],pair['reference'];assert digest(new['path'])==new['sha256'] and digest(old['path'])==old['sha256']
        with np.load(new['path'],allow_pickle=False) as f:n={k:f[k] for k in f.files}
        with np.load(old['path'],allow_pickle=False) as f:b={k:f[k] for k in f.files}
        row=by[new['job_id']];limit=min(len(n['actions']),len(b['actions']))
        differences=[i for i in range(limit) if n['actions'][i].tobytes()!=b['actions'][i].tobytes()]
        raw=[i for i in range(limit) if n['raw_actions'][i].tobytes()!=b['raw_actions'][i].tobytes()]
        states=[i for i in range(limit) if n['states'][i].tobytes()!=b['states'][i].tobytes()]
        poses=[i for i in range(limit) if n['poses'][i].tobytes()!=b['poses'][i].tobytes()]
        assert row['first_executed_difference']==min(differences) and row['first_raw_difference']==min(raw)
        assert row['first_observation_difference']==(min(states) if states else None)
        assert row['first_pose_difference']==(min(poses) if poses else None)
        assert row['differing_executed_decisions_common_prefix']==len(differences)
        assert row['all_observations_through_first_executed_equal']==(not any(i<=min(differences) for i in states))
        assert row['all_observations_through_first_raw_equal']==(not any(i<=min(raw) for i in states))
        assert row['first_executed_native_tick']==sum(int(x) for x in n['native_counts'][:min(differences)])
        max_delta=max(abs(float(n['actions'][i,j])-float(b['actions'][i,j])) for i in range(limit) for j in range(2))
        max_xy=max(math.hypot(float(n['poses'][i,0]-b['poses'][i,0]),float(n['poses'][i,1]-b['poses'][i,1])) for i in range(limit))
        assert abs(row['max_abs_command_delta_common_prefix']-max_delta)<1e-14
        assert abs(row['max_xy_separation_common_prefix_m']-max_xy)<1e-12
        final=math.hypot(float(n['final_next_pose'][0]-b['next_poses'][-1,0]),float(n['final_next_pose'][1]-b['next_poses'][-1,1]))
        assert abs(row['final_xy_separation_m']-final)<1e-12
        assert row['candidate_physics']==sum(int(x) for x in n['native_counts']) and row['reference_physics']==sum(int(x) for x in b['native_counts'])
    with (DOC/'AUDIT.json').open('x') as f:json.dump(dict(state='PASS',cases=4,independent_byte_first_difference_and_scalar_arithmetic=True,new_forward=0,new_native=0,new_optimizer=0,seconds=time.monotonic()-start),f,indent=2)
if __name__=='__main__':main()
