"""Saved-array differences; deliberately no Torch, Actor, simulator or fitting."""
from pathlib import Path
import csv,hashlib,json,math,os,time
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
DOC=ROOT/'stage/docs/day_20261130/t770'
OUT=ROOT/'stage/runs/t770_saved_action_differences'

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
    with p.open('x') as f:json.dump(d,f,indent=2,allow_nan=False);f.write('\n')
def first(mask):
    indices=np.flatnonzero(mask);return int(indices[0]) if len(indices) else None
def bitrows(x,y):
    assert x.dtype==y.dtype
    return (x.view(np.uint8).reshape(len(x),-1)!=y.view(np.uint8).reshape(len(y),-1)).any(1)

def main():
    start=time.monotonic();a=read(DOC/'AUTHORIZATION.json')
    assert os.sched_getaffinity(0)=={15} and os.getpriority(os.PRIO_PROCESS,0)==19
    assert time.time()+180<a['absolute_all_stop']
    results=[];series=[]
    for pair in a['pairs']:
        assert time.monotonic()-start<175
        new,old=pair['candidate'],pair['reference']
        assert sha(new['path'])==new['sha256'] and sha(old['path'])==old['sha256']
        with np.load(new['path'],allow_pickle=False) as f:n={k:f[k] for k in f.files}
        with np.load(old['path'],allow_pickle=False) as f:b={k:f[k] for k in f.files}
        length=min(len(n['actions']),len(b['actions']))
        state_diff=bitrows(n['states'][:length],b['states'][:length]);raw_diff=bitrows(n['raw_actions'][:length],b['raw_actions'][:length]);action_diff=bitrows(n['actions'][:length],b['actions'][:length]);pose_diff=bitrows(n['poses'][:length],b['poses'][:length])
        ntime=np.r_[0,np.cumsum(n['native_counts'])[:-1]];btime=np.r_[0,np.cumsum(b['native_counts'])[:-1]]
        common=n['actions'][:length].astype(np.float64)-b['actions'][:length].astype(np.float64)
        raw=n['raw_actions'][:length]-b['raw_actions'][:length]
        xy=np.linalg.norm(n['poses'][:length,:2]-b['poses'][:length,:2],axis=1)
        first_action=first(action_diff);assert first_action is not None
        fraw=first(raw_diff);fs=first(state_diff);fp=first(pose_diff)
        oldfinal=b['next_poses'][-1];newfinal=n['final_next_pose']
        result=dict(id=new['job_id'],candidate_decisions=len(n['actions']),reference_decisions=len(b['actions']),
                    compared_prefix_decisions=length,first_raw_difference=fraw,first_executed_difference=first_action,
                    first_observation_difference=fs,first_pose_difference=fp,
                    all_observations_through_first_raw_equal=not state_diff[:fraw+1].any(),
                    all_observations_through_first_executed_equal=not state_diff[:first_action+1].any(),
                    first_executed_native_tick=int(ntime[first_action]),first_raw_native_tick=int(ntime[fraw]),
                    equal_native_tick_grid_over_common_prefix=bool(np.array_equal(ntime[:length],btime[:length])),
                    first_command_candidate=n['actions'][first_action].astype(float).tolist(),
                    first_command_reference=b['actions'][first_action].astype(float).tolist(),
                    first_command_delta=common[first_action].tolist(),
                    differing_executed_decisions_common_prefix=int(action_diff.sum()),
                    max_abs_command_delta_common_prefix=float(np.abs(common).max()),
                    max_abs_command_delta_by_channel=np.abs(common).max(0).tolist(),
                    max_abs_raw_delta_common_prefix=float(np.abs(raw).max()),
                    max_xy_separation_common_prefix_m=float(xy.max()),
                    final_xy_separation_m=float(np.linalg.norm(newfinal[:2]-oldfinal[:2])),
                    candidate_remaining_m=new['remaining_m'],reference_remaining_m=old['remaining_m'],
                    remaining_delta_m=new['remaining_m']-old['remaining_m'],
                    candidate_physics=new['physics'],reference_physics=old['physics'],
                    candidate_success=new['success'],reference_success=old['success'],
                    candidate_collision=new['collision'],reference_collision=old['collision'],
                    candidate_timeout=new['timeout'],reference_timeout=old['timeout'],
                    candidate_boundary=new['boundary'],reference_boundary=old['field_boundary'],
                    candidate_final_flags=n['end_flags'][-1].astype(int).tolist(),reference_final_flags=b['end_flags'][-1].astype(int).tolist(),
                    shared_prefix_alignment_limit='Compare same decision index only while tick grids coincide; final positions are each episode own endpoint. After first different observation, action deltas mix policy-field differences and induced state/history changes. No same-state counterfactual attribution thereafter.',
                    sources=dict(candidate_path=new['path'],candidate_sha256=new['sha256'],reference_path=old['path'],reference_sha256=old['sha256']))
        results.append(result);series.append((new['job_id'],n,b,xy,common,ntime,btime))
    save(OUT/'differences.json',dict(state='COMPLETE_SAVED_ONLY',cases=results,new_model_load=0,new_forward=0,new_native=0,new_optimizer=0,elapsed_seconds=time.monotonic()-start))
    with (OUT/'differences.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['id','first_executed_difference','first_observation_difference','first_executed_native_tick','max_abs_command_delta_common_prefix','max_xy_separation_common_prefix_m','final_xy_separation_m','candidate_success','candidate_collision','candidate_physics','reference_physics']);writer.writeheader();writer.writerows({k:r[k] for k in writer.fieldnames} for r in results)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(10,10),layout='constrained')
    for index,(key,n,b,xy,commands,nt,bt) in enumerate(series):
        axes[index,0].plot(b['poses'][:,0],b['poses'][:,1],label='T703 reference',lw=1.6)
        axes[index,0].plot(n['poses'][:,0],n['poses'][:,1],label='T768 candidate',lw=1,ls='--')
        axes[index,0].set_aspect('equal',adjustable='datalim');axes[index,0].set_title(key.replace('T699_new_',''),fontsize=8);axes[index,0].set_xlabel('x (m)');axes[index,0].set_ylabel('y (m)')
        axes[index,1].plot(nt[:len(commands)],np.abs(commands[:,0]),label='|drive delta|')
        axes[index,1].plot(nt[:len(commands)],np.abs(commands[:,1]),label='|steer delta|')
        axes[index,1].set_yscale('symlog',linthresh=1e-8);axes[index,1].set_xlabel('candidate native tick at decision');axes[index,1].set_ylabel('absolute executed-command delta')
        axes[index,1].set_title('Matched decision prefix; after divergence, histories differ',fontsize=8)
        axes[index,0].grid(alpha=.2);axes[index,1].grid(alpha=.2)
    axes[0,0].legend(fontsize=7);axes[0,1].legend(fontsize=7)
    fig.suptitle('T770 saved trajectories: changed actions, unchanged terminal outcomes',fontsize=12)
    fig.savefig(OUT/'four_case_differences.png',dpi=115);plt.close(fig)
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<a['own_bytes']
    print(json.dumps(dict(state='COMPLETE_SAVED_ONLY',cases=4,seconds=time.monotonic()-start,output_bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()))))

if __name__=='__main__':main()
