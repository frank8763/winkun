"""Independent full-record reader and causal audit. Does not import recording.py."""
import io
import json
from pathlib import Path
import sys
import numpy as np

REQUIRED=set('states next_states actions native_counts poses next_poses end_flags rewards history_poses history_goals history_times environment_rewards initial_native_integration final_native_integration hidden_before last_hidden_after innovations raw_actions atom locations logp stochastic ownership hold_sha256 task_goal_xy scene_sha256 terminal_json capture_errors steps_charged step_cap max_abs_xy task seed policy record_schema record_origin sigma session_array_keys producer_error'.split())
ARRAY_FIELDS=set('states next_states actions native_counts poses next_poses end_flags rewards history_poses history_goals history_times environment_rewards initial_native_integration final_native_integration hidden_before last_hidden_after innovations raw_actions atom locations logp stochastic'.split())


def same(a,b):
    return (a.shape,a.dtype,a.tobytes())==(b.shape,b.dtype,b.tobytes())


def read_json(a):return json.loads(a.tobytes().decode())


def structure(a, *, allow_partial=False, intervention=None, initial_drive_window=None,
              autonomous_task=None, step_cap=23334, policy_seed=None):
    assert REQUIRED<=a.keys(),sorted(REQUIRED-a.keys())
    assert a['record_schema'].item()=='T792_SESSION_FULL_V1'
    task = autonomous_task or ('dev_task6_21' if initial_drive_window is not None else 'dev_task6_20')
    deterministic = (autonomous_task is not None and policy_seed is None) or initial_drive_window is not None
    assert a['task'].item()==task and a['seed'].shape==(2,)
    assert a['record_origin'].item() in ('LIVE_NATIVE','ARCHIVED_SESSION_MEMORY_FIXTURE')
    assert ARRAY_FIELDS<=set(a['session_array_keys'].tolist())
    assert not any(v.dtype.hasobject for v in a.values())
    n=len(a['states']);steps=int(a['steps_charged']);terminal=read_json(a['terminal_json'])
    expected = [] if intervention is None else [intervention]
    if autonomous_task is not None:
        assert intervention is None and initial_drive_window is None and step_cap > 0
        assert a['seed'].tolist() == ([-1, -1] if policy_seed is None else [policy_seed, -1])
    if initial_drive_window is not None:
        assert intervention is None and a['seed'].tolist() == [-1, -1]
        expected = list(range(min(initial_drive_window, n)))
    assert np.flatnonzero(a['ownership']).tolist() == expected
    errors=read_json(a['capture_errors'])
    if not terminal.get('complete'):
        assert allow_partial,'Administrative/failed record cannot count as completed'
        assert terminal.get('administrative_censor') is True
        return dict(state='PARTIAL_PRESERVED',steps=steps,rows=n,safety='NOT_EVALUATED',capture_errors=errors)
    assert errors==[] and read_json(a['producer_error']) is None
    assert a['states'].shape==a['next_states'].shape==(n,120) and a['states'].dtype==np.float32
    assert 0<n<=(step_cap+99)//100 and a['actions'].shape==(n,2) and a['actions'].dtype==np.float32
    assert same(a['states'][1:],a['next_states'][:-1])
    assert same(a['states'][1:,117:119],a['actions'][:-1])
    assert not a['states'][0,117:119].any()
    assert a['poses'].shape==a['next_poses'].shape==(n,3) and a['poses'].dtype==np.float64
    assert same(a['poses'][1:],a['next_poses'][:-1])
    assert a['native_counts'].shape==(n,) and a['native_counts'].dtype==np.uint8
    assert np.all(a['native_counts'][:-1]==100) and 0<int(a['native_counts'][-1])<=100
    assert int(a['native_counts'].sum())==steps==int(terminal['physics_steps'])<=int(a['step_cap'])==step_cap
    assert a['end_flags'].shape==(n,3) and a['end_flags'].dtype==np.uint8
    assert not a['end_flags'][:-1].any() and a['end_flags'][-1].sum()==1
    collision,goal,timeout=map(bool,a['end_flags'][-1])
    assert [terminal['collision'],terminal['success'],terminal['timeout']]==[collision,goal,timeout]
    assert terminal['administrative_censor'] is False
    if timeout:assert steps==step_cap
    assert a['hold_sha256'].shape==(n,32) and a['hold_sha256'].dtype==np.uint8
    assert a['ownership'].shape==a['stochastic'].shape==(n,)
    assert not a['stochastic'].any() if deterministic else a['stochastic'].all()
    for key in ('raw_actions','locations','innovations'):
        assert a[key].shape==(n,2) and a[key].dtype==np.float64
    assert a['hidden_before'].shape==(n,64) and a['last_hidden_after'].shape==(64,)
    assert not a['hidden_before'][0].any()
    assert a['history_poses'].shape==(n+1,4,3) and a['history_goals'].shape==(n+1,4,2)
    assert a['history_times'].shape==(n+1,4)
    assert a['initial_native_integration'].shape==a['final_native_integration'].shape==(203,)
    assert same(a['final_native_integration'][1:3],a['next_poses'][-1,:2])
    assert abs(a['final_native_integration'][0]-a['initial_native_integration'][0]-.002*steps)<1e-9
    assert a['task_goal_xy'].shape==(2,) and a['scene_sha256'].shape==(32,)
    remaining=float(np.linalg.norm(a['next_poses'][-1,:2]-a['task_goal_xy']))
    assert abs(remaining-float(terminal['remaining_m']))<1e-12
    if goal:assert remaining<=.2+1e-12
    assert isinstance(terminal['terminal_contacts'],list)
    assert same(a['sigma'],np.array([.05,.05]))
    seed = a['seed'].tolist() if policy_seed is None else policy_seed
    z = np.zeros((n,2)) if deterministic else np.random.default_rng(seed).normal(size=(n,2))
    assert same(z,a['innovations'])
    assert same(a['raw_actions'],a['locations']+.05*z)
    proposals = a['raw_actions'].clip(-1,1).astype('f4')
    if intervention is not None:
        assert not np.array_equal(proposals[intervention], a['actions'][intervention])
        proposals[intervention] = a['reference_command']
    if initial_drive_window is not None:
        assert a['reference_commands'].shape == (len(expected), 2)
        assert a['simulator_commands'].shape == (len(expected), 2)
        assert proposals[0, 0] != a['actions'][0, 0]
        proposals[:len(expected), 0] = a['reference_commands'][:, 0]
        assert same(proposals[:len(expected)], a['simulator_commands'])
    assert same(a['actions'], proposals)
    assert a['max_abs_xy'].shape==(n,)
    endpoints=np.maximum(np.abs(a['poses'][:,:2]).max(1),np.abs(a['next_poses'][:,:2]).max(1))
    assert np.all(a['max_abs_xy']>=endpoints)
    for key,value in a.items():
        if np.issubdtype(value.dtype,np.number):assert np.isfinite(value).all(),key
    for old,new in [('raw','raw_actions'),('location','locations'),('flags','end_flags'),('counts','native_counts'),
                    ('initial','initial_native_integration'),('final','final_native_integration'),('goal','task_goal_xy')]:
        assert old in a and same(a[old],a[new]),old
    assert same(a['last_pose'],a['next_poses'][-1]) and a['scene'].item()==bytes(a['scene_sha256']).hex()
    assert same(a['environment_rewards'],a['rewards'])
    return dict(state='FULL_STRUCTURE_PASS',decisions=n,physics=steps,collision=collision,goal=goal,timeout=timeout,
                terminal_contacts=len(terminal['terminal_contacts']))


def causal(a,q,torch,*,intervention=None, initial_drive_window=None, autonomous=False,
           policy_seed=None):
    assert q.phash()==a['policy'].item()
    q.reset_noise()
    q.sample = initial_drive_window is None and (not autonomous or policy_seed is not None)
    seed = a['seed'].tolist() if policy_seed is None else policy_seed
    q.rng = np.random.default_rng(seed) if q.sample else None
    h = None
    with torch.no_grad():
        for i,x in enumerate(a['states']):
            before=np.zeros(64,dtype=np.float64) if h is None else h[0,0].numpy()
            assert same(before,a['hidden_before'][i])
            command,_,h,_=q.step(torch.from_numpy(x[None]),h)
            expected = a['actions'][i] if i != intervention else a['candidate_command']
            if initial_drive_window is not None and i < initial_drive_window:
                expected = a['raw_actions'][i].clip(-1,1).astype('f4')
            assert same(command[0].numpy(), expected)
            for key in ('innovations','raw_actions','atom','locations','logp','stochastic'):
                assert same(np.asarray(q.tape[-1][key]),np.asarray(a[key][i])),(key,i)
    assert same(h[0,0].numpy(),a['last_hidden_after'])
    return dict(state='CAUSAL_COMMAND_NOISE_CARRY_PASS',decisions=len(a['states']))


def entry():
    # Separate process: the input is the exact serialized NPZ byte stream.
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'t786_ppo_retention_baseline'))
    import t786_learner as L
    def forbidden(*args,**kwargs):raise RuntimeError('Interface audit forbids learning')
    L.torch.Tensor.backward=L.torch.autograd.grad=L.torch.optim.Adam.step=forbidden
    blob=sys.stdin.buffer.read(1024*1024+1);assert len(blob)<=1024*1024
    with np.load(io.BytesIO(blob),allow_pickle=False) as f:a=dict(f)
    report=structure(a,allow_partial='--allow-partial' in sys.argv)
    if report['state']=='FULL_STRUCTURE_PASS':report['causal']=causal(a,L.make_actor(),L.torch)
    print('RECORD_AUDIT_JSON='+json.dumps(report,sort_keys=True),flush=True)


if __name__=='__main__':entry()
