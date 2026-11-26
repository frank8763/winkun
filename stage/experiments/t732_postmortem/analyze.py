"""Read-only evidence diagnosis. No simulator, backward, or optimizer calls."""
from pathlib import Path
import gzip, hashlib, importlib.util, io, json, os, runpy, subprocess, sys, time, traceback

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT/'stage/runs/t732_postmortem'
DOC = ROOT/'stage/docs/day_20261126/t732_postmortem'
SOURCE = ROOT/'stage/runs/t732_full_network_td3'
SELECTED = [0, 1, 3, 7, 15, 23]
START = time.time()
DEADLINE = START + 900

def read(path):
    return json.loads(Path(path).read_text())

def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def guard():
    assert time.time()<DEADLINE
    assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) < 16*2**20
    resources = runpy.run_path(str(ROOT/'stage/experiments/t698_cross_representation_success/t698_resources.py'))['resources']()
    assert resources['state']=='PASS'
    for unit in ['stage-t732.service','stage-t732-offline-finalizer.service']:
        s=subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'],text=True)
        assert 'MainPID=0' in s and ('ActiveState=inactive' in s or 'ActiveState=failed' in s)
    assert all(not Path('/proc',str(p)).exists() for p in read(SOURCE/'SEALED.json')['scientific_pids']+[1313178,1313180,1313226])
    return resources

def inspect():
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec=importlib.util.spec_from_file_location('t732_postmortem_core',ROOT/'stage/experiments/t732_full_network_td3/td3_core.py')
    core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    p=read(SOURCE/'protocol.json');gamma=p['gamma_native']
    checked={}
    def verify(path, expected=None):
        path=str(path)
        value=sha(path)
        if expected is not None: assert value==expected
        if path in checked: assert checked[path]==value
        checked[path]=value
    manifest=p['_input_manifest'];verify(manifest['path'],manifest['sha256'])
    old=read(manifest['path'])
    assert isinstance(old,list) and len(old)==11353
    for path,h,*stat in old:verify(path,h)
    mean=np.asarray(p['input_mean']);scale=np.asarray(p['input_scale'])
    records=[]; probes=[]
    for child in range(6):
        guard();folder=SOURCE/f'train_{child}'
        verify(folder/'ROUNDS.json');verify(folder/'cases.jsonl.gz')
        rows=[json.loads(x) for x in gzip.open(folder/'cases.jsonl.gz','rt')]
        rounds=read(folder/'ROUNDS.json')
        for rec in rounds:
            guard()
            rnd=rec['round']; fresh=[r for r in rows if r['role']==f'fresh{rnd}']
            assert len(fresh)==24 and [r['path'] for r in fresh]==rec['training_paths']
            locs=[];actions=[];residuals=[];returns=[];ratios=[];distances=[];clipped=np.zeros(120,dtype=int);n=0;states=[];samples=[]
            for row in fresh:
                assert row['complete'] and not row['administrative_censor']
                verify(row['path'],row['sha256'])
                with np.load(row['path'],allow_pickle=False) as a:
                    s=a['states'].astype(float);l=a['locations'];act=a['actions'];count=a['native_counts'].astype(int);reward=a['rewards'].astype(float)
                    normal=(s-mean)/scale;clipped+=(abs(normal)>10).sum(0);n+=len(s)
                    locs.append(l);actions.append(act);residuals.append(abs(act-l))
                    mc=np.empty(len(s));v=0.
                    for i in range(len(s)-1,-1,-1):v=reward[i]+gamma**count[i]*v;mc[i]=v
                    returns.append(float(mc[0]))
                    goal=a['task_goal_xy'];poses=np.concatenate([a['poses'][:,:2],a['next_poses'][-1:,:2]])
                    distance=np.linalg.norm(poses-goal,axis=1)
                    distances.append(dict(initial=float(distance[0]),minimum=float(distance.min()),final=float(distance[-1])))
                    ids=np.unique(np.linspace(0,len(s)-1,min(16,len(s)),dtype=int))
                    if rnd in SELECTED:
                        states.append(s[ids]); samples.append((act[ids].astype(float),mc[ids]))
            l=np.concatenate(locs);a=np.concatenate(actions)
            trace=rec['fit']['trace'];loss=np.asarray([t['critic_loss'] for t in trace])
            result=dict(round=rnd,fresh=24,safe=sum(r['success'] and not r['collision'] and not r.get('field_boundary',False) for r in fresh),
                collisions=sum(r['collision'] for r in fresh),timeouts=sum(r['timeout'] for r in fresh),transitions=n,
                location_mean=l.mean(0).tolist(),location_abs_ge_095=(abs(l)>=.95).mean(0).tolist(),
                executed_boundary=(abs(a)>=1).mean(0).tolist(),executed_mean=a.mean(0).tolist(),
                mean_abs_exploration=np.concatenate(residuals).mean(0).tolist(),
                normalized_feature_clipped_fraction=(clipped/n).tolist(),
                normalized_all_clipped_fraction=float(clipped.sum()/(n*120)),
                return_mean=float(np.mean(returns)),return_min=float(min(returns)),return_max=float(max(returns)),
                min_distance_m=float(min(d['minimum'] for d in distances)),distance_mean_initial=float(np.mean([d['initial'] for d in distances])),
                distance_mean_best=float(np.mean([d['minimum'] for d in distances])),distance_mean_final=float(np.mean([d['final'] for d in distances])),
                critic_loss_first=float(loss[0]),critic_loss_last=float(loss[-1]),critic_loss_max=float(loss.max()),
                replay_size=rec['fit']['replay_size'],replay_total=rec['fit']['replay_total'])
            records.append(result)
            if rnd in SELECTED:
                s=torch.tensor(np.concatenate(states));action=torch.tensor(np.concatenate([x[0] for x in samples]));mc=np.concatenate([x[1] for x in samples])
                entry=dict(round=rnd,sampled_rows=len(s),selection='16 equally spaced decisions per fresh trajectory, all 24 trajectories',
                    caveat='Realized noisy-behavior MC is not an unbiased target for deterministic Q; post-fit probes are in-sample. No action intervention/native counterfactual.')
                for name in ['start','trained']:
                    verify(rec[name]['path'],rec[name]['sha256'])
                    state=torch.load(io.BytesIO(gzip.decompress(Path(rec[name]['path']).read_bytes())),map_location='cpu',weights_only=False)['learner']
                    actor=core.Actor(mean,scale).eval().requires_grad_(False);actor.load_state_dict(state['actor'])
                    critic=core.TwinCritic(mean,scale).eval().requires_grad_(False);critic.load_state_dict(state['critic'])
                    with torch.no_grad():
                        loc=actor(s);q1,q2=critic(s,action)
                        qa=q1.numpy().ravel();qb=q2.numpy().ravel();piq=critic(s,loc)[0].numpy().ravel()
                    entry[name]=dict(mean_Q1_behavior=float(qa.mean()),mean_Q2_behavior=float(qb.mean()),mean_realized_noisy_MC=float(mc.mean()),
                        mean_Q1_minus_noisy_MC=float((qa-mc).mean()),mae_Q1_vs_noisy_MC=float(abs(qa-mc).mean()),
                        mean_Q1_policy_action=float(piq.mean()),policy_vs_behavior_Q1_gap=float((piq-qa).mean()),
                        policy_action_abs_ge_095=(loc.numpy().__abs__()>=.95).mean(0).tolist(),policy_action_mean=loc.numpy().mean(0).tolist(),
                        Q1_range=[float(qa.min()),float(qa.max())],noisy_MC_range=[float(mc.min()),float(mc.max())])
                probes.append(entry)
            print(json.dumps(dict(round=rnd,safe=result['safe'],transitions=n,saturation=result['location_abs_ge_095'],return_mean=result['return_mean'])),flush=True)
    guard()
    for path,h in checked.items():assert sha(path)==h
    save(OUT/'SOURCE_SHA.json',checked)
    return dict(state='COMPLETE',training_episodes=sum(x['fresh'] for x in records),training_safe=sum(x['safe'] for x in records),rounds=records,probes=probes,
                inputs_verified=len(checked),selected_rounds=SELECTED,new_native=0,new_optimizer=0,new_gradients=0,model_forward_only=True,elapsed_seconds=time.time()-START)

if __name__=='__main__':
    assert OUT.is_dir() and not (OUT/'STARTED.json').exists()
    save(OUT/'STARTED.json',dict(pid=os.getpid(),epoch=START,absolute_stop=DEADLINE))
    try:
        guard();result=inspect();save(OUT/'ANALYSIS.json',result);save(OUT/'DONE.json',dict(state='COMPLETE',pid=os.getpid(),elapsed_seconds=time.time()-START,new_native=0,new_optimizer=0))
    except BaseException:
        save(OUT/'FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),new_native=0,new_optimizer=0));raise
