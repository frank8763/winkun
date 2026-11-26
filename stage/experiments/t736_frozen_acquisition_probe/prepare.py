"""Frozen checkpoint qualification; zero optimizer and native preparation."""
from pathlib import Path
import importlib.util,sys,time,os,json,copy,gzip,subprocess,traceback
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('t736_prepare_controller',HERE/'run.py');C=importlib.util.module_from_spec(sp);sp.loader.exec_module(C)
sys.path.insert(0,str(HERE));import acquisition_native as RN
A,np,torch=C.A,C.A.np,C.A.torch

def main():
    started=time.time();C.old_stopped();C.unit_stopped(C.UNIT);assert not C.OUT.exists();C.OUT.mkdir()
    deadline=min(started+170,C.read(C.DOC/'AUTHORIZATION.json')['absolute_native_stop']-3000)
    def guard():
        assert time.time()<deadline
        C.C.resources()
    guard();RN.Base.G._real_affinity(0,{15});torch.set_num_threads(1)
    import mujoco
    def forbidden(*a,**kw):raise AssertionError('T736 forbids preparation native or optimizer')
    mujoco.mj_step=forbidden;torch.optim.Adam.step=forbidden;torch.optim.LBFGS.step=forbidden
    p=C.read(C.ROOT/'stage/runs/t735_plastic_acquisition/protocol.json');p.update(C.read(p['_study_data']['path']))
    p.update(C.read(C.DOC/'AUTHORIZATION.json'))
    p.update(new_learning=False,new_RL=False,new_optimizer=0,max_Actor_Adam_each=0,max_Value_Adam_each=0,
        max_Critic_Adam_each=0,max_bytes=128*2**20,child_bytes=48*2**20)
    train=C.ROOT/'stage/runs/t735_plastic_acquisition/train'
    bc=C.read(train/'BC.json');rr=C.read(train/'ROUNDS.json')
    assert [r['round'] for r in rr]==[0,1,2]
    p['models']=dict(bc=bc['model'],first_rl=rr[0]['model'],third_rl=rr[2]['model'])
    jobs=[];seen=set()
    for j in p['training_rounds'][0]['jobs']:
        if j['id'] not in seen:jobs.append(copy.deepcopy(j));seen.add(j['id'])
    assert len(jobs)==12 and seen==set(p['training_ids']) and all(j.get('recovery_first',0)==0 for j in jobs)
    # B0 original start/scene/goal baselines are previously audited; reuse bytes.
    baselines={r['job_id']:r for r in p['panels']['exposed174']['baseline_rows']}
    baseline=[baselines[j['id']] for j in jobs]
    p['panels']={k:dict(jobs=copy.deepcopy(jobs),exact_jobs=copy.deepcopy(jobs),baseline_rows=baseline) for k in p['models']}
    rows=[json.loads(x) for x in gzip.decompress((train/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
    fixtures={key:[r for r in rows if r['role']==f'fresh{idx}'] for key,idx in [('bc',0),('first_rl',1),('third_rl',2)]}
    checks=[]
    for key,model in p['models'].items():
        guard();assert C.sha(model['path'])==model['sha256'];q=A.frozen(p,model['path'])
        assert q.phash()==model['policy_hash'] and all(not v.requires_grad for v in q.parameters())
        assert sum(v.numel()*v.element_size() for v in q.state_dict().values())==2783560
        if key!='third_rl':
            # Complete stored histories under this exact frozen model, no physics.
            for row in fixtures[key][:12]:
                guard();assert C.sha(row['path'])==row['sha256'] and row['loaded_model_sha256']==model['sha256']
                RN.inspect(p,RN.Base.C.E.N.S.arrays(row['path']),row)
        else:
            # No prior rollout exists under model2; initial observation only.
            a=RN.Base.C.E.N.S.arrays(fixtures['bc'][0]['path']);q.sample=False;q.rng=None;q.reset_noise()
            with torch.no_grad():
                command,loc,h,_=q.step(torch.tensor(a['states'][:1]),None)
                assert torch.isfinite(h).all() and torch.isfinite(loc).all()
                assert torch.equal(command,loc.clamp(-1,1).float())
        checks.append(dict(key=key,model_sha256=model['sha256'],frozen=True,training_independent_audit='MISSING'))
    row=fixtures['bc'][0];a=RN.Base.C.E.N.S.arrays(row['path']);bad=copy.deepcopy(a);bad['rewards'][0]+=.001
    try:RN.inspect(p,bad,row)
    except AssertionError:pass
    else:raise AssertionError('Corrupt reward accepted')
    bounds={}
    for j in jobs:
        raw=1360*((j['case']['step_cap']+99)//100)+4488
        bounds[j['id']]=raw+raw//4096+raw//16384+65536
    p['job_file_bounds']=bounds;raw_bound=6*sum(bounds.values())
    assert raw_bound+24*2**20<p['max_bytes']
    used=C.used(C.ROOT/'stage/runs');assert used+p['max_bytes']+128*2**20<p['admission_bytes']
    folder=C.OUT/'worker_preflight';folder.mkdir();wp=dict(p,out=str(folder),native_stop_epoch=deadline,max_physics=1000)
    ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);left,right=ctx.Pipe()
    child=ctx.Process(target=RN.worker,args=(right,0,wp,counts));child.start();right.close()
    try:
        assert left.poll(30);assert left.recv()['state']=='READY' and os.sched_getaffinity(child.pid)=={8}
        for model in p['models'].values():
            guard();left.send(dict(model=model['path'],job=jobs[0],seed=None,query=False,cancel_probe=True))
            assert left.poll(20);assert left.recv()['state']=='CANCEL_PASS' and sum(counts)==0
        left.send(None);child.join(10);assert child.exitcode==0
    finally:
        if child.is_alive():child.terminate();child.join(5)
        left.close()
    test=C.OUT/'helper_preflight';test.mkdir();(C.DOC/'helper_preflight').mkdir()
    C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(test/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t736-helper-test','--collect','--wait','--pipe','--property=Type=exec',
        '--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19',
        '--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',
        f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight']
    v=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert v.returncode==0,v.stderr
    guard()
    for k in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(k,None)
    (C.DOC/'PREFLIGHT_CALLS.jsonl').touch(exist_ok=False)
    C.save(C.OUT/'prepared.json',p);C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',models=checks,
        stored_histories_model_bc_and_first_rl=24,corrupt_payload_red=True,real_three_model_worker_cancel=True,
        actual_helper=True,new_native=0,new_optimizer=0,raw_bound=raw_bound,own_bound=p['max_bytes'],
        observed_global_runs=used,elapsed_seconds=time.time()-started,
        original_T735_failed_and_training_audit_missing_preserved=True))
    print('T736_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'PREPARATION_FAILURE.json',dict(error=traceback.format_exc(),new_native=0,new_optimizer=0,
            original_T735_unchanged=True));raise
