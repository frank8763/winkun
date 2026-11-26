"""Zero-learning, zero-physics preflight for two existing frozen policies."""
from pathlib import Path
import importlib.util,sys,time,os,json,copy,subprocess,traceback
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('t733_prepare_controller',HERE/'run.py');C=importlib.util.module_from_spec(sp);sp.loader.exec_module(C)
import acquisition_native as RN
A,np,torch=C.A,C.A.np,C.A.torch

def main():
    start=time.time();C.old_stopped();C.unit_stopped(C.UNIT);assert not C.OUT.exists();C.OUT.mkdir()
    RN.Base.G._real_affinity(0,{15});torch.set_num_threads(1)
    import mujoco
    def forbidden(*a,**k):raise AssertionError('T733 preflight forbids native steps or optimizer')
    mujoco.mj_step=forbidden;torch.optim.Adam.step=forbidden;torch.optim.LBFGS.step=forbidden
    p=C.read(C.ROOT/'stage/runs/t732_full_network_td3/protocol.json');p.update(C.read(p['_study_data']['path']))
    auth=C.read(C.DOC/'AUTHORIZATION.json');p.update(auth)
    p.update(max_bytes=96*2**20,child_bytes=48*2**20,new_learning=False,new_RL=False,new_Actor=0,new_Critic=0,new_optimizer=0,max_Actor_Adam_each=0,max_Critic_Adam_each=0)
    # Fix both models and all 12 original jobs before observing any new native result.
    rec=C.read(C.ROOT/'stage/runs/t732_full_network_td3/train_0/ROUNDS.json')[0]
    p['models']=dict(initial=p['initial_model'],first64=rec['model'])
    jobs=[];seen=set()
    for j in p['training_rounds'][0]['jobs']:
        if j['id'] not in seen:jobs.append(copy.deepcopy(j));seen.add(j['id'])
    assert len(jobs)==12 and seen==set(p['training_ids']) and all(j.get('recovery_first',0)==0 for j in jobs)
    import gzip
    rr=[json.loads(x) for x in gzip.decompress((C.ROOT/'stage/runs/t732_full_network_td3/train_0/cases.jsonl.gz').read_bytes()).decode().splitlines()]
    baseline={}
    for r in rr:
        if r['role']=='fresh0':baseline.setdefault(r['job_id'],r)
    assert set(baseline)==seen
    p['panels']={k:dict(jobs=jobs,exact_jobs=copy.deepcopy(jobs),baseline_rows=[baseline[j['id']] for j in jobs]) for k in p['models']}
    for j in jobs:
        row=baseline[j['id']];assert C.sha(row['path'])==row['sha256']
        RN.inspect(p,RN.Base.C.E.N.S.arrays(row['path']),row)
    bad=copy.deepcopy(RN.Base.C.E.N.S.arrays(row['path']));bad['actions'][0,0]=np.float32(.123456)
    try:RN.inspect(p,bad,row)
    except AssertionError:pass
    else:raise AssertionError('Corrupt action accepted')
    bounds={j['id']:1360*((j['case']['step_cap']+99)//100)+4488 for j in jobs}
    bounds={k:v+v//4096+v//16384+65536 for k,v in bounds.items()};p['job_file_bounds']=bounds
    full_bound=4*sum(bounds.values());assert full_bound+16*2**20<p['max_bytes']
    used=C.used(C.ROOT/'stage/runs');assert used+p['max_bytes']+128*2**20<p['admission_bytes']
    p['max_physics']=4*sum(j['case']['step_cap'] for j in jobs);p['max_commands']=76
    checks=[]
    for key,model in p['models'].items():
        C.M.resource_wait(p['absolute_all_stop']);assert C.sha(model['path'])==model['sha256'];q=A.frozen(p,model['path']);assert q.phash()==model['policy_hash']
        with torch.no_grad():
            h=None
            for x in RN.Base.C.E.N.S.arrays(baseline[jobs[0]['id']]['path'])['states'][:3]:
                action,loc,h,_=q.step(torch.tensor(x,dtype=torch.float64)[None],h);assert not h.any() and torch.equal(action,loc.clamp(-1,1).float())
        checks.append(dict(key=key,model_sha256=model['sha256'],frozen=True,zero_carry=True))
    folder=C.OUT/'worker_preflight';folder.mkdir();wp=dict(p,out=str(folder),native_stop_epoch=time.time()+90,max_physics=1000)
    ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);left,right=ctx.Pipe();child=ctx.Process(target=RN.worker,args=(right,0,wp,counts));child.start();right.close()
    try:
        assert left.poll(40);assert left.recv()['state']=='READY' and os.sched_getaffinity(child.pid)=={8}
        for model in p['models'].values():
            left.send(dict(model=model['path'],job=jobs[0],seed=None,query=False,cancel_probe=True));assert left.poll(20);assert left.recv()['state']=='CANCEL_PASS' and sum(counts)==0
        left.send(None);child.join(10);assert child.exitcode==0
    finally:
        if child.is_alive():child.terminate();child.join(5)
        left.close()
    test=C.OUT/'helper_preflight';test.mkdir();(C.DOC/'helper_preflight').mkdir()
    C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(test/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t733-helper-test','--collect','--wait','--pipe','--property=Type=exec','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight']
    v=subprocess.run(cmd,capture_output=True,text=True);assert v.returncode==0,v.stderr
    assert time.time()<start+170
    for k in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(k,None)
    (C.DOC/'PREFLIGHT_CALLS.jsonl').touch(exist_ok=False)
    C.save(C.OUT/'prepared.json',p);C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',models=checks,full12_source_inspector=True,corrupt_payload_rejected=True,actual_both_worker_cancel=True,actual_helper=True,new_native=0,new_optimizer=0,raw_bound=full_bound,global_used=used,elapsed_seconds=time.time()-start))
    print('T733_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:C.save(C.DOC/'PREPARATION_FAILURE.json',dict(error=traceback.format_exc(),new_native=0,new_optimizer=0));raise
