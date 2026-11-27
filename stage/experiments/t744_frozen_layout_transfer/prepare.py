"""Immutable panel/reference preparation; no new geometry choice or native step."""
from pathlib import Path
import importlib.util,sys,json,gzip,time,os,copy,subprocess,traceback,shutil
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('t744_prepare_controller',HERE/'run.py');C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
import acquisition_native as RN
A,np,torch=C.A,C.A.np,C.A.torch

def main():
    begin=time.time();deadline=min(begin+540,C.read(C.DOC/'PREPARATION_BOUND.json')['absolute_stop']);C.old_stopped();C.unit_stopped(C.UNIT)
    if C.OUT.exists():
        assert (C.DOC/'preparation_failed_001/RECEIPT.json').exists()
        assert not (C.OUT/'prepared.json').exists() and not (C.OUT/'worker_preflight').exists()
    else:C.OUT.mkdir()
    RN.Base.G._real_affinity(0,{15});torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    import mujoco
    def forbidden(*a,**k):raise AssertionError('Frozen preparation forbids gradients/optimizer/native')
    mujoco.mj_step=forbidden;torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;torch.optim.Adam.step=forbidden
    old=C.read(C.ROOT/'stage/runs/t743_coupled_support/protocol.json');old.update(C.read(old['_study_data']['path']))
    p=copy.deepcopy(old)
    for k in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(k,None)
    layout=C.read(C.ROOT/'stage/runs/t713_unseen_layouts/protocol.json')
    jobs=copy.deepcopy(layout['new_jobs']);exact=copy.deepcopy(layout['new_exact_jobs'])
    p.update(id='T744_FROZEN_LAYOUT_TRANSFER',new_learning=False,new_learning_window_authorized=False,
        absolute_learning_stop=0,absolute_native_stop=deadline,absolute_all_stop=deadline,max_bytes=128*2**20,child_bytes=112*2**20,
        new_science_seconds=3000,new_audit_seconds=600,layout_rules=layout['layout_rules'],raw_sigma=[.05,.05])
    p['evaluation_model']=C.read(C.ROOT/'stage/runs/t743_coupled_support/fit/summary.json')['model']
    assert C.read(C.ROOT/'stage/runs/t743_coupled_support/fit/audit.json')['state']=='PASS'
    files=set();refs={}
    def source(path):files.add(str(Path(path)));return Path(path)
    def guard():assert time.time()<deadline;C.C.resources()
    for name,rel in [('compact','t713_unseen_layouts/new_compact'),('parent','t713_unseen_layouts/new_parent'),('B0','t713_unseen_layouts/new_B0')]:
        folder=C.ROOT/'stage/runs'/rel;s=C.read(source(folder/'summary.json'));audit=C.read(source(folder/'audit.json'))
        assert s['state']=='COMPLETE' and audit['state']=='PASS'
        path=source(folder/'cases.jsonl.gz');rr=[json.loads(x) for x in gzip.decompress(path.read_bytes()).decode().splitlines()];rr=[r for r in rr if not r.get('exact')]
        assert len(rr)==72 and {r['job_id'] for r in rr}=={j['id'] for j in jobs}
        by={r['job_id']:r for r in rr}
        for job in jobs:
            guard();row=by[job['id']];assert C.sha(source(row['path']))==row['sha256']
            assert row['request']['job']['case']==job['case'] and row['request']['job']['layout_id']==job['layout_id']
            a=RN.Base.C.E.N.S.arrays(row['path']);c=job['layout_initial_contract']
            assert A.digest(a['states'][0])==c['packet_hash'] and A.digest(a['initial_native_integration'])==c['native_hash']
            assert A.digest(a['task_goal_xy'])==c['goal_hash']
            assert a['scene_sha256'].dtype==np.uint8 and a['scene_sha256'].shape==(32,)
            assert a['scene_sha256'].tobytes().hex()==c['scene']
        assert C.sha(source(s['model']['path']))==s['model']['sha256']
        refs[name]=dict(model=s['model'],rows=rr,summary=s,source_folder=str(folder))
    assert refs['compact']['model']['policy_hash']==old['reference_models']['compact']['policy_hash']
    p['panels']=dict(layout72=dict(jobs=jobs,exact_jobs=exact,baseline_rows=refs['compact']['rows']))
    def bound(j):
        raw=1368*((j['case']['step_cap']+99)//100)+4488
        return raw+raw//4096+raw//16384+65536
    p['job_file_bounds']={j['id']:bound(j) for j in jobs}
    raw=sum(bound(j) for j in jobs+exact);assert raw+24*2**20<p['max_bytes']
    outside=C.outside_bytes();assert outside+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    assert shutil.disk_usage(C.ROOT).free>40*2**30
    model=p['evaluation_model'];assert C.sha(source(model['path']))==model['sha256']
    q=A.frozen(p,model['path']);assert q.phash()==model['policy_hash'];del q
    # Positive schema and corrupt reward rejection for a saved changed-scene history.
    fixture=refs['compact']['rows'][0];a=RN.Base.C.E.N.S.arrays(fixture['path']);a=dict(a,recovery_first=np.asarray(0,np.int64),source_prefix_actions=np.zeros_like(a['actions']))
    fr=dict(fixture,array_hashes={k:A.digest(v) for k,v in a.items()});RN.inspect(p,a,fr)
    bad=dict(a);bad['rewards']=a['rewards'].copy();bad['rewards'][0]+=.001
    try:RN.inspect(p,bad,fr)
    except AssertionError:pass
    else:raise AssertionError('Corrupt payload accepted')
    folder=C.OUT/'worker_preflight';folder.mkdir();wp=dict(p,out=str(folder),native_stop_epoch=deadline,max_physics=1000)
    ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);left,right=ctx.Pipe();child=ctx.Process(target=RN.worker,args=(right,0,wp,counts));child.start();right.close()
    try:
        assert left.poll(30);assert left.recv()['state']=='READY' and os.sched_getaffinity(child.pid)=={8}
        left.send(dict(model=model['path'],job=jobs[0],seed=None,query=False,cancel_probe=True));assert left.poll(30);assert left.recv()['state']=='CANCEL_PASS' and sum(counts)==0
        left.send(None);child.join(10);assert child.exitcode==0
    finally:
        if child.is_alive():child.terminate();child.join(5)
        left.close()
    test=C.OUT/'helper_preflight';test.mkdir();(C.DOC/'helper_preflight').mkdir()
    C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(test/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t744-helper-test','--collect','--wait','--pipe','--property=CPUAffinity=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight']
    result=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert result.returncode==0,result.stderr
    C.save(C.DOC/'REFERENCE_EVIDENCE.json',dict(references=refs,input_files=sorted(files),all_initial_layout_contracts_match=True,existing_reference_native_not_repeated=True))
    C.save(C.DOC/'BUDGET_PROPOSAL.json',dict(physics=5214528,commands=113,science_seconds=3000,audit_seconds=600,preparation_seconds=600,main_seconds=1800,audit_child_seconds=480,close_seconds=60,final_seconds=120,worst_seconds=3060,raw_upper=raw,structural_upper=raw+24*2**20,own_bytes=128*2**20,old_caps_unchanged=True))
    C.save(C.OUT/'prepared.json',p);C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',management_commands=3,real_candidate_loader_worker=True,changed_scene_factory_reused=True,full_payload_positive=True,corrupt_rejected=True,all72_reference_reset_contracts=True,helper_cgroup=True,Actor=0,Value=0,optimizer=0,native=0,elapsed_seconds=time.time()-begin))
    print('T744_ZERO_LEARNING_PREFLIGHT_PASS',flush=True)
if __name__=='__main__':
    try:main()
    except BaseException:
        name='PREPARATION_FAILURE_002.json' if (C.DOC/'PREPARATION_FAILURE.json').exists() else 'PREPARATION_FAILURE.json'
        C.save(C.DOC/name,dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
