"""Authorized zero-gradient/zero-native pipeline preflight before registration."""
from pathlib import Path
import importlib.util,sys,copy,time,os,json,types,subprocess,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t741_prepare_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE));import acquisition_native as RN
sys.path.insert(0,str(HERE));import bc_learning as L

def main():
    started=time.time();deadline=started+540;C.old_stopped();C.unit_stopped(C.UNIT);assert not (C.OUT/'prepared.json').exists()
    auth=C.read(C.DOC/'AUTHORIZATION.json');assert auth['learning_window_authorized'];assert time.time()+19920<auth['absolute_all_stop']
    RN.Base.G._real_affinity(0,{15});L.torch.set_num_threads(1);L.torch.use_deterministic_algorithms(True)
    import mujoco
    def forbidden(*a,**k):raise AssertionError('No pre-registration gradients/optimizer/native')
    mujoco.mj_step=forbidden;L.torch.Tensor.backward=forbidden;L.torch.autograd.grad=forbidden;L.torch.optim.Adam.step=forbidden
    p=C.read(C.ROOT/'stage/runs/t735_plastic_acquisition/protocol.json');p.update(C.read(p['_study_data']['path']))
    for key in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(key,None)
    p.update(auth);p['bc_model']=C.read(C.ROOT/'stage/runs/t735_plastic_acquisition/train/BC.json')['model'];p['bc_continuation_steps']=96
    p['new_RL']=False;p['new_learning']=True;p['max_bytes']=832*2**20;p['child_bytes']=384*2**20
    assignment=C.read(C.DOC/'FIXED_ASSIGNMENT.json')['rows'];prepared=[];models={};checks=[]
    p['frozen_teacher_model_paths']=sorted({x['teacher']['request']['model'] for x in assignment})
    def guard():assert time.time()<deadline;C.C.resources()
    for item in assignment:
        guard();teacher=item['teacher'];baseline=item['baseline'];modelpath=teacher['request']['model'];assert C.sha(modelpath)==teacher['loaded_model_sha256']
        q=C.A.frozen(p,modelpath);assert q.phash()==teacher['policy_hash'];arm=item['assigned_teacher']
        model=dict(path=modelpath,sha256=C.sha(modelpath),policy_hash=q.phash(),bytes=Path(modelpath).stat().st_size)
        if arm in models:assert model==models[arm]
        models[arm]=model
        for row in [teacher,baseline]:
            assert C.sha(row['path'])==row['sha256'];arr=RN.Base.C.E.N.S.arrays(row['path']);assert not arr['ownership'].any() and not arr['stochastic'].any();assert {k:C.A.digest(v) for k,v in arr.items()}==row['array_hashes']
        job=copy.deepcopy(baseline['request']['job']);job.update(source_path=baseline['path'],source_sha256=baseline['sha256'],recovery_first=item['recovery_first']);assert job['recovery_first']>0
        prepared.append(dict(id=item['id'],assigned_teacher=arm,BC_safe=item['BC_safe'],job=job))
        # Full positive teacher-native fixture with one forced-prefix decision.
        original=RN.Base.C.E.N.S.arrays(teacher['path']);fixture=dict(original);fixture['ownership']=original['ownership'].copy();fixture['ownership'][:1]=1;fixture['recovery_first']=C.A.np.asarray(1,C.A.np.int64);fixture['source_prefix_actions']=C.A.np.zeros_like(original['actions']);fixture['source_prefix_actions'][:1]=original['actions'][:1]
        fj=copy.deepcopy(teacher['request']['job']);fj.update(source_path=teacher['path'],source_sha256=teacher['sha256'],recovery_first=1)
        fr=dict(teacher,request=dict(teacher['request'],job=fj),array_hashes={k:C.A.digest(v) for k,v in fixture.items()});RN.inspect(p,fixture,fr)
        corrupt=dict(fixture);corrupt['actions']=fixture['actions'].copy();corrupt['actions'][0,0]+=.01
        try:RN.inspect(p,corrupt,fr)
        except AssertionError:pass
        else:raise AssertionError('Corrupt prefix accepted')
        checks.append(dict(id=item['id'],positive_full_payload=True,corrupt_prefix_rejected=True));del q
    p['recovery_assignment']=prepared;p['teacher_models']=models;p['recovery_max_physics']=2051584
    p['stochastic_recovery_assignment']=[x for x in prepared if not x['BC_safe']];assert len(p['stochastic_recovery_assignment'])==4
    p['recovery_seeds']={x['id']:[[20261126741,rep,p['training_ids'].index(x['id'])] for rep in range(4)] for x in p['stochastic_recovery_assignment']}
    p['existing_recovery_folder']=str(C.ROOT/'stage/runs/t740_recovery_aggregation/recovery')
    assert C.read(Path(p['existing_recovery_folder'])/'audit.json')['state']=='PASS'
    for panel,n in [('old403',4),('exposed174',4),('prospective24',1)]:p['panels'][panel]['exact_jobs']=p['panels'][panel]['exact_jobs'][:n]

    import gzip
    p['existing_BC_rows']=[json.loads(x) for x in gzip.decompress((C.ROOT/'stage/runs/t736_frozen_acquisition_probe/bc/cases.jsonl.gz').read_bytes()).decode().splitlines()]
    original_step=RN.F.FieldSession.step;captured=[]
    try:
        RN.F.FieldSession.step=lambda self,forced=None,owner=0,actor_active=True:captured.append((forced,owner,actor_active))
        for item in prepared:
            job=item['job'];x=RN.Session.__new__(RN.Session);x.first=job['recovery_first'];x.source=RN.Base.C.E.N.S.arrays(job['source_path']);x.prefix_actions=[];x.suffix_sample=False;x.q=types.SimpleNamespace(sample=False);x.rows=[None]*(x.first-1);x.step();assert captured[-1][1:]==(1,True) and C.A.np.array_equal(captured[-1][0],x.source['actions'][x.first-1]);x.rows=[None]*x.first;x.step();assert captured[-1]==(None,0,True)
    finally:RN.F.FieldSession.step=original_step
    # Actual spawned worker loads both architectures with cancellation before any step.
    folder=C.OUT/'worker_preflight';folder.mkdir();wp=dict(p,out=str(folder),native_stop_epoch=deadline,max_physics=1000)
    ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);left,right=ctx.Pipe();child=ctx.Process(target=RN.worker,args=(right,0,wp,counts));child.start();right.close();management=2
    try:
        assert left.poll(30);assert left.recv()['state']=='READY' and os.sched_getaffinity(child.pid)=={8}
        for arm in ['compact','replay50']:
            job=next(x['job'] for x in prepared if x['assigned_teacher']==arm);left.send(dict(model=models[arm]['path'],job=job,seed=None,query=False,cancel_probe=True));management+=1
            assert left.poll(20);assert left.recv()['state']=='CANCEL_PASS' and sum(counts)==0
        left.send(None);child.join(10);assert child.exitcode==0
    finally:
        if child.is_alive():child.terminate();child.join(5)
        left.close()
    test=C.OUT/'helper_preflight';test.mkdir();(C.DOC/'helper_preflight').mkdir();C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(test/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t741-helper-test','--collect','--wait','--pipe','--property=Type=exec','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight']
    r=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert r.returncode==0,r.stderr
    L.make(p);budget=C.read(C.DOC/'BUDGET_PROPOSAL.json');assert budget['output_structural_upper']<p['max_bytes'];outside=C.used(C.ROOT/'stage/runs')-C.used(C.OUT);assert outside+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    C.save(C.OUT/'prepared.json',p);C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',full12_source_checks=checks,management_commands=management,real_worker_both_teachers_zero_native=True,actual_helper=True,forced_prefix_boundary_dispatch=True,zero_gradient_optimizer=True,new_native=0,new_gradients=0,new_optimizer=0,actual_seconds=time.time()-started,learning_data_preflight='AFTER_REAL_RECOVERY_GATE_BEFORE_ANY_FORMAL_LEARNING',storage_structural_upper=budget['output_structural_upper'],resources=C.C.resources()))
    print('T741_PIPELINE_PREFLIGHT_PASS',flush=True)
if __name__=='__main__':
    try:main()
    except BaseException:C.save(C.DOC/'PREPARATION_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),new_native=0,new_optimizer=0,originals_preserved=True));raise
