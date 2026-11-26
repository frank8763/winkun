"""Exclusive scientific child, complete fresh blocks and independent replay."""
from pathlib import Path
import sys,os,fcntl,gzip,json,time,copy,traceback,subprocess,signal
import importlib.util
_spec=importlib.util.spec_from_file_location('t741_runtime_controller',Path(__file__).resolve().parent/'run.py');C=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(C)
import bc_learning as L
sys.path.insert(0,str(Path(__file__).resolve().parent))
import acquisition_native as RN
A,N=C.A,C.M.N
torch,np,digest=L.torch,L.np,L.digest

def setup(name):
    RN.Base.G._real_affinity(0,set(range(8,16)));p=dict(C.root_plan());child=C.read(C.OUT/name/'protocol.json');assert child['_root_sha256']==C.sha(C.OUT/'protocol.json');p.update(child)
    N.OUT,N.DOC,N.HERE=C.OUT,C.DOC,C.HERE;N.verify=C.verify;N.worker=RN.worker;N.A.frozen=A.frozen;N.BASE_INSPECT=RN.inspect
    N.setup(p);N.S.verify=C.verify;N.S.N.inspect=RN.inspect
    from receive_guard import receive
    N.T.R.N.Pool.receive=receive
    torch.set_num_threads(1);return p

def pool(rt):
    folder=Path(rt.p['out']);file=folder/'worker_generations.json';old=C.read(file) if file.exists() else []
    rt.pool=N.T.R.N.Pool(dict(rt.p,out=str(folder),native_stop_epoch=rt.deadline),rt.counts,rt.guard)
    new=C.read(file);C.save(file,old+new)
    if old:rt.commands+=14

def event(who,rnd):
    def emit(kind,stage,k):
        with (C.OUT/'fit_calls.jsonl').open('a') as f:f.write(json.dumps(dict(who=who,round=rnd,kind=kind,stage=stage,k=k))+'\n')
    return emit

def rows(folder):return [json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
def checkrows(p,folder):
    values=rows(folder);by={r['path']:r for r in values};assert len(by)==len(values)
    for r in values:
        C.verify(p);assert Path(r['path']).stat().st_size<=p['job_file_bounds'][r['job_id']];assert C.sha(r['path'])==r['sha256'] and C.sha(r['request']['model'])==r['loaded_model_sha256']
        RN.inspect(p,RN.Base.C.E.N.S.arrays(r['path']),r)
        if r.get('exact'):assert r['array_hashes']==by[r['reference_path']]['array_hashes'] and r['integration_sha256']==by[r['reference_path']]['integration_sha256']
    return values

def fit_affinity(folder,stage,cpu=15):
    for task in Path('/proc/self/task').iterdir():
        try:RN.Base.G._real_affinity(int(task.name),{cpu})
        except ProcessLookupError:pass
    torch.set_num_threads(1)
    torch.mm(torch.ones((256,256),dtype=torch.float64),torch.ones((256,256),dtype=torch.float64))
    masks={t.name:sorted(os.sched_getaffinity(int(t.name))) for t in Path('/proc/self/task').iterdir()}
    assert masks and all(v==[cpu] for v in masks.values())
    C.save(folder/(stage+'_THREAD_AFFINITY.json'),dict(threads=masks,fit_threads=torch.get_num_threads(),cpu_set=[cpu]))

def training_data(p,arm,guard):
    assert C.read(C.OUT/'recovery/audit.json')['state']=='PASS'
    gate=C.read(C.OUT/'recovery/gate.json');nominal={};corrected={}
    for source in p['demo_sources']:
        guard();assert C.sha(source['path'])==source['sha256']
        with np.load(source['path'],allow_pickle=False) as a:
            nominal[source['id']]=dict(id=source['id'],first=0,x=torch.tensor(a['states'],dtype=torch.float64),y=torch.tensor(a['actions'],dtype=torch.float64))
    for r in gate['selected_rows']:
        guard();assert C.sha(r['path'])==r['sha256'];assert N.T.Prior.safe(r)
        a=RN.Base.C.E.N.S.arrays(r['path']);RN.inspect(p,a,r)
        corrected[r['job_id']]=dict(id=r['job_id'],first=int(a['recovery_first']),x=torch.tensor(a['states'],dtype=torch.float64),y=torch.tensor(a['actions'],dtype=torch.float64))
    assert set(corrected)==set(gate['qualified_ids'])
    return L.slots(p,nominal,corrected,set(gate['qualified_ids']),arm)

def train(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);N.T.R.E.L.install_stop_handlers()
    assert C.read(C.OUT/'learning_preflight/PREFLIGHT.json')['state']=='PASS'
    owner=C.read(C.OUT/'training_pair/TRAIN_PAIR_STARTED.json');assert owner['pid']==os.getppid() and Path('/proc',str(owner['pid'])).exists()
    started=time.time();obj=L.make(p);error=None;model=None;fit_affinity(folder,'train',p['fit_cpu'])
    def guard():C.verify(p);assert time.time()<min(p['absolute_learning_stop'],p['absolute_native_stop'])-5
    try:
        data=training_data(p,p['arm'],guard);initial=L.write_state(folder/'initial_state.pt.gz',L.state(obj))
        fit=L.fit(obj,data,p,guard,event('live',name));after=L.write_state(folder/'trained_state.pt.gz',L.state(obj))
        shadow=L.make(p);check=L.fit(shadow,data,p,guard,event('shadow',name));assert check==fit and digest(L.state(shadow))==digest(L.state(obj));del shadow
        model=L.export(obj[0],p,folder/'model.pt.gz',new_RL=False);assert A.frozen(p,model['path']).phash()==obj[0].phash()
        C.save(folder/'FIT.json',dict(initial=initial,trained=after,fit=fit,model=model,slot_manifest=[dict(id=g['id'],first=g['first'],origin=g['origin'],decisions=len(g['x'])-g['first']) for g in data]))
    except BaseException:error=traceback.format_exc();C.save(folder/'failure.json',dict(error=error,raw_preserved=True,no_restart=True))
    finally:
        C.save(folder/'summary.json',dict(state='FAILED' if error else 'COMPLETE',pid=os.getpid(),error=error,model=model,physics=0,commands=0,elapsed_seconds=time.time()-started,new_RL=False,formal_Actor_each=96,formal_Value_each=0))
    assert error is None,error

def train_audit(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);summary=C.read(folder/'summary.json');assert summary['state']=='COMPLETE' and not Path('/proc',str(summary['pid'])).exists()
    started=time.time();fit_affinity(folder,'audit')
    def guard():C.verify(p);assert time.time()<min(started+p['audit_seconds'],p['absolute_learning_stop'],p['absolute_all_stop'])-5
    data=training_data(p,p['arm'],guard);obj=L.make(p);rec=C.read(folder/'FIT.json');assert digest(L.state(obj))==rec['initial']['state_hash']
    result=L.fit(obj,data,p,guard,event('independent',name));assert result==rec['fit'] and digest(L.state(obj))==rec['trained']['state_hash']
    assert A.frozen(p,rec['model']['path']).phash()==obj[0].phash();C.verify(p,force=True)
    C.save(folder/'audit.json',dict(state='PASS',new_branch_Actor_independent=96,Value=0,new_native=0,all_optimizer_states_exact=True,full_student_carry_prefix_mask=True,new_RL=False,old_T735_training_audit='MISSING_UNCHANGED'))

def learning_preflight(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);started=time.time();fit_affinity(folder,'preflight')
    def guard():C.verify(p);assert time.time()<min(p['absolute_native_stop'],p['absolute_learning_stop'])-5
    results={};times={};digests={}
    nominal=C.read(C.DOC/'PRELEARNING_KERNEL.json');assert nominal['state']=='PASS'
    times['nominal_control']=nominal['step_seconds'];digests['nominal_control']=nominal['state_hash'];results['nominal_control']=nominal['trace']
    for arm in ['qualified_augmentation']:
        data=training_data(p,arm,guard);rr=[];ss=[];ts=[]
        for who in ['live','shadow','independent']:
            guard();obj=L.make(p);begin=time.time();rr.append(L.fit(obj,data,p,guard,event(who,'discarded_preflight_'+arm),steps=1));ts.append(time.time()-begin);ss.append(digest(L.state(obj)))
            clone=L.make(p);L.load(clone,L.state(obj));assert digest(L.state(clone))==ss[-1]
        assert rr[0]==rr[1]==rr[2] and len(set(ss))==1
        # 30% margin over current measured slowest step plus state/setup overhead.
        step=max(ts);main=3000 if arm=='nominal_control' else 4500;audit=1500 if arm=='nominal_control' else 2400
        assert step*192*1.3+120<main and step*96*1.3+90<audit,('Full remaining fit budget not admitted',arm,step)
        results[arm]=rr[0];times[arm]=ts;digests[arm]=ss[0]
    C.save(folder/'PREFLIGHT.json',dict(state='PASS',both_arms_three_role_exact=True,Actor_each=2,Value=0,new_native=0,step_seconds=times,state_hashes=digests,results=results,elapsed_seconds=time.time()-started))
    C.save(folder/'summary.json',dict(state='COMPLETE',pid=os.getpid(),physics=0,commands=0,elapsed_seconds=time.time()-started))


def evaluate(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);N.T.R.E.L.install_stop_handlers();model=p['evaluation_model']
    assert C.sha(model['path'])==model['sha256'];assert A.frozen(p,model['path']).phash()==model['policy_hash']
    # Entire same-panel, same-policy result is reused before a single new step.
    prior=C.OUT/('nominal_control_'+p['panel'])
    if p['arm']=='qualified_augmentation' and (prior/'audit.json').exists():
        source=C.read(prior/'summary.json')
        if source['model']['policy_hash']==model['policy_hash']:
            assert C.read(prior/'audit.json')['state']=='PASS'
            C.save(folder/'summary.json',dict(source,pid=os.getpid(),model=model,physics=0,commands=0,reused_from=str(prior),elapsed_seconds=0.));return
    lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);rt=N.S.NativeRuntime(p);error=None;fresh=[];started=time.time();reused=[]
    try:
        jobs=list(p['jobs']);exact_jobs=list(p['exact_jobs'])
        if model['policy_hash']==p['bc_model']['policy_hash']:
            existing={r['job_id']:r for r in p['existing_BC_rows'] if not r.get('exact')};existing_exact={r['job_id']:r for r in p['existing_BC_rows'] if r.get('exact')}
            take={j['id'] for j in jobs}&set(existing)
            for j in jobs:
                if j['id'] not in take:continue
                r=existing[j['id']];assert r['request']['job']['case']==j['case'] and r['policy_hash']==model['policy_hash']
                for key in ['fullfield_start_pose','fullfield_goal_xy','start_pose','goal_xy']:
                    assert r['request']['job'].get(key)==j.get(key),(j['id'],key)
                assert C.sha(r['path'])==r['sha256'];reused.append(dict(r,reused_existing=True));fresh.append(reused[-1])
            for j in exact_jobs:
                if j['id'] in take:
                    r=existing_exact[j['id']];assert C.sha(r['path'])==r['sha256'];reused.append(dict(r,reused_existing=True))
            jobs=[j for j in jobs if j['id'] not in take];exact_jobs=[j for j in exact_jobs if j['id'] not in take]
            for r in reused:
                rt.rows.append(r)
                with gzip.open(folder/'cases.jsonl.gz','ab') as f:f.write((json.dumps(r)+'\n').encode())
        pool(rt)
        for off in range(0,len(jobs),28):fresh +=[r for a,r in rt.request(jobs[off:off+28],model,'fresh',True)]
        by={r['job_id']:r for r in fresh};rt.request(exact_jobs,model,'exact',True,[by[j['id']] for j in exact_jobs])
    except BaseException:error=traceback.format_exc();C.save(folder/'failure.json',dict(error=error,raw_preserved=True,no_restart=True))
    finally:
        N.T.close(rt);safe=[r['job_id'] for r in fresh if N.T.Prior.safe(r)]
        C.save(folder/'summary.json',dict(state='FAILED' if error else 'COMPLETE',pid=os.getpid(),error=error,model=model,physics=sum(rt.counts),commands=rt.commands+7,success=len(safe),success_ids=sorted(safe),total=len(p['jobs']),collision_ids=[r['job_id'] for r in fresh if r['collision']],timeout_ids=[r['job_id'] for r in fresh if not r['success'] and not r['collision']],boundary_ids=[r['job_id'] for r in fresh if r.get('field_boundary')],reused_existing_rows=len(reused),elapsed_seconds=time.time()-started));fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    assert error is None,error

def evaluate_audit(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);s=C.read(folder/'summary.json');assert s['state']=='COMPLETE' and not Path('/proc',str(s['pid'])).exists()
    if s.get('reused_from'):
        source=Path(s['reused_from']);ss=C.read(source/'summary.json');assert C.read(source/'audit.json')['state']=='PASS' and ss['model']['policy_hash']==s['model']['policy_hash']
        assert C.read(source/'protocol.json')['panel']==p['panel'];C.save(folder/'audit.json',dict(state='PASS',reuse_verified_same_policy_panel=True,source=str(source),new_native=0));return
    rr=checkrows(p,folder);fresh=[r for r in rr if not r.get('exact')];assert len(fresh)==len(p['jobs']) and {r['job_id'] for r in fresh}=={j['id'] for j in p['jobs']}
    assert len(rr)==len(p['jobs'])+len(p['exact_jobs']);assert sum(r['physics'] for r in rr if not r.get('reused_existing'))==s['physics']<=p['max_physics'];assert s['commands']==len([r for r in rr if not r.get('reused_existing')])+14<=p['max_commands']
    assert all(r['loaded_model_sha256']==s['model']['sha256'] or (r.get('reused_existing') and r['loaded_model_sha256']==p['bc_model']['sha256'] and r['policy_hash']==s['model']['policy_hash']) for r in rr)
    base={r['job_id']:r for r in p.get('baseline_rows',[])}
    for r in fresh:
        a=RN.Base.C.E.N.S.arrays(r['path'])
        if r['job_id'] in base:
            b=RN.Base.C.E.N.S.arrays(base[r['job_id']]['path'])
            for k in ['states','poses','history_poses','history_goals','history_times']:assert np.array_equal(a[k][0],b[k][0]),('initial',r['job_id'],k)
            for k in ['initial_native_integration','task_goal_xy','scene_sha256']:assert np.array_equal(a[k],b[k]),('initial',r['job_id'],k)
        if 'prospective_initial' in r['request']['job']:
            c=r['request']['job']['prospective_initial'];assert digest(a['states'][0])==c['packet_hash'] and digest(a['initial_native_integration'])==c['native_hash'] and digest(a['scene_sha256'])==c['scene_hash'] and digest(a['task_goal_xy'])==c['goal_hash']
    assert sorted(r['job_id'] for r in fresh if N.T.Prior.safe(r))==s['success_ids'];C.verify(p,force=True)
    C.save(folder/'audit.json',dict(state='PASS',rows=len(rr),full_owncarry_prefix_density_all_payload_exact=True,all_initial_scene_goal_packet_baseline_pairing=True,new_native=0,new_learning=0))


def recovery(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);N.T.R.E.L.install_stop_handlers()
    lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rt=N.S.NativeRuntime(p);error=None;fresh=[];started=time.time()
    try:
        pool(rt)
        for teacher in ['compact','replay50']:
            assigned=[x for x in p['stochastic_recovery_assignment'] if x['assigned_teacher']==teacher]
            jobs=[x['job'] for x in assigned for _ in range(4)];seeds=[z for x in assigned for z in p['recovery_seeds'][x['id']]]
            if not jobs:continue
            model=p['teacher_models'][teacher]
            rr=[r for a,r in rt.request(jobs,model,'stochastic_'+teacher,True,seeds=seeds)];fresh.extend(rr)
            rt.request(jobs,model,'exact_stochastic_'+teacher,True,rr,seeds=seeds)
    except BaseException:error=traceback.format_exc();C.save(folder/'failure.json',dict(error=error,raw_preserved=True,no_restart=True))
    finally:
        N.T.close(rt)
        C.save(folder/'summary.json',dict(state='FAILED' if error else 'COMPLETE',pid=os.getpid(),error=error,physics=sum(rt.counts),commands=rt.commands+7,success=sum(N.T.Prior.safe(r) for r in fresh),total=16,collision=sum(r['collision'] for r in fresh),timeout=sum(not r['success'] and not r['collision'] for r in fresh),elapsed_seconds=time.time()-started,new_learning=0))
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    assert error is None,error

def recovery_audit(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);sm=C.read(folder/'summary.json');assert sm['state']=='COMPLETE' and not Path('/proc',str(sm['pid'])).exists()
    rr=rows(folder);by={r['path']:r for r in rr};assert len(rr)==len(by)==32
    fixed={x['id']:x for x in p['recovery_assignment']};fresh=[r for r in rr if not r.get('exact')]
    assert len(fresh)==16;expected=[]
    for teacher in ['compact','replay50']:
        expected.extend((x['id'],seed) for x in p['stochastic_recovery_assignment'] if x['assigned_teacher']==teacher for seed in p['recovery_seeds'][x['id']])
    assert [(r['job_id'],r['seed']) for r in fresh]==expected
    for r in rr:
        C.verify(p);assert C.sha(r['path'])==r['sha256'] and Path(r['path']).stat().st_size<=p['job_file_bounds'][r['job_id']]
        original=fixed[r['job_id']];model=p['teacher_models'][original['assigned_teacher']]
        assert r['loaded_model_sha256']==model['sha256'] and r['policy_hash']==model['policy_hash']
        assert r['request']['job']==original['job']
        RN.inspect(p,RN.Base.C.E.N.S.arrays(r['path']),r)
        if r.get('exact'):assert r['array_hashes']==by[r['reference_path']]['array_hashes'] and r['integration_sha256']==by[r['reference_path']]['integration_sha256']
    assert sum(r['physics'] for r in rr)==sm['physics']<=p['max_physics'] and len(rr)+14==sm['commands']<=p['max_commands']
    assert C.read(Path(p['existing_recovery_folder'])/'audit.json')['state']=='PASS'
    old=[r for r in rows(Path(p['existing_recovery_folder'])) if not r.get('exact')]
    assert len(old)==12 and {r['job_id'] for r in old}==set(p['training_ids'])
    selected=[];fail_ids={x['id'] for x in p['stochastic_recovery_assignment']};recovered=[]
    for jid in p['training_ids']:
        if jid in fail_ids:
            good=[r for r in fresh if r['job_id']==jid and N.T.Prior.safe(r)]
            if good:selected.append(good[0]);recovered.append(jid)
        else:
            r=next(r for r in old if r['job_id']==jid)
            assert C.sha(r['path'])==r['sha256'];RN.inspect(p,RN.Base.C.E.N.S.arrays(r['path']),r)
            if N.T.Prior.safe(r):selected.append(r)
    assert len(selected)>=6
    C.save(folder/'gate.json',dict(state='FIXED_FULL_COLLECTION_VERIFIED_NOT_A_GLOBAL_STOP_GATE',qualified_ids=[r['job_id'] for r in selected],selected_rows=selected,BC_failed_ID_recovery=recovered,useful_correction=bool(recovered),all_fixed_noise_outcomes_reported=True,existing_deterministic_rows_reused_without_native=12,selection_rule='first_verified_safe_seed_in_preregistered_order_for_BC_failed4;existing_T740_safe_rows_for_other8',nominal_fallback_ids=sorted(set(p['training_ids'])-{r['job_id'] for r in selected}),both_training_arms_continue_even_if_failed4_recovered0=True))
    C.verify(p,force=True);C.save(folder/'audit.json',dict(state='PASS',rows=32,all_prefix_carry_native_scene_goal_sources_exact=True,teacher_own_carry_from_actual_BC_prefix=True,common_fixed_seed_order_verified=True,new_native=0,new_learning=0))

def train_pair(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);N.T.R.E.L.install_stop_handlers();started=time.time();children=[];error=None
    lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    C.save(folder/'TRAIN_PAIR_STARTED.json',dict(pid=os.getpid(),children=[],epoch=started))
    try:
        for arm in ['nominal_control','qualified_augmentation']:
            f=(C.OUT/arm/'parallel_train.log').open('xb')
            child=subprocess.Popen([str(C.ROOT/'run_stage.sh'),str(C.HERE/'run.py'),'train',arm],cwd=C.ROOT,stdout=f,stderr=f)
            f.close();children.append((child,arm,time.time()))
            C.save(folder/'TRAIN_PAIR_STARTED.json',dict(pid=os.getpid(),children=[c.pid for c,_,_ in children],epoch=started))
        while any(c.poll() is None for c,_,_ in children):
            C.verify(p)
            for child,arm,begin in children:
                cp=C.read(C.OUT/arm/'protocol.json')
                assert child.poll() in [None,0],(arm,child.returncode)
                if child.poll() is None:assert time.time()<begin+cp['main_seconds']-5,(arm,'original child main deadline')
            time.sleep(.2)
        assert all(c.returncode==0 for c,_,_ in children)
    except BaseException:error=traceback.format_exc();C.save(folder/'failure.json',dict(error=error,raw_preserved=True,no_restart=True))
    finally:
        for child,_,_ in children:
            if child.poll() is None:child.terminate()
        for child,_,_ in children:
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
        C.save(folder/'summary.json',dict(state='FAILED' if error else 'COMPLETE',pid=os.getpid(),error=error,physics=0,commands=0,elapsed_seconds=time.time()-started,parallel_cores=[14,15],charged_science_seconds=sum(C.read(C.OUT/arm/'summary.json')['elapsed_seconds'] if (C.OUT/arm/'summary.json').exists() else C.read(C.OUT/arm/'protocol.json')['main_seconds'] for _,arm,_ in children)+max(0.,time.time()-started-max((time.time()-begin for _,_,begin in children),default=0.)),new_RL=False))
    assert error is None,error

def train_pair_audit(name):
    p=setup(name);folder=Path(p['out']);C.verify(p,force=True);sm=C.read(folder/'summary.json');assert sm['state']=='COMPLETE' and not Path('/proc',str(sm['pid'])).exists()
    started=time.time()
    for arm in ['nominal_control','qualified_augmentation']:
        train_audit(arm)
        assert C.read(C.OUT/arm/'audit.json')['state']=='PASS'
    C.save(folder/'audit.json',dict(state='PASS',both_independent96_exact=True,no_parallel_science_during_independent=True,elapsed_seconds=time.time()-started,new_RL=False))
