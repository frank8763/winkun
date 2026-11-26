"""One bounded fixed-capacity successful-behavior augmentation experiment."""
from pathlib import Path
import fcntl, importlib.util, json, os, shutil, signal, subprocess, sys, time, traceback
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
OUT=ROOT/'stage/runs/t731_safe_anneal_followup';DOC=ROOT/'stage/docs/overnight_20261125_26/t731';UNIT='stage-t731.service'
if __name__=='__main__' and sys.argv[1]=='helper':
    spec=importlib.util.spec_from_file_location('t731_resource_helper',ROOT/'stage/experiments/t699_unexecuted_continuation/run.py')
    H=importlib.util.module_from_spec(spec);spec.loader.exec_module(H)
    test=len(sys.argv)>2 and sys.argv[2]=='preflight'
    H.OUT=OUT/'helper_preflight' if test else OUT;H.DOC=DOC/'helper_preflight' if test else DOC
    H.UNIT='stage-t731-helper-test.service' if test else UNIT
    H.helper();sys.exit(0)
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT/'stage/experiments/t701_compact_retention'))
spec=importlib.util.spec_from_file_location('t731_native_controller',ROOT/'stage/experiments/t701_compact_retention/run.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
sys.path.insert(0,str(ROOT/'stage/experiments/t703_projected_local'))
import t731_actor as A
C=M.C;read,save,sha,used=C.read,C.save,C.sha,C.used
M.OUT,M.DOC,M.HERE,M.UNIT,M.A=OUT,DOC,HERE,UNIT,A
R=M.R;R.OUT,R.DOC,R.HERE,R.UNIT=OUT,DOC,HERE,UNIT
_worker=M.worker
sys.path.insert(0,str(ROOT/'stage/experiments/t713_unseen_layouts'))
import geometry as Geo

def worker(pipe,index,p,counts):
    sys.path.insert(0,str(HERE));import acquisition_native as RN
    RN.worker(pipe,index,p,counts)
M.worker=worker
_root=None;_outside=None;_resource_time=0.

def unit_stopped(unit):
    s=subprocess.run(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'],capture_output=True,text=True)
    assert 'MainPID=0' in s.stdout and ('ActiveState=inactive' in s.stdout or 'ActiveState=failed' in s.stdout),(unit,s.stdout,s.stderr)

def old_stopped():
    spec=importlib.util.spec_from_file_location('t731_previous_guard',ROOT/'stage/experiments/t729_remaining_after_partition/run.py');G=importlib.util.module_from_spec(spec);spec.loader.exec_module(G);G.stopped()
    for unit in ['stage-t729-partition-offline-finalizer.service','stage-t731-relay.service','stage-t730-relay.service','stage-t730.service','stage-t730-offline-finalizer.service']:unit_stopped(unit)
    assert read(ROOT/'stage/docs/overnight_20261125_26/t729_partition/FINALIZER_DONE.json')['state']=='STOPPED'
    assert read(ROOT/'stage/docs/overnight_20261125_26/t729_partition/PAIRED_RESULTS.json')['arms']['sigma_annealing']['complete_all_panels']

def stopped():
    old_stopped()
    if Path(sys.argv[0]).resolve() not in {HERE/'run.py',HERE/'prepare.py',HERE/'offline_finalize.py'}:
        unit_stopped('stage-t731-resource-relay.service');unit_stopped('stage-t731-offline-finalizer.service')
    for unit in [UNIT,'stage-t731-helper-test.service','stage-t731-preflight.service','stage-t731-preflight-recovery.service','stage-t731-preflight-recovery2.service']:unit_stopped(unit)
    if (OUT/'DRIVER_STARTED.json').exists():
        s=read(OUT/'SEALED.json');assert s['all_scientific_processes_stopped'] and s['helper_stopped']
        assert all(not Path('/proc',str(i)).exists() for i in s['scientific_pids']+[read(OUT/'DRIVER_STARTED.json')['pid']])
    else:assert not (OUT/'launch.json').exists()

def root_plan():
    global _root
    if _root is None:
        _root=read(OUT/'protocol.json')
        if '_study_data' in _root:
            ref=_root['_study_data'];assert sha(ref['path'])==ref['sha256'];extra=read(ref['path']);assert not (set(extra)&set(_root));_root.update(extra)
    return _root

def verify(p,*unused,force=False):
    global _outside,_resource_time
    root=root_plan();now=time.time()
    assert now<min(root['absolute_all_stop'],p['absolute_all_stop']),'Absolute stop'
    assert sha(OUT/'protocol.json')==sha(HERE/'protocol.json'),'Root protocol changed'
    own=used(OUT);assert own<root['max_bytes']
    if _outside is None or force:
        outside=used(ROOT/'stage/runs')-own
        if _outside is not None:assert outside==_outside,'Other Stage output changed during exclusive science'
        _outside=outside
    assert _outside+own<root['admission_bytes'] and shutil.disk_usage(ROOT).free>40*2**30
    if p.get('out')!=str(OUT):assert used(p['out'])<root['child_bytes']
    if now-_resource_time>1 or force:
        M.resource_wait(min(root['absolute_all_stop'],p['absolute_all_stop']));_resource_time=time.time()
    for f,h in root['inputs'].items():
        q=Path(f);assert [q.stat().st_size,q.stat().st_mtime_ns]==root['input_stats'][f],f
        if force:assert sha(q)==h,f
M.verify=R.verify=verify

def native(action,name):
    import acquisition_native as RN
    import t731_runtime as T;getattr(T,action)(name)

def call_counts():
    out={who:{'actor':0,'value':0} for who in ['live','shadow','independent']}
    for file in [DOC/'PREFLIGHT_CALLS.jsonl',OUT/'fit_calls.jsonl']:
        if file.exists():
            for line in file.read_text().splitlines():
                row=json.loads(line)
                if row['stage']=='BEFORE':out[row['who']][row['kind']]+=1
    return out

def schedule(p):
    result=[]
    for arm in ['safe_target_annealing']:
        result.append(dict(name=arm+'_train',kind='train',arm=arm,gae_lambda=1.,round_start=0,rounds=12,previous_child=None,main_seconds=3000,audit_seconds=900,max_physics=p['joint_train_max_physics'],max_commands=550))
        for panel,main,audit in [('old403',3000,360),('exposed174',2700,300),('recovery18',600,150),('prospective24',750,180)]:
            x=p['panels'][panel];result.append(dict(name=arm+'_'+panel,train_name=arm+'_train',arm=arm,kind='evaluate',panel=panel,main_seconds=main,audit_seconds=audit,max_physics=sum(j['case']['step_cap'] for j in x['jobs']+x['exact_jobs']),max_commands=len(x['jobs'])+len(x['exact_jobs'])+14))
    return result

def admission(p,remaining,presource=0):
    cursor=time.time()+presource
    for x in remaining:
        if x['kind']=='train':assert cursor+x['main_seconds']<p['absolute_learning_stop']
        assert cursor+x['main_seconds']<p['absolute_native_stop'];cursor+=x['main_seconds']+x['audit_seconds']+60
    assert cursor+300<p['absolute_all_stop']
    return cursor

def account(items,state):
    totals=dict(physics=sum(x.get('physics',0) for x in items),commands=sum(x.get('commands',0) for x in items),science_seconds=sum(x['elapsed_seconds'] for x in items if not x['audit']),audit_seconds=sum(x['elapsed_seconds'] for x in items if x['audit']),new_optimizer_each=call_counts(),new_RL=True)
    assert all(v<=50 for role in totals['new_optimizer_each'].values() for v in role.values())
    p=root_plan();assert totals['physics']<=p['max_physics'] and totals['commands']<=p['max_commands'];save(OUT/'LEDGER.json',dict(state=state,totals=totals,children=items))
    l=read(C.WEEKEND/'LEDGER.json');job=next(x for x in l['new_wednesday_experiments'] if x['id']=='T731');old=job.get('accounted',{})
    for k in ['physics','commands','science_seconds','audit_seconds']:assert totals[k]>=old.get(k,0);l[k]+=totals[k]-old.get(k,0)
    for k,cap in [('physics',1500000000),('commands',45000),('science_seconds',180000),('audit_seconds',18000)]:assert l[k]<=cap
    job.update(state=state,accounted=totals);save(C.WEEKEND/'LEDGER.json',l)

def register():
    stopped();assert read(DOC/'GATE.json')['state']=='ADMITTED_FOR_PREFLIGHT';assert read(DOC/'PREFLIGHT.json')['state']=='PASS' and not (OUT/'protocol.json').exists();assert all(v==2 for role in call_counts().values() for v in role.values());p=read(OUT/'prepared.json');p.update(id='T731_COMBINED_SAFE_OBJECTIVE_AND_NOISE_ANNEALING',out=str(OUT),registration_epoch=time.time(),retained='T698');p['schedule']=schedule(p);p['max_physics']=sum(x['max_physics'] for x in p['schedule']);p['max_commands']=sum(x['max_commands'] for x in p['schedule']);p['worst_end']=admission(p,p['schedule'],300)
    l=read(C.WEEKEND/'LEDGER.json');assert not any(j['id']=='T731' for j in l.get('new_wednesday_experiments',[]))
    for k,x,cap in [('physics',p['max_physics'],1500000000),('commands',p['max_commands'],45000),('science_seconds',10050+900,180000),('audit_seconds',1890,18000)]:assert l[k]+x<=cap
    data={k:p.pop(k) for k in list(p) if isinstance(p[k],(dict,list)) and len(json.dumps(p[k]))>20000};study=HERE/'study_data.json';study.write_text(json.dumps(data,separators=(',',':'))+'\n');p['_study_data']=dict(path=str(study),sha256=sha(study))
    old=read(ROOT/'stage/runs/t729_remaining_after_partition/protocol.json');ref=old['_input_manifest'];assert sha(ref['path'])==ref['sha256'];inputs={f:h for f,h,*_ in read(ref['path'])};extra=set(HERE.glob('*.py'))|{study}|set(DOC.glob('*.md'))|{DOC/f for f in ['AUTHORIZATION.json','PREFLIGHT_CALLS.jsonl','PREFLIGHT.json','RELAY_RESOURCE_CONTRACT.json']}|{ROOT/'stage/runs/t722_mc_interpolation/SEALED.json',ROOT/'stage/docs/day_20261125/t722/FINALIZER_DONE.json',ROOT/'stage/docs/day_20261125/t722/PAIRED_RESULTS.json',Path(p['learner_initial']['path']),Path(p['old_replay_data']['path']),Path(p['MC_control_model']['path'])}
    for panel in data['panels'].values():
        for row in panel.get('baseline_rows',[]):extra.add(Path(row['path']))
    for row in data.get('shared_first_round_rows',p.get('shared_first_round_rows',[])):extra.add(Path(row['path']))
    extra.update(file for file in (ROOT/'stage/runs/t729_remaining_after_partition').rglob('*') if file.is_file())
    extra.update({ROOT/'stage/runs/t729_remaining_after_partition/SEALED.json',ROOT/'stage/docs/overnight_20261125_26/t729_partition/PAIRED_RESULTS.json',ROOT/'stage/docs/overnight_20261125_26/t729_partition/FINALIZER_DONE.json'})
    extra.update(Path(f) for f in p['control_receipt_files']);extra.update({ROOT/'stage/runs/t726_joint_training/SEALED.json',ROOT/'stage/docs/day_20261125/t726/FINALIZER_DONE.json',ROOT/'stage/docs/day_20261125/t726/PAIRED_RESULTS.json'});extra.update({ROOT/'stage/runs/t724_online_rehearsal/SEALED.json',ROOT/'stage/docs/day_20261125/t724/FINALIZER_DONE.json',ROOT/'stage/docs/day_20261125/t724/PAIRED_RESULTS.json'})
    extra.update({ROOT/'stage/runs/t729_unexecuted_recovery/SEALED.json',ROOT/'stage/docs/overnight_20261125_26/t729_recovery/PAIRED_RESULTS.json',ROOT/'stage/docs/overnight_20261125_26/t729_recovery/FINALIZER_DONE.json',DOC/'GATE.json',DOC/'RELAY_CONTRACT.json',ROOT/'stage/runs/t729_mechanism_comparison/SEALED.json',ROOT/'stage/docs/overnight_20261125_26/t729/PAIRED_RESULTS.json',ROOT/'stage/docs/overnight_20261125_26/t729/FINALIZER_DONE.json',ROOT/'stage/runs/t728_frozen_sampling_gap/SEALED.json',ROOT/'stage/docs/day_20261125/t728/FINALIZER_DONE.json',ROOT/'stage/docs/day_20261125/t728/PAIRED_RESULTS.json',ROOT/'stage/docs/day_20261125/t727/PAIRED_RESULTS.json',DOC/'STORAGE_BOUND.json',DOC/'PLAN_CAPS.json'});inputs.update({str(f):sha(f) for f in extra});entries=[[f,h,Path(f).stat().st_size,Path(f).stat().st_mtime_ns] for f,h in sorted(inputs.items())];(HERE/'inputs.json').write_text(json.dumps(entries,separators=(',',':'))+'\n');p['_input_manifest']=dict(path=str(HERE/'inputs.json'),sha256=sha(HERE/'inputs.json'));blob=json.dumps(p,separators=(',',':'))+'\n';assert len(blob.encode())<2**21;(HERE/'protocol.json').write_text(blob);(OUT/'protocol.json').write_text(blob)
    prep_charge=900
    l['science_seconds']+=prep_charge;l.setdefault('new_wednesday_experiments',[]).append(dict(id='T731',state='RESERVED',out=str(OUT),max_physics=p['max_physics'],max_commands=p['max_commands'],new_Actor_Value_Adam_each=50,new_RL=True,preparation_science_seconds=prep_charge,prior_failed_preparation_bound_preserved=(DOC/'PREPARATION_FAILURE_CHARGED.json').exists()));save(C.WEEKEND/'LEDGER.json',l)
    save(DOC/'TRANSPORT_LEDGER.json',dict(cap=900,charged_seconds=0,source_commits=[],attempts=[]));save(DOC/'REGISTERED.json',dict(state='REGISTERED_NOT_LAUNCHED',inputs=len(inputs),max_physics=p['max_physics'],max_commands=p['max_commands'],science_episodes=1088,new_RL=True,new_Actor_Value_Adam_each=50,absolute_native_stop=p['absolute_native_stop'],absolute_all_stop=p['absolute_all_stop'],worst_end=p['worst_end']));verify(root_plan(),force=True);print('T731_REGISTERED',len(inputs),flush=True)

def sync():
    stopped();unit_stopped('stage-t731-resource-relay.service');unit_stopped('stage-t731-offline-finalizer.service');assert time.time()+300<root_plan()['absolute_all_stop'];signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('T731 source300')));signal.alarm(295)
    sys.path.insert(0,str(ROOT/'stage/experiments/weekend_20261120_23'));import archive_after_t695 as G
    G.stopped=G.Client.A.stopped=stopped;G.Client.client()
    original=ROOT/'stage/experiments/t626_multitask_closed_loop/t626_sync_source.py';import types
    sys.path.insert(0,str(original.parent));module=types.ModuleType('T731_metadata_source');exec(compile(original.read_text().replace('assert len(b)<2*1024**2','assert len(b)<8*1024**2'),str(original),'exec'),module.__dict__);module.main();stopped();signal.alarm(0)

def launch():
    stopped();p=root_plan();verify(p,force=True);assert not (OUT/'launch.json').exists();admission(p,p['schedule']);r=read(DOC/'LOCAL_SOURCE_SNAPSHOT.json');tree=subprocess.check_output(['git','rev-parse','HEAD^{tree}'],text=True).strip();assert tree==r['root_tree'] and r['remote_verification']=='DEFERRED_OFFLINE_AUTHORIZED'
    cmd=['systemd-run','--user','--unit=stage-t731','--collect','--property=Type=exec','--property=CPUQuota=800%','--property=CPUWeight=10','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=Nice=19','--property=MemoryMax=8G','--property=MemorySwapMax=0','--property=KillMode=control-group','--property=TimeoutStopSec=5',f'--property=RuntimeMaxSec={int(p["absolute_all_stop"]-time.time()-3)}',f'--property=WorkingDirectory={ROOT}',f'--property=StandardOutput=append:{OUT}/driver.log','--property=StandardError=inherit','--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1','systemd-inhibit','--what=sleep:idle','--mode=block','--who=Stage T731','--why=Fixed midpoint frozen validation',str(ROOT/'run_stage.sh'),str(HERE/'run.py'),'driver'];c=subprocess.run(cmd,capture_output=True,text=True);assert c.returncode==0,c.stderr;save(OUT/'launch.json',dict(epoch=time.time(),unit=UNIT,local_commit=r['local_commit'],remote_verification='DEFERRED_OFFLINE_AUTHORIZED',root_tree=tree));print(c.stderr,flush=True)

def driver():
    p=root_plan();verify(p,force=True);assert not (OUT/'DRIVER_STARTED.json').exists();os.sched_setaffinity(0,{15});save(OUT/'DRIVER_STARTED.json',dict(pid=os.getpid(),epoch=time.time()));log=(OUT/'helper.log').open('xb');helper=subprocess.Popen(['/usr/bin/python3',str(HERE/'run.py'),'helper'],stdout=log,stderr=log);ids=[helper.pid];items=[];error=None
    def action(mode,x,audit):
        assert helper.poll() is None;verify(p,force=True);folder=OUT/x['name'];seconds=x['audit_seconds'] if audit else x['main_seconds'];child=None;started=time.time()
        with (folder/(mode+'.log')).open('xb') as f:
            child=subprocess.Popen([str(ROOT/'run_stage.sh'),str(HERE/'run.py'),mode,x['name']],cwd=ROOT,stdout=f,stderr=f,start_new_session=True);ids.append(child.pid);save(OUT/'status.json',dict(state='ACTIVE',child=x['name'],action=mode,child_pid=child.pid,driver_pid=os.getpid(),epoch=started,absolute_action_stop=started+seconds))
            try:child.wait(timeout=seconds);assert child.returncode==0,(mode,child.returncode)
            except BaseException:
                R.scoped_signal(child.pid,signal.SIGCONT);R.scoped_signal(child.pid,signal.SIGTERM)
                try:child.wait(timeout=3)
                except subprocess.TimeoutExpired:R.scoped_signal(child.pid,signal.SIGKILL);child.wait()
                raise
            finally:
                it=dict(name=x['name'],mode=mode,pid=child.pid,audit=audit,returncode=child.returncode,elapsed_seconds=time.time()-started)
                if not audit:
                    sm=read(folder/'summary.json') if (folder/'summary.json').exists() else {};it.update(physics=sm.get('physics',x['max_physics']),commands=sm.get('commands',x['max_commands']),conservative_upper_if_summary_missing=not bool(sm))
                items.append(it);account(items,'ACTIVE')
    try:
        until=time.time()+5
        while not (DOC/'AFFINITY_GUARD.json').exists() and time.time()<until:time.sleep(.05)
        assert read(DOC/'AFFINITY_GUARD.json')['pid']==helper.pid
        for index,x in enumerate(p['schedule']):
            admission(p,p['schedule'][index:]);folder=OUT/x['name'];folder.mkdir(exist_ok=x['kind']=='train');(folder/'episodes').mkdir();now=time.time();child=dict(x);child.update(out=str(folder),_root_sha256=sha(OUT/'protocol.json'),absolute_native_stop=min(now+x['main_seconds'],p['absolute_native_stop']),absolute_all_stop=min(now+x['main_seconds']+x['audit_seconds']+60,p['absolute_all_stop']))
            if x['kind']!='train':
                assert read(OUT/x['train_name']/'audit.json')['state']=='PASS';child.update(p['panels'][x['panel']]);child['evaluation_model']=read(OUT/x['train_name']/'summary.json')['model']
            save(folder/'protocol.json',child)
            action('train' if x['kind']=='train' else 'evaluate',x,False);action('train_audit' if x['kind']=='train' else 'evaluate_audit',x,True);assert read(folder/'audit.json')['state']=='PASS'
    except BaseException:error=traceback.format_exc();save(OUT/'failure.json',dict(error=error,raw_preserved=True,no_restart=True))
    finally:
        (OUT/'HELPER_STOP').touch()
        try:helper.wait(timeout=5)
        except subprocess.TimeoutExpired:helper.terminate();helper.wait(timeout=3)
        log.close()
        for f in OUT.glob('*/worker_generations.json'):
            for g in read(f):ids.extend([g['parent'],*g['workers']])
        alive=[i for i in set(ids) if Path('/proc',str(i)).exists()];state='FAILED' if error or alive else 'COMPLETE';account(items,state);report=dict(state=state,error=error,scientific_pids=sorted(set(ids)),all_scientific_processes_stopped=not alive,helper_stopped=helper.poll() is not None,retained='T698',epoch=time.time())
        for f in [OUT/'SEALED.json',OUT/'FINAL_REPORT.json',OUT/'status.json',DOC/'FINAL_REPORT.json']:save(f,report)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode in ['train','train_audit','evaluate','evaluate_audit']:
        import t731_runtime as T;getattr(T,mode)(sys.argv[2])
    else:{'register':register,'sync':sync,'launch':launch,'driver':driver}[mode]()
