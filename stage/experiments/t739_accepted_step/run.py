"""One bounded full-network TD3 learnability qualification."""
from pathlib import Path
import fcntl, importlib.util, json, os, shutil, signal, subprocess, sys, time, traceback
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
OUT=ROOT/'stage/runs/t739_accepted_step';DOC=ROOT/'stage/docs/day_20261126/t739';UNIT='stage-t739.service'
if __name__=='__main__' and sys.argv[1]=='helper':
    spec=importlib.util.spec_from_file_location('t739_resource_helper',ROOT/'stage/experiments/t699_unexecuted_continuation/run.py')
    H=importlib.util.module_from_spec(spec);spec.loader.exec_module(H)
    test=len(sys.argv)>2 and sys.argv[2]=='preflight'
    H.OUT=OUT/'helper_preflight' if test else OUT;H.DOC=DOC/'helper_preflight' if test else DOC
    H.UNIT='stage-t739-helper-test.service' if test else UNIT
    H.helper();sys.exit(0)
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT/'stage/experiments/t701_compact_retention'))
spec=importlib.util.spec_from_file_location('t739_native_controller',ROOT/'stage/experiments/t701_compact_retention/run.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
sys.path.insert(0,str(ROOT/'stage/experiments/t703_projected_local'))
import t703_actor as A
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
    spec=importlib.util.spec_from_file_location('t739_previous_guard',ROOT/'stage/experiments/t736_frozen_acquisition_probe/run.py')
    G=importlib.util.module_from_spec(spec);spec.loader.exec_module(G);G.stopped()
    unit_stopped('stage-t738.service');unit_stopped('stage-t738-offline-finalizer.service');
    prior=read(ROOT/'stage/docs/day_20261126/t738/FINALIZER_DONE.json');assert prior['actual_science_driver_helper_workers_exit']
    sealed=read(ROOT/'stage/runs/t738_adam_transition/SEALED.json');assert sealed['all_scientific_processes_stopped'] and sealed['helper_stopped']
    assert all(not Path('/proc',str(i)).exists() for i in sealed['scientific_pids']+[read(ROOT/'stage/runs/t738_adam_transition/DRIVER_STARTED.json')['pid']])
    unit_stopped('stage-t736-offline-finalizer.service');unit_stopped('stage-t736-finalizer-metadata-recovery.service');unit_stopped('stage-t737-frozen-analysis.service')
    assert read(ROOT/'stage/docs/day_20261126/t736/FINALIZER_DONE.json')['actual_science_driver_helper_workers_exit']
    done=read(ROOT/'stage/runs/t737_frozen_proxy_drift/DONE.json');assert done['state']=='COMPLETE' and not Path('/proc',str(done['pid'])).exists()
    M.OUT,M.DOC,M.HERE,M.UNIT,M.A=OUT,DOC,HERE,UNIT,A
    R.OUT,R.DOC,R.HERE,R.UNIT=OUT,DOC,HERE,UNIT
    M.verify=R.verify=verify

def stopped():
    old_stopped()
    if Path(sys.argv[0]).resolve()!=HERE/'offline_finalize.py':
        unit_stopped('stage-t739-offline-finalizer.service')
    for unit in [UNIT,'stage-t739-helper-test.service','stage-t739-preflight.service','stage-t739-preflight-recovery.service','stage-t739-preflight-recovery2.service','stage-t739-preflight-remaining.service','stage-t739-contract.service','stage-t739-contract-remaining.service']:unit_stopped(unit)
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
    import t739_runtime as T;getattr(T,action)(name)

def call_counts():
    out={who:{'actor':0,'value':0} for who in ['live','shadow','independent']}
    for file in [DOC/'PREFLIGHT_CALLS.jsonl',OUT/'fit_calls.jsonl']:
        if file.exists():
            for line in file.read_text().splitlines():
                row=json.loads(line)
                if row['stage']=='BEFORE':out[row['who']][row['kind']]+=1
    return out

def schedule(p):
    jobs=p['panels']['accepted_step']
    return [dict(name='train',kind='train',main_seconds=1200,audit_seconds=660,max_physics=0,max_commands=0),
            dict(name='accepted_step',kind='evaluate',panel='accepted_step',model_key='accepted_step',main_seconds=600,audit_seconds=180,
                 max_physics=sum(j['case']['step_cap'] for j in jobs['jobs']+jobs['exact_jobs']),max_commands=38)]

def admission(p,remaining,presource=0):
    cursor=time.time()+presource
    for x in remaining:
        if x['kind']=='train':assert cursor+x['main_seconds']+x['audit_seconds']<p['absolute_learning_stop']
        assert cursor+x['main_seconds']<p['absolute_native_stop'];cursor+=x['main_seconds']+x['audit_seconds']+60
    assert cursor+300<p['absolute_all_stop']
    return cursor

def account(items,state):
    totals=dict(physics=sum(x.get('physics',0) for x in items),commands=sum(x.get('commands',0) for x in items),science_seconds=sum(x['elapsed_seconds'] for x in items if not x['audit']),audit_seconds=sum(x['elapsed_seconds'] for x in items if x['audit']),new_optimizer_each=call_counts(),new_RL=True)
    assert all(v['actor']<=5 and v['value']<=5 for v in totals['new_optimizer_each'].values())
    p=root_plan();assert totals['physics']<=p['max_physics'] and totals['commands']<=p['max_commands'];save(OUT/'LEDGER.json',dict(state=state,totals=totals,children=items))
    l=read(C.WEEKEND/'LEDGER.json');job=next(x for x in l['new_thursday_experiments'] if x['id']=='T739');old=job.get('accounted',{})
    for k in ['physics','commands','science_seconds','audit_seconds']:assert totals[k]>=old.get(k,0);l[k]+=totals[k]-old.get(k,0)
    for k,cap in [('physics',1500000000),('commands',45000),('science_seconds',180000),('audit_seconds',18000)]:assert l[k]<=cap
    job.update(state=state,accounted=totals);save(C.WEEKEND/'LEDGER.json',l)


def register():
    stopped();assert read(DOC/'PREFLIGHT.json')['state']=='PASS' and (DOC/'PRIMARY_REVIEW.md').exists() and not (OUT/'protocol.json').exists()
    assert all(role==dict(actor=1,value=1) for role in call_counts().values())
    p=read(OUT/'prepared.json');auth=read(DOC/'AUTHORIZATION.json');assert auth['learning_window_authorized'];p.update({k:auth[k] for k in ['absolute_learning_stop','absolute_native_stop','absolute_all_stop']});p['absolute_native_stop']=min(p['absolute_native_stop'],time.time()+3300);p['absolute_all_stop']=min(p['absolute_all_stop'],time.time()+3600);p.update(id='T739_ACCEPTED_STEP_QUALIFICATION',out=str(OUT),registration_epoch=time.time(),retained='T698')
    p['schedule']=schedule(p);p['max_physics']=sum(x['max_physics'] for x in p['schedule']);p['max_commands']=sum(x['max_commands'] for x in p['schedule']);p['worst_end']=admission(p,p['schedule'],180)
    ledger=read(C.WEEKEND/'LEDGER.json');assert not any(j['id']=='T739' for j in ledger.get('new_thursday_experiments',[]))
    for k,x,cap in [('physics',p['max_physics'],1500000000),('commands',p['max_commands'],45000),('science_seconds',2160,180000),('audit_seconds',840,18000)]:assert ledger[k]+x<=cap
    assert used(ROOT/'stage/runs')+p['max_bytes']+128*2**20<p['admission_bytes']
    data={k:p.pop(k) for k in list(p) if isinstance(p[k],(dict,list)) and len(json.dumps(p[k]))>20000};study=HERE/'study_data.json';study.write_text(json.dumps(data,separators=(',',':'))+'\n');p['_study_data']=dict(path=str(study),sha256=sha(study))
    old=read(ROOT/'stage/runs/t735_plastic_acquisition/protocol.json');ref=old['_input_manifest'];assert sha(ref['path'])==ref['sha256'];inputs={f:h for f,h,*_ in read(ref['path'])}
    extra=set(HERE.glob('*.py'))|{study}|set(DOC.glob('*.md'))|{DOC/n for n in ['AUTHORIZATION.json','PREFLIGHT.json','PREFLIGHT_CALLS.jsonl']}
    for path in ['stage/runs/t735_plastic_acquisition','stage/experiments/t735_plastic_acquisition','stage/runs/t736_frozen_acquisition_probe','stage/experiments/t736_frozen_acquisition_probe','stage/runs/t737_frozen_proxy_drift','stage/experiments/t737_frozen_proxy_drift','stage/runs/t738_adam_transition','stage/experiments/t738_adam_transition']:
        extra.update(f for f in (ROOT/path).rglob('*') if f.is_file())
    extra.update({ROOT/'stage/docs/day_20261126/t735/FINALIZER_DONE.json',ROOT/'stage/docs/day_20261126/t735/PAIRED_RESULTS.json',ROOT/'stage/docs/day_20261126/t738/FINALIZER_DONE.json',ROOT/'stage/docs/day_20261126/t738/PAIRED_RESULTS.json'})
    inputs.update({str(f):sha(f) for f in extra});entries=[[f,h,Path(f).stat().st_size,Path(f).stat().st_mtime_ns] for f,h in sorted(inputs.items())];(HERE/'inputs.json').write_text(json.dumps(entries,separators=(',',':'))+'\n');p['_input_manifest']=dict(path=str(HERE/'inputs.json'),sha256=sha(HERE/'inputs.json'))
    blob=json.dumps(p,separators=(',',':'))+'\n';assert len(blob.encode())<2**21;(HERE/'protocol.json').write_text(blob);(OUT/'protocol.json').write_text(blob)
    assert next(x for x in ledger['new_thursday_experiments'] if x['id']=='T739_PREPARATION')['science_seconds_charged_upper']==600;ledger.setdefault('new_thursday_experiments',[]).append(dict(id='T739',state='RESERVED',out=str(OUT),max_physics=p['max_physics'],max_commands=p['max_commands'],new_Actor_Adam_each=5,new_Value_Adam_each=5,preparation_accounted_separately='T739_PREPARATION',new_RL=True));save(C.WEEKEND/'LEDGER.json',ledger)
    save(DOC/'REGISTERED.json',dict(state='REGISTERED_NOT_LAUNCHED',inputs=len(inputs),max_physics=p['max_physics'],max_commands=p['max_commands'],worst_end=p['worst_end'],new_RL=True));verify(root_plan(),force=True);print('T739_REGISTERED',len(inputs),flush=True)



def sync():
    raise RuntimeError('Offline local snapshot authorized; no network phase registered')


def launch():
    stopped();p=root_plan();verify(p,force=True);assert not (OUT/'launch.json').exists();admission(p,p['schedule']);r=read(DOC/'LOCAL_SOURCE_SNAPSHOT.json');tree=subprocess.check_output(['git','rev-parse','HEAD^{tree}'],text=True).strip();assert tree==r['root_tree'] and r['remote_verification']=='DEFERRED_OFFLINE_AUTHORIZED'
    cmd=['systemd-run','--user','--unit=stage-t739','--collect','--property=Type=exec','--property=CPUQuota=800%','--property=CPUWeight=10','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=Nice=19','--property=MemoryMax=8G','--property=MemorySwapMax=0','--property=KillMode=control-group','--property=TimeoutStopSec=5',f'--property=RuntimeMaxSec={int(p["absolute_all_stop"]-time.time()-3)}',f'--property=WorkingDirectory={ROOT}',f'--property=StandardOutput=append:{OUT}/driver.log','--property=StandardError=inherit','--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1','systemd-inhibit','--what=sleep:idle','--mode=block','--who=Stage T739','--why=Accepted Adam proposal qualification',str(ROOT/'run_stage.sh'),str(HERE/'run.py'),'driver'];c=subprocess.run(cmd,capture_output=True,text=True);assert c.returncode==0,c.stderr;save(OUT/'launch.json',dict(epoch=time.time(),unit=UNIT,local_commit=r['local_commit'],remote_verification='DEFERRED_OFFLINE_AUTHORIZED',root_tree=tree));print(c.stderr,flush=True)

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
                assert read(OUT/'train/audit.json')['state']=='PASS'
                fit=read(OUT/'train/FIT.json')
                if fit['fit']['actor_identical_BC']:
                    save(OUT/'EVALUATION_REUSED.json',dict(state='IDENTICAL_ACTOR_REUSE_EXISTING_BC_AUDIT',source=str(ROOT/'stage/docs/day_20261126/t736/PAIRED_RESULTS.json'),new_native=0,qualification_progress=False));continue
                child.update(p['panels'][x['panel']]);child['evaluation_model']=read(OUT/'train/summary.json')['model']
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
        import t739_runtime as T;getattr(T,mode)(sys.argv[2])
    else:{'register':register,'sync':sync,'launch':launch,'driver':driver}[mode]()
