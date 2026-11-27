"""One bounded offline fixed-capacity support intervention. No automatic queue."""
from pathlib import Path
import importlib.util,json,os,shutil,signal,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
OUT=ROOT/'stage/runs/t751_committed_recovery_rl';DOC=ROOT/'stage/docs/weekend_20261127_29/t751';UNIT='stage-t751.service'
if __name__=='__main__' and sys.argv[1]=='helper':
    spec=importlib.util.spec_from_file_location('t751_resource_helper',ROOT/'stage/experiments/t699_unexecuted_continuation/run.py')
    H=importlib.util.module_from_spec(spec);spec.loader.exec_module(H)
    test=len(sys.argv)>2 and sys.argv[2]=='preflight'
    H.OUT=OUT/'helper_preflight' if test else OUT;H.DOC=DOC/'helper_preflight' if test else DOC
    H.UNIT='stage-t751-helper-test.service' if test else UNIT
    H.helper();sys.exit(0)
sys.path.insert(0,str(ROOT/'stage/experiments/t701_compact_retention'))
spec=importlib.util.spec_from_file_location('t751_native_controller',ROOT/'stage/experiments/t701_compact_retention/run.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
sys.path.insert(0,str(ROOT/'stage/experiments/t703_projected_local'));import t703_actor as A
sys.path.insert(0,str(HERE))
C=M.C;read,save,sha=C.read,C.save,C.sha
R=M.R
M.OUT,M.DOC,M.HERE,M.UNIT,M.A=OUT,DOC,HERE,UNIT,A
R.OUT,R.DOC,R.HERE,R.UNIT=OUT,DOC,HERE,UNIT
_root=None;_outside=None;_resource_time=0.

def used(folder):
    total=0
    for base,dirs,files in os.walk(folder):
        for name in files:
            try:total+=(Path(base)/name).stat().st_size
            except FileNotFoundError:pass
    return total

def outside_bytes():
    return sum(used(x) if x.is_dir() else x.stat().st_size for x in (ROOT/'stage/runs').iterdir() if x!=OUT)

def unit_stopped(unit):
    s=subprocess.run(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'],capture_output=True,text=True)
    assert 'MainPID=0' in s.stdout and ('ActiveState=inactive' in s.stdout or 'ActiveState=failed' in s.stdout),(unit,s.stdout)

def old_stopped():
    spec=importlib.util.spec_from_file_location('t751_previous_guard',ROOT/'stage/experiments/t750_recovery_signal_pilot/run.py')
    G=importlib.util.module_from_spec(spec);spec.loader.exec_module(G);G.stopped()
    proof=read(ROOT/'stage/docs/weekend_20261127_29/t750/FINAL_CHECK.json');assert proof['state']=='VERIFIED_COMPLETE_ALL_STOPPED'
    for f in [ROOT/'stage/runs/t750_recovery_signal_pilot/DRIVER_STARTED.json',ROOT/'stage/docs/weekend_20261127_29/t750/FINALIZER_STARTED.json']:
        assert not Path('/proc',str(read(f)['pid'])).exists()
    for u in ['stage-t750.service','stage-t750-offline-finalizer.service','stage-t750-preflight.service','stage-t750-preflight-repair.service','stage-t750-helper-test.service']:unit_stopped(u)
    M.OUT,M.DOC,M.HERE,M.UNIT,M.A=OUT,DOC,HERE,UNIT,A
    R.OUT,R.DOC,R.HERE,R.UNIT=OUT,DOC,HERE,UNIT
    M.verify=R.verify=verify

def stopped():
    old_stopped()
    for unit in [UNIT,'stage-t751-helper-test.service','stage-t751-preflight.service','stage-t751-preflight-repair.service','stage-t751-preflight-finish.service','stage-t751-preflight-finish-unexecuted.service','stage-t751-contract-inspect.service']:unit_stopped(unit)
    if Path(sys.argv[0]).resolve()!=HERE/'offline_finalize.py':unit_stopped('stage-t751-offline-finalizer.service')
    if (OUT/'DRIVER_STARTED.json').exists():
        report=read(OUT/'SEALED.json');assert report['all_scientific_processes_stopped'] and report['helper_stopped']
        assert all(not Path('/proc',str(pid)).exists() for pid in report['scientific_pids']+[read(OUT/'DRIVER_STARTED.json')['pid']])
    else:assert not (OUT/'launch.json').exists()

def root_plan():
    global _root
    if _root is None:
        _root=read(OUT/'protocol.json')
        if '_study_data' in _root:
            ref=_root['_study_data'];assert sha(ref['path'])==ref['sha256'];extra=read(ref['path']);assert not set(extra)&set(_root);_root.update(extra)
    return _root

def verify(p,*unused,force=False):
    global _outside,_resource_time
    root=root_plan();now=time.time();assert now<min(root['absolute_all_stop'],p['absolute_all_stop'])
    assert sha(OUT/'protocol.json')==sha(HERE/'protocol.json')
    own=used(OUT);assert own<root['max_bytes']
    if _outside is None or force:
        outside=outside_bytes()
        if _outside is not None:assert outside==_outside,'Other Stage run changed during exclusive science'
        _outside=outside
    assert _outside+own<root['admission_bytes'] and _outside+own<10*2**30
    assert shutil.disk_usage(ROOT).free>40*2**30
    if p.get('out')!=str(OUT):assert used(p['out'])<root['child_bytes']
    if now-_resource_time>1 or force:M.resource_wait(min(root['absolute_all_stop'],p['absolute_all_stop']));_resource_time=time.time()
    for f,h in root['inputs'].items():
        q=Path(f);assert [q.stat().st_size,q.stat().st_mtime_ns]==root['input_stats'][f],f
        if force:assert sha(q)==h,f
M.verify=R.verify=verify

def worker(pipe,index,p,counts):
    import t751_acquisition_native as RN
    return RN.worker(pipe,index,p,counts)
M.worker=worker






def launch():
    stopped();p=root_plan();verify(p,force=True);assert not (OUT/'launch.json').exists();admission(p,p['schedule'])
    ref=read(DOC/'LOCAL_SOURCE_SNAPSHOT.json');assert ref['root_tree']==subprocess.check_output(['git','rev-parse','HEAD^{tree}'],text=True).strip()
    assert ref['remote_verification']=='DEFERRED_OFFLINE_AUTHORIZED'
    cmd=['systemd-run','--user','--unit=stage-t751','--collect','--property=Type=exec','--slice=stage-weekend-20261127.slice','--property=CPUQuota=800%','--property=CPUWeight=10','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=Nice=19','--property=MemoryMax=8G','--property=MemorySwapMax=0','--property=KillMode=control-group','--property=TimeoutStopSec=5',f'--property=RuntimeMaxSec={int(p["absolute_all_stop"]-time.time()-3)}',f'--property=WorkingDirectory={ROOT}',f'--property=StandardOutput=append:{OUT}/driver.log','--property=StandardError=inherit','--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1','systemd-inhibit','--what=sleep:idle','--mode=block','--who=Stage T751','--why=One fixed causal two-branch navigation pilot',str(ROOT/'run_stage.sh'),str(HERE/'run.py'),'driver']
    result=subprocess.run(cmd,capture_output=True,text=True);assert result.returncode==0,result.stderr
    save(OUT/'launch.json',dict(epoch=time.time(),unit=UNIT,local_commit=ref['local_commit'],remote='DEFERRED',root_tree=ref['root_tree']))

def driver():
    p=root_plan();verify(p,force=True);assert not (OUT/'DRIVER_STARTED.json').exists();M.N.N.G._real_affinity(0,{15})
    save(OUT/'DRIVER_STARTED.json',dict(pid=os.getpid(),epoch=time.time()));log=(OUT/'helper.log').open('xb')
    helper=subprocess.Popen(['/usr/bin/python3',str(HERE/'run.py'),'helper'],stdout=log,stderr=log);ids=[helper.pid];items=[];error=None
    def action(mode,x,audit):
        assert helper.poll() is None;verify(p,force=True);seconds=x['audit_seconds'] if audit else x['main_seconds'];started=time.time();child=None
        with (OUT/x['name']/(mode+'.log')).open('xb') as f:
            child=subprocess.Popen([str(ROOT/'run_stage.sh'),str(HERE/'run.py'),mode,x['name']],stdout=f,stderr=f,start_new_session=True);ids.append(child.pid)
            save(OUT/'status.json',dict(state='ACTIVE',child=x['name'],action=mode,child_pid=child.pid,driver_pid=os.getpid(),epoch=started,absolute_action_stop=started+seconds))
            try:child.wait(timeout=seconds);assert child.returncode==0,(mode,child.returncode)
            except BaseException:
                R.scoped_signal(child.pid,signal.SIGCONT);R.scoped_signal(child.pid,signal.SIGTERM)
                try:child.wait(timeout=3)
                except subprocess.TimeoutExpired:R.scoped_signal(child.pid,signal.SIGKILL);child.wait()
                raise
            finally:
                item=dict(name=x['name'],mode=mode,pid=child.pid,audit=audit,returncode=child.returncode,elapsed_seconds=time.time()-started)
                if not audit:
                    s=read(OUT/x['name']/'summary.json') if (OUT/x['name']/'summary.json').exists() else {}
                    item.update(physics=s.get('physics',x['max_physics']),commands=s.get('commands',x['max_commands']),conservative_upper_if_missing=not bool(s))
                items.append(item);account(items,'ACTIVE')
    try:
        until=time.time()+5
        while not (DOC/'AFFINITY_GUARD.json').exists() and time.time()<until:time.sleep(.05)
        assert read(DOC/'AFFINITY_GUARD.json')['pid']==helper.pid
        for index,x in enumerate(p['schedule']):
            admission(p,p['schedule'][index:]);folder=OUT/x['name'];folder.mkdir();(folder/'episodes').mkdir();now=time.time()
            child=dict(x,out=str(folder),_root_sha256=sha(OUT/'protocol.json'),absolute_native_stop=min(now+x['main_seconds'],p['absolute_native_stop']),absolute_all_stop=min(now+x['main_seconds']+x['audit_seconds']+60,p['absolute_all_stop']))
            child.update(p['panels'][x['panel']])
            child['evaluation_model']=read(OUT/'learn/summary.json')['hybrid_model'] if x['kind']=='evaluate' else p['evaluation_model']
            save(folder/'protocol.json',child)
            for audit in [False,True]:
                if x['kind']=='fit':assert time.time()+x['main_seconds']*(not audit)+x['audit_seconds'] < p['absolute_learning_stop']
                mode=('fit' if x['kind']=='fit' else 'evaluate')+('_audit' if audit else '');action(mode,x,audit)
            assert read(folder/'audit.json')['state']=='PASS'
    except BaseException:error=traceback.format_exc();save(OUT/'failure.json',dict(error=error,raw_preserved=True,no_restart=True))
    finally:
        (OUT/'HELPER_STOP').touch()
        try:helper.wait(timeout=5)
        except subprocess.TimeoutExpired:helper.terminate();helper.wait(timeout=3)
        log.close()
        for f in OUT.glob('*/worker_generations.json'):
            for g in read(f):ids.extend([g['parent'],*g['workers']])
        alive=[i for i in set(ids) if Path('/proc',str(i)).exists()];state='FAILED' if error or alive else 'COMPLETE';account(items,state)
        report=dict(state=state,error=error,scientific_pids=sorted(set(ids)),all_scientific_processes_stopped=not alive,helper_stopped=helper.poll() is not None,retained='T698',epoch=time.time())
        for f in [OUT/'SEALED.json',OUT/'FINAL_REPORT.json',OUT/'status.json',DOC/'FINAL_REPORT.json']:save(f,report)

def schedule(p):
    train=p['panels']['train3']; target=p['panels']['target4']
    return [dict(name='learn',kind='fit',panel='train3',main_seconds=2700,audit_seconds=1800,
        max_physics=16*sum(j['case']['step_cap'] for j in train['jobs']+train['exact_jobs']),max_commands=16*12+14),
      dict(name='deploy4',kind='evaluate',panel='target4',main_seconds=450,audit_seconds=180,
        max_physics=sum(j['case']['step_cap'] for j in target['jobs']+target['exact_jobs']),max_commands=22)]

def admission(p,remaining,prepare=0):
    cursor=time.time()+prepare
    for x in remaining:
        assert cursor+x['main_seconds']<p['absolute_native_stop']
        if x['kind']=='fit':assert cursor+x['main_seconds']+x['audit_seconds']<p['absolute_learning_stop']
        cursor+=x['main_seconds']+x['audit_seconds']+60
    assert cursor+180<p['absolute_all_stop']
    return cursor+180

def account(items,state):
    p=root_plan();prep=read(DOC/'PREFLIGHT.json')
    begin=read(OUT/'DRIVER_STARTED.json')['epoch'] if (OUT/'DRIVER_STARTED.json').exists() else time.time()
    overhead=max(0.,time.time()-begin-sum(x['elapsed_seconds'] for x in items))
    totals=dict(physics=sum(x.get('physics',0) for x in items),commands=sum(x.get('commands',0) for x in items)+prep['management_commands'],
        science_seconds=600+sum(x['elapsed_seconds'] for x in items if not x['audit'])+overhead,audit_seconds=sum(x['elapsed_seconds'] for x in items if x['audit']),
        driver_overhead_seconds=overhead,Actor=0,Value=0,optimizer=0,new_RL=True,preparation_reserved_once=600)
    events=[]
    for f in [DOC/'PREFLIGHT_CALLS.jsonl',OUT/'fit_calls.jsonl']:
        if f.exists():events.extend(json.loads(v) for v in f.read_text().splitlines())
    totals['Actor_per_role']={role:sum(v['role']==role and v['stage']=='BEFORE' for v in events) for role in ['live','shadow','independent']}
    assert max(totals['Actor_per_role'].values())<=17
    totals['Actor']=sum(totals['Actor_per_role'].values());totals['optimizer']=totals['Actor']
    assert totals['physics']<=p['max_physics'] and totals['commands']<=p['max_commands']
    assert totals['science_seconds']+180<=p['new_science_seconds'] and totals['audit_seconds']<=p['new_audit_seconds']
    save(OUT/'LEDGER.json',dict(state=state,totals=totals,children=items,all_old_campaign_caps_unchanged=True))

def register():
    stopped();assert not (OUT/'protocol.json').exists();assert read(DOC/'PREFLIGHT.json')['state']=='PASS'
    auth=read(DOC/'AUTHORIZATION.json');assert auth['frozen_native_authorized']
    p=read(OUT/'prepared.json');p.update(auth);p.update(id='T751_COMMITTED_RECOVERY_RL',out=str(OUT),registration_epoch=time.time(),retained='T698',new_learning=True)
    p['absolute_learning_stop']=min(p['absolute_learning_stop'],time.time()+90*60)
    p['absolute_native_stop']=min(p['absolute_native_stop'],time.time()+105*60)
    p['absolute_all_stop']=min(p['absolute_all_stop'],time.time()+115*60)
    p['schedule']=schedule(p);p['max_physics']=sum(x['max_physics'] for x in p['schedule']);p['max_commands']=sum(x['max_commands'] for x in p['schedule'])+read(DOC/'PREFLIGHT.json')['management_commands']
    assert p['max_physics']<=p['authorized_physics'] and p['max_commands']<=p['authorized_commands']
    p['worst_end']=admission(p,p['schedule'],180)
    assert outside_bytes()+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    data={k:p.pop(k) for k in list(p) if isinstance(p[k],(dict,list)) and len(json.dumps(p[k]))>20000}
    study=HERE/'study_data.json';study.write_text(json.dumps(data,separators=(',',':'))+'\n');p['_study_data']=dict(path=str(study),sha256=sha(study))
    old=read(ROOT/'stage/runs/t750_recovery_signal_pilot/protocol.json');inputs=dict(old['inputs'])
    extra=set(HERE.glob('*.py'))|{study}|set(DOC.glob('*.md'))|{DOC/n for n in ['AUTHORIZATION.json','PREFLIGHT.json','BUDGET_PROPOSAL.json','REFERENCE_EVIDENCE.json']}
    extra.update(Path(x) for x in read(DOC/'REFERENCE_EVIDENCE.json')['input_files'])
    for rel in ['stage/runs/t750_recovery_signal_pilot','stage/experiments/t750_recovery_signal_pilot']:
        extra.update(f for f in (ROOT/rel).rglob('*') if f.is_file())
    extra.update({ROOT/'stage/docs/weekend_20261127_29/t750/FINALIZER_DONE.json',ROOT/'stage/docs/weekend_20261127_29/t750/FINAL_CHECK.json',Path(p['evaluation_model']['path'])})
    inputs.update({str(f):sha(f) for f in extra});entries=[[f,h,Path(f).stat().st_size,Path(f).stat().st_mtime_ns] for f,h in sorted(inputs.items())]
    (HERE/'inputs.json').write_text(json.dumps(entries,separators=(',',':'))+'\n');p['_input_manifest']=dict(path=str(HERE/'inputs.json'),sha256=sha(HERE/'inputs.json'))
    blob=json.dumps(p,separators=(',',':'))+'\n';assert len(blob.encode())<2**21;(HERE/'protocol.json').write_text(blob);(OUT/'protocol.json').write_text(blob)
    save(DOC/'REGISTERED.json',dict(state='REGISTERED_NOT_LAUNCHED',inputs=len(inputs),max_physics=p['max_physics'],max_commands=p['max_commands'],worst_end=p['worst_end'],Actor_max_per_role=17,Value=0,formal_Actor_max_per_role=16))
    verify(root_plan(),force=True);print('T751_REGISTERED',len(inputs),flush=True)

if __name__=='__main__':
    mode=sys.argv[1]
    if mode in ['fit','fit_audit','evaluate','evaluate_audit']:
        spec=importlib.util.spec_from_file_location('t751_scientific_child_runtime',HERE/'runtime.py')
        runtime=importlib.util.module_from_spec(spec);spec.loader.exec_module(runtime)
        getattr(runtime,mode)(sys.argv[2])
    else:{'register':register,'launch':launch,'driver':driver}[mode]()
