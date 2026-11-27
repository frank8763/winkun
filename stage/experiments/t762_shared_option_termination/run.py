"""One frozen protected-initiation native study, two prespecified integrations."""
from pathlib import Path
import fcntl, gzip, hashlib, importlib.util, json, os, shutil, signal, subprocess, sys, time, traceback
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
OUT=ROOT/'stage/runs/t762_shared_option_termination'
DOC=ROOT/'stage/docs/weekend_20261127_29/t762';WEEK=DOC.parent;UNIT='stage-t762.service'


def read(path):return json.loads(Path(path).read_text())
def save(path,value):
    path=Path(path);tmp=Path(str(path)+'.writing')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def used(folder):return sum(f.stat().st_size for f in Path(folder).rglob('*') if f.is_file())
def unit_stopped(unit):
    v=subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'],text=True)
    assert 'MainPID=0' in v and ('ActiveState=inactive' in v or 'ActiveState=failed' in v),(unit,v)


def previous():
    spec=importlib.util.spec_from_file_location('t762_closed_T761_guard',ROOT/'stage/experiments/t761_shared_native_transfer/run.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    # Do not call m.previous(): its dynamic registry would include this new job.
    spec=importlib.util.spec_from_file_location('t762_original_historical_guard',ROOT/'stage/experiments/t754_protected_option_validation/run.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old);old.stopped()
    for unit in read(WEEK/'REGISTERED_UNITS.json')['units']:
        if not unit.startswith('stage-t762'):unit_stopped(unit)
    for name in ['t755_heldout_option_generalization','t757_first_opportunity_counterfactual','t758_early_collision_skill_qualification','t759_action_risk_signal','t760_exact_shared_backbone','t761_shared_native_transfer']:
        root=ROOT/'stage/runs'/name;seal=read(root/'SEALED.json');assert seal['state']=='COMPLETE' and seal['helper_stopped'] and seal['all_scientific_processes_stopped']
        ids=seal['scientific_pids']+[read(root/'DRIVER_STARTED.json')['pid']]
        assert all(not Path('/proc',str(i)).exists() for i in ids)
    assert read(WEEK/'t761/POST_FINALIZER_CHECK.json')['state']=='VERIFIED_COMPLETE_ALL_UNITS_AND_FINALIZER_EXITED'
    return m


def stopped():
    w=previous()
    for u in [UNIT,'stage-t762-preflight.service','stage-t762-helper-test.service']:unit_stopped(u)
    if Path(sys.argv[0]).name!='offline_finalize.py':unit_stopped('stage-t762-offline-finalizer.service')
    if (OUT/'DRIVER_STARTED.json').exists():
        s=read(OUT/'SEALED.json');assert s['all_scientific_processes_stopped'] and s['helper_stopped']
        assert all(not Path('/proc',str(i)).exists() for i in s['scientific_pids']+[read(OUT/'DRIVER_STARTED.json')['pid']])
    return w


_p=None;_outside=None;_resource_clock=0.
def protocol():
    global _p
    if _p is None:
        _p=read(OUT/'protocol.json');ref=_p['_study_data'];assert sha(ref['path'])==ref['sha256']
        _p.update(read(ref['path']))
        manifest=_p['input_manifest'];assert sha(manifest['path'])==manifest['sha256']
        _p['inputs']=read(manifest['path'])
    return _p


def verify(p,force=False):
    global _outside,_resource_clock
    root=protocol();now=time.time();assert now<min(p['absolute_all_stop'],root['absolute_all_stop'])
    assert sha(HERE/'protocol.json')==sha(OUT/'protocol.json')
    own=used(OUT);assert own<root['max_bytes']
    if _outside is None or force:
        outside=sum(used(x) if x.is_dir() else x.stat().st_size for x in (ROOT/'stage/runs').iterdir() if x!=OUT)
        if _outside is not None:assert outside==_outside,'Other Stage output changed during exclusive science'
        _outside=outside
    assert _outside+own+root['margin_bytes']<root['admission_bytes']
    assert _outside+own<root['hard_bytes'] and shutil.disk_usage(ROOT).free>root['free_min_bytes']
    if force or now-_resource_clock>1:
        # Resources examines process metadata only. The helper pauses our group
        # on Phase overlap; no Phase model/research data are accessed.
        spec=importlib.util.spec_from_file_location('t762_resource_metadata',ROOT/'stage/experiments/t699_matched_value/t699_common.py') if force and '_resources' not in globals() else None
        if spec is not None:
            c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c);globals()['_resources']=c.resources
        if '_resources' not in globals():
            spec=importlib.util.spec_from_file_location('t762_resource_metadata',ROOT/'stage/experiments/t699_matched_value/t699_common.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c);globals()['_resources']=c.resources
        while True:
            try:_resources();break
            except AssertionError as error:
                if not isinstance(error.args[0],tuple) or not str(error.args[0][0]).startswith('Phase physical CPU overlap'):raise
                save(DOC/'RESOURCE_WAIT.json',dict(state='WAIT_OWN_STAGE_ONLY',epoch=time.time(),deadline_unchanged=True))
                assert time.time()<min(p['absolute_all_stop'],root['absolute_all_stop'])
                time.sleep(.5)
        _resource_clock=time.time()
    for f,h,size,stamp in root['inputs']:
        st=Path(f).stat();assert [st.st_size,st.st_mtime_ns]==[size,stamp]
        if force:assert sha(f)==h,'Locked input changed'


def helper():
    spec=importlib.util.spec_from_file_location('t762_stdlib_resource_helper',ROOT/'stage/experiments/t699_unexecuted_continuation/run.py')
    h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
    test=len(sys.argv)>2 and sys.argv[2].startswith('preflight')
    folder='helper_preflight_final' if test and sys.argv[2]=='preflight_final' else 'helper_preflight'
    h.OUT=OUT/folder if test else OUT;h.DOC=DOC/folder if test else DOC
    h.UNIT=('stage-t762-helper-final.service' if folder=='helper_preflight_final' else 'stage-t762-helper-test.service') if test else UNIT;h.helper()


def register():
    stopped();assert not (OUT/'protocol.json').exists() and read(DOC/'PREFLIGHT.json')['state']=='PASS'
    assert (DOC/'PRIMARY_REVIEW.md').exists()
    p=read(OUT/'prepared.json');now=time.time()
    auth=read(DOC/'AUTHORIZATION.json')
    p.update(registration_epoch=now,absolute_native_stop=min(auth['absolute_native_stop'],now+30*60),
        absolute_all_stop=min(auth['absolute_all_stop'],now+45*60))
    assert now+900+450+60+180<p['absolute_all_stop']
    assert now+900<p['absolute_native_stop']
    assert used(ROOT/'stage/runs')-used(OUT)+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    old=read(ROOT/'stage/experiments/t754_protected_option_validation/inputs.json')
    files={f:h for f,h,size,stamp in old}
    for folder in [ROOT/'stage/experiments/t754_protected_option_validation',ROOT/'stage/runs/t754_protected_option_validation']:
        files.update({str(f):sha(f) for f in folder.rglob('*') if f.is_file()})
    files.update(p.pop('source_files'))
    files.update({str(f):sha(f) for f in HERE.rglob('*.py')})
    files.update({str(f):sha(f) for f in DOC.glob('*') if f.is_file()})
    files[str(OUT/'prepared.json')]=sha(OUT/'prepared.json')
    entries=[[f,h,Path(f).stat().st_size,Path(f).stat().st_mtime_ns] for f,h in sorted(files.items())]
    save(HERE/'inputs.json',entries);p['input_manifest']=dict(path=str(HERE/'inputs.json'),sha256=sha(HERE/'inputs.json'))
    save(HERE/'study_data.json',{});p['_study_data']=dict(path=str(HERE/'study_data.json'),sha256=sha(HERE/'study_data.json'))
    blob=json.dumps(p,separators=(',',':'))+'\n';(HERE/'protocol.json').write_text(blob);(OUT/'protocol.json').write_text(blob)
    globals()['_p']=None;verify(protocol(),True)
    registry=read(WEEK/'STUDY_REGISTRY.json')
    assert len(registry['studies'])==13 and not any(x['id'].startswith('T762') for x in registry['studies'])
    reserved=dict(science_seconds=3000,audit_seconds=1000,physics=p['max_physics'],commands=p['max_commands'],
        Actor_per_role=0,Value_per_role=0,closed_form_per_role=0,max_bytes=p['max_bytes'])
    limits=dict(science_seconds=100000,audit_seconds=30000,physics=250000000,commands=16000)
    for k,cap in limits.items():assert sum(x['reserved'].get(k,0) for x in registry['studies'])+reserved[k]<=cap
    registry['studies'].append(dict(id='T762_SHARED_OPTION_TERMINATION_DIAGNOSTIC',state='REGISTERED',root=str(OUT),docs=str(DOC),
        reserved=reserved,latest_user_explicit_extension='followup4 of4 after T758; frozen standalone deployment validation'))
    save(WEEK/'STUDY_REGISTRY.json',registry)
    save(DOC/'REGISTERED.json',dict(state='REGISTERED_NOT_LAUNCHED',inputs=len(entries),reserved=reserved,Actor=0,Value=0,optimizer=0,epoch=now))
    units=read(WEEK/'REGISTERED_UNITS.json');ph=read(WEEK/'restart_until_sunday/SCIENTIFIC_OWNER_PHASES.json')
    for unit,phase in [(UNIT,'native'),('stage-t762-offline-finalizer.service','audit')]:
        if unit not in units['units']:units['units'].append(unit)
        ph['owners'][unit]=phase
    save(WEEK/'REGISTERED_UNITS.json',units);save(WEEK/'restart_until_sunday/SCIENTIFIC_OWNER_PHASES.json',ph)
    print('T762_REGISTERED',len(entries),flush=True)


def launch():
    stopped();p=protocol();verify(p,True);assert not (OUT/'launch.json').exists()
    assert time.time()+900+450+60+180<p['absolute_all_stop']
    source=read(DOC/'LOCAL_SOURCE_SNAPSHOT.json')
    assert source['tree']==subprocess.check_output(['git','rev-parse','HEAD^{tree}'],text=True).strip()
    args=['systemd-run','--user','--collect','--unit=stage-t762','--slice=stage-weekend-20261127.slice','--property=Type=exec',
        '--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=800%','--property=Nice=19',
        '--property=MemoryMax=8G','--property=MemorySwapMax=0','--property=KillMode=control-group','--property=TimeoutStopSec=5',
        f'--property=RuntimeMaxSec={int(p["absolute_all_stop"]-time.time()-3)}',f'--property=WorkingDirectory={ROOT}',
        f'--property=StandardOutput=append:{OUT}/driver.log','--property=StandardError=inherit','--setenv=CUDA_VISIBLE_DEVICES=',
        'systemd-inhibit','--what=sleep:idle','--mode=block','--who=Stage T762','--why=Frozen heldout native validation',str(ROOT/'run_stage.sh'),str(HERE/'run.py'),'driver']
    x=subprocess.run(args,capture_output=True,text=True);assert x.returncode==0,x.stderr
    save(OUT/'launch.json',dict(epoch=time.time(),unit=UNIT,local_commit=source['commit'],remote='DEFERRED'))


def driver():
    p=protocol();verify(p,True);assert not (OUT/'DRIVER_STARTED.json').exists()
    __import__('importlib').import_module('t762_native').Base.G._real_affinity(0,{15});save(OUT/'DRIVER_STARTED.json',dict(pid=os.getpid(),epoch=time.time()))
    log=(OUT/'helper.log').open('xb');h=subprocess.Popen([sys.executable,str(HERE/'run.py'),'helper'],stdout=log,stderr=log)
    ids=[h.pid];items=[];error=None
    try:
        until=time.time()+10
        while not (DOC/'AFFINITY_GUARD.json').exists() and time.time()<until:time.sleep(.05)
        assert read(DOC/'AFFINITY_GUARD.json')['pid']==h.pid and h.poll() is None
        for index,arm in enumerate(['mask']):
            cursor=time.time()
            for unused in range(1-index):
                assert cursor+900<p['absolute_native_stop'],'Remaining native block not admitted'
                cursor+=900+450+60
            assert cursor+300<p['absolute_all_stop'],'Remaining full audit/close not admitted'
            folder=OUT/arm;folder.mkdir();now=time.time()
            child=dict(arm=arm,out=str(folder),absolute_native_stop=min(p['absolute_native_stop'],now+900),
                absolute_all_stop=min(p['absolute_all_stop'],now+900+450+60),root_protocol_sha256=sha(OUT/'protocol.json'))
            save(folder/'protocol.json',child)
            for mode,seconds in [('evaluate',900),('audit',450)]:
                verify(p,True);begin=time.time()
                with (folder/(mode+'.log')).open('xb') as f:
                    c=subprocess.Popen([str(ROOT/'run_stage.sh'),str(HERE/'run.py'),mode,arm],stdout=f,stderr=f,start_new_session=True);ids.append(c.pid)
                    save(OUT/'status.json',dict(state='ACTIVE',arm=arm,action=mode,child_pid=c.pid,absolute_action_stop=begin+seconds,epoch=begin))
                    try:c.wait(timeout=seconds);assert c.returncode==0,(arm,mode,c.returncode)
                    except BaseException:
                        if c.poll() is None:
                            os.killpg(c.pid,signal.SIGCONT);os.killpg(c.pid,signal.SIGTERM)
                            try:c.wait(timeout=5)
                            except subprocess.TimeoutExpired:os.killpg(c.pid,signal.SIGKILL);c.wait()
                        raise
                    finally:items.append(dict(arm=arm,mode=mode,pid=c.pid,returncode=c.returncode,seconds=time.time()-begin))
                assert h.poll() is None
            assert read(folder/'audit.json')['state']=='PASS'
    except BaseException:
        error=traceback.format_exc();save(OUT/'failure.json',dict(error=error,raw_preserved=True,no_restart=True))
    finally:
        (OUT/'HELPER_STOP').touch()
        try:h.wait(timeout=5)
        except subprocess.TimeoutExpired:h.terminate();h.wait(timeout=3)
        log.close()
        for f in OUT.glob('*/worker_generations.json'):
            for group in read(f):ids.extend([group['parent'],*group['workers']])
        alive=[i for i in set(ids) if Path('/proc',str(i)).exists()]
        state='FAILED' if error or alive else 'COMPLETE';totals=dict(physics=0,commands=read(DOC/'PREFLIGHT.json')['management_commands']+4,Actor=0,Value=0,optimizer=0,closed_form=0)
        for arm in ['mask']:
            f=OUT/arm/'summary.json'
            if f.exists():
                s=read(f);totals['physics']+=s['physics'];totals['commands']+=s['commands']
            elif any(x['arm']==arm and x['mode']=='evaluate' for x in items):
                totals['physics']+=p['per_arm_physics'];totals['commands']+=p['per_arm_commands']
                totals['missing_actual_conservative_upper_used']=True
        started=read(OUT/'DRIVER_STARTED.json')['epoch'];overhead=max(0.,time.time()-started-sum(x['seconds'] for x in items))
        totals.update(science_seconds=300+overhead+sum(x['seconds'] for x in items if x['mode']=='evaluate'),
            audit_seconds=sum(x['seconds'] for x in items if x['mode']=='audit'),preparation_upper_once=300,driver_overhead=overhead)
        save(OUT/'LEDGER.json',dict(state=state,totals=totals,children=items,old_caps_unchanged=True))
        result=dict(state=state,error=error,scientific_pids=sorted(set(ids)),all_scientific_processes_stopped=not alive,helper_stopped=h.poll() is not None,epoch=time.time())
        for f in [OUT/'SEALED.json',OUT/'FINAL_REPORT.json',OUT/'status.json',DOC/'FINAL_REPORT.json']:save(f,result)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode in ['evaluate','audit']:
        sys.path.insert(0,str(HERE));import t762_runtime as r;getattr(r,mode)(sys.argv[2])
    else:dict(register=register,launch=launch,driver=driver,helper=helper)[mode]()
