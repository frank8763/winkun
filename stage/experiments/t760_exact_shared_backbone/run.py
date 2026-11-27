"""Bounded standalone sharing construction, regression and separate audit."""
from pathlib import Path
import copy,fcntl,gzip,hashlib,importlib.util,io,json,os,shutil,signal,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
OUT=ROOT/'stage/runs/t760_exact_shared_backbone';WEEK=ROOT/'stage/docs/weekend_20261127_29';DOC=WEEK/'t760';UNIT='stage-t760.service'
REAL_AFFINITY=os.sched_setaffinity

def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    p=Path(p);q=Path(str(p)+'.writing');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def used(p):return sum(f.stat().st_size for f in Path(p).rglob('*') if f.is_file())
def module(n,p):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def stopped(unit):
    v=subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'],text=True)
    assert 'MainPID=0' in v and 'ActiveState=active' not in v,(unit,v)
def previous():
    w=module('t760_historical_identity_guard',ROOT/'stage/experiments/t754_protected_option_validation/run.py');w.stopped()
    for unit in read(WEEK/'REGISTERED_UNITS.json')['units']:
        if not unit.startswith('stage-t760'):stopped(unit)
    for name in ['t755_heldout_option_generalization','t757_first_opportunity_counterfactual','t758_early_collision_skill_qualification','t759_action_risk_signal']:
        b=ROOT/'stage/runs'/name;s=read(b/'SEALED.json');assert s['all_scientific_processes_stopped'] and s['helper_stopped']
        ids=s['scientific_pids']+[read(b/'DRIVER_STARTED.json')['pid']]
        assert all(not Path('/proc',str(i)).exists() for i in ids)
    assert read(WEEK/'t759/POST_FINALIZER_CHECK.json')['state']=='VERIFIED_COMPLETE_ALL_UNITS_AND_FINALIZER_EXITED'

_p=None;_outside=None;_last=0
def protocol():
    global _p
    if _p is None:
        _p=read(OUT/'protocol.json');assert sha(_p['input_manifest']['path'])==_p['input_manifest']['sha256']
        _p['inputs']=read(_p['input_manifest']['path'])
    return _p
def guard(p,full=False):
    global _outside,_last
    assert time.time()<p['absolute_all_stop'];assert sha(HERE/'protocol.json')==sha(OUT/'protocol.json')
    own=used(OUT);assert own<p['max_bytes']
    if _outside is None or full:
        outside=used(ROOT/'stage/runs')-own
        if _outside is not None:assert outside==_outside,'Other Stage run changed during exclusive work'
        _outside=outside
    assert _outside+own+p['margin_bytes']<p['admission_bytes'] and _outside+own<p['hard_bytes']
    assert shutil.disk_usage(ROOT).free>p['free_min_bytes']
    if full or time.time()-_last>1:
        r=module('t760_resource_metadata_only',ROOT/'stage/experiments/t698_cross_representation_success/t698_resources.py')
        while True:
            try:r.resources();break
            except AssertionError as error:
                if not error.args or not isinstance(error.args[0],tuple) or not str(error.args[0][0]).startswith('Phase physical CPU overlap'):raise
                assert time.time()<p['absolute_all_stop'];time.sleep(.5)
        for f,h,size,stamp in p['inputs']:
            st=Path(f).stat();assert (st.st_size,st.st_mtime_ns)==(size,stamp),f
            if full:assert sha(f)==h,f
        _last=time.time()

def api():
    sys.path.insert(0,str(HERE));import t760_actor as A
    k=module('t760_pure_lossless_codec',ROOT/'stage/experiments/t754_protected_option_validation/t754_codec.py')
    A.torch.set_num_threads(1);A.torch.use_deterministic_algorithms(True)
    def no_learning(*args,**kwargs):raise AssertionError('T760 forbids gradients/optimizers/native')
    A.torch.Tensor.backward=no_learning;A.torch.autograd.grad=no_learning;A.torch.optim.Adam.step=no_learning
    import mujoco;mujoco.mj_step=no_learning
    return A,k

def source_catalog():
    p=read(ROOT/'stage/experiments/t754_protected_option_validation/protocol.json');p.update(read(p['_study_data']['path']))
    allrows=[]
    for study in ['t754_protected_option_validation','t755_heldout_option_generalization']:
        q=read(ROOT/'stage/experiments'/study/'protocol.json')
        if '_study_data' in q:q.update(read(q['_study_data']['path']))
        jobs={j['id']:j for j in q['jobs']};folder=ROOT/'stage/runs'/study/'latched';assert read(folder/'audit.json')['state']=='PASS'
        for line in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines():
            r=json.loads(line)
            if r['exact']:continue
            ref=r['request']['_job_reference'];job=jobs[r['job_id']]
            h=hashlib.sha256(json.dumps(job,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
            assert ref==dict(id=job['id'],sha256=h)
            allrows.append(dict(id=study+'/'+r['job_id'],path=r['path'],sha256=r['sha256'],reference=r['record_reference'],
                decisions=r['physics']//100+int(r['physics']%100!=0),source_policy_hash=r['policy_hash']))
    assert len(allrows)==436 and len({r['path'] for r in allrows})==436
    return p,allrows

def event(role,state):
    with (OUT/'construction_events.jsonl').open('a') as f:f.write(json.dumps(dict(role=role,state=state,epoch=time.time()))+'\n')

def prepare():
    previous();stopped(UNIT);stopped('stage-t760-offline-finalizer.service');assert not OUT.exists();OUT.mkdir()
    start=time.time();bound=read(DOC/'PREPARATION_BOUND.json');assert start<bound['absolute_stop']
    A,K=api();REAL_AFFINITY(0,{15});assert os.sched_getaffinity(0)=={15}
    A.Parent.Base.torch.set_num_threads(1)
    resource=module('t760_prepare_resource_metadata',ROOT/'stage/experiments/t698_cross_representation_success/t698_resources.py');resource.resources()
    p,rows=source_catalog();manifest=read(ROOT/'stage/experiments/t754_protected_option_validation/latched_model.json')
    assert all(r['source_policy_hash']==p['models']['latched']['policy_hash'] for r in rows)
    cfg={k:p[k] for k in A.CONFIG};source=A.Parent.frozen(cfg,ROOT/'stage/experiments/t754_protected_option_validation/latched_model.json')
    event('live','BEFORE_COPY_PACK')
    value=A.pack(cfg,source.normal,source.recovery,source.centers,source.radii)
    data=A.blob(value);assert len(data)<4*2**20
    path=OUT/'shared_model.pt.gz';path.write_bytes(data);event('live','AFTER_COPY_PACK')
    shared=A.frozen(cfg,path);assert shared.equivalent_parent_hash()==source.phash()
    assert A.tensor_bytes(value)==2945672 and shared.actual_unique_tensor_bytes()==2945672
    # Two complete physically audited fixtures, one known gain and one old
    # regression. Construction is consumed exactly once and reused below.
    fixtures=[rows[0],next(r for r in rows if r['id'].endswith('T699_new_t502_field_sector0_offset2_xminus'))]
    forwards=0;first_fixture=None
    with A.torch.no_grad():
        for r in fixtures:
            assert sha(r['path'])==r['sha256'];arr,_=K.decode(Path(r['path']).read_bytes(),r['reference'])
            source.reset_noise();shared.reset_noise();h0=h1=None
            for i,x in enumerate(arr['states']):
                old=source.step(A.torch.tensor(x[None]),h0);new=shared.step(A.torch.tensor(x[None]),h1);forwards+=1
                assert all(A.same(a,b) for a,b in zip(old,new));h0,h1=old[2],new[2]
                for key,v in {**source.tape[-1],**source.tree_tape[-1]}.items():assert K.same(v,np_value(shared,key)),key
            if first_fixture is None:
                q=A.frozen(cfg,path);out=q.step(A.torch.tensor(arr['states'][:1]),None)
                first_fixture=dict(packet=arr['states'][:1].copy(),command=out[0].numpy().copy(),hidden=out[2].numpy().copy())
    checkpoint=A.Base.Previous.Old.Existing.Base.P.checkpoint
    A.Base.Previous.Old.Existing.Base.P.checkpoint=lambda *args,**kw:(_ for _ in ()).throw(AssertionError('Original checkpoint forbidden in standalone loader'))
    try:assert A.frozen(cfg,path).phash()==shared.phash()
    finally:A.Base.Previous.Old.Existing.Base.P.checkpoint=checkpoint
    bad=copy.deepcopy(value);bad['states']['common']['mean'].reshape(-1)[0]+=1.
    try:A.unpack(A.blob(bad))
    except AssertionError:pass
    else:raise AssertionError('Corrupt shared weights accepted')
    wrong=copy.deepcopy(cfg);wrong['raw_sigma']=[.1,.1]
    try:A.frozen(wrong,path)
    except AssertionError:pass
    else:raise AssertionError('Wrong control configuration accepted')
    save(OUT/'model_configuration.json',cfg)
    import numpy as np
    with (OUT/'loader_fixture.npz').open('wb') as f:np.savez(f,**first_fixture)
    deny=[manifest[k]['path'] for k in ['normal','recovery','geometry']]
    save(OUT/'loader_deny_originals.json',dict(paths=deny))
    # Real separately pinned process: standalone pack only for model weights.
    proc=subprocess.run(['taskset','-c','8',str(ROOT/'run_stage.sh'),str(HERE/'run.py'),'loader_probe'],capture_output=True,text=True,timeout=60)
    assert proc.returncode==0,proc.stdout+proc.stderr
    assert read(OUT/'loader_probe.json')['state']=='PASS'
    hp=OUT/'helper_preflight';hp.mkdir();(DOC/'helper_preflight').mkdir()
    save(hp/'protocol.json',dict(absolute_all_stop=time.time()+1.5));save(hp/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t760-helper-test','--collect','--wait','--pipe','--slice=stage-weekend-20261127.slice',
        '--property=AllowedCPUs=15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M',
        '--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={ROOT}',
        sys.executable,str(HERE/'run.py'),'helper','preflight']
    test=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert test.returncode==0,test.stderr
    bound_bytes=4*2**20+8*2**20
    auth=read(DOC/'AUTHORIZATION.json');outside=used(ROOT/'stage/runs')-used(OUT)
    assert outside+bound_bytes+auth['margin_bytes']<auth['admission_bytes']
    catalog=HERE/'catalog.json';save(catalog,rows)
    inputs={r['path']:r['sha256'] for r in rows}
    for r in rows:
        if r['reference']:inputs[r['reference']['path']]=r['reference']['sha256']
    for k in ['normal','recovery','geometry']:inputs[manifest[k]['path']]=manifest[k]['sha256']
    prepared=dict(configuration=cfg,catalog_path=str(catalog),catalog_sha256=sha(catalog),
        shared_model=dict(path=str(path),sha256=sha(path),policy_hash=shared.phash(),content_hash=value['content_hash']),
        parent_manifest=str(ROOT/'stage/experiments/t754_protected_option_validation/latched_model.json'),
        source_inputs=inputs,**auth)
    save(OUT/'prepared.json',prepared)
    save(DOC/'BUDGET.json',dict(own=bound_bytes,model_stored_bytes=len(data),model_upper=4*2**20,
        all_metadata_receipts_failure_and_write_peaks_upper=8*2**20,structural_upper=bound_bytes,
        science_seconds=6000,audit_seconds=6000,preparation_upper_once=600,physics=0,commands=32,
        closed_form_per_role=dict(live=1,shadow=1,independent=1),copy_live_pack_in_preflight_reused=True,
        max_forward_step_pairs=1500000,actual_unique_tensor_bytes=2945672,prior_dual_tensor_bytes=5567648,
        original_normal_tensor_bytes=2779660,all436traces=True,no_navigation_claim=True))
    assert time.time()<bound['absolute_stop']
    save(DOC/'PREFLIGHT.json',dict(state='PASS',seconds=time.time()-start,construction_live=1,new_native=0,Actor=0,Value=0,optimizer=0,
        full_fixtures=2,fixture_step_pairs=forwards,real_standalone_child_old_weights_denied=True,
        actual_storage_aliases_verified=True,corrupt_weight_and_configuration_rejected=True,
        live_pack_reused_no_repeated_construction=True,actual_helper=True,source_matches=source.phash()==shared.equivalent_parent_hash()))

def np_value(q,key):
    if key in q.tape[-1]:return q.tape[-1][key]
    return q.tree_tape[-1][key]

def loader_probe():
    A,K=api();REAL_AFFINITY(0,{8});cfg=read(OUT/'model_configuration.json');deny=set(read(OUT/'loader_deny_originals.json')['paths'])
    old=Path.read_bytes
    def restricted(self):
        assert str(self) not in deny,'Standalone child attempted original weights/geometry access'
        return old(self)
    Path.read_bytes=restricted
    try:
        q=A.frozen(cfg,OUT/'shared_model.pt.gz')
        with A.np.load(OUT/'loader_fixture.npz',allow_pickle=False) as z:
            with A.torch.no_grad():out=q.step(A.torch.tensor(z['packet']),None)
            assert K.same(out[0].numpy(),z['command']) and K.same(out[2].numpy(),z['hidden'])
        save(OUT/'loader_probe.json',dict(state='PASS',pid=os.getpid(),cpu=sorted(os.sched_getaffinity(0)),original_weights_and_geometry_access_denied=True,
            body_calls=q.body_calls,unique_tensor_bytes=q.actual_unique_tensor_bytes(),new_native=0,new_optimizer=0))
    finally:Path.read_bytes=old

def register():
    previous()
    for u in ['stage-t760-preflight.service','stage-t760-helper-test.service','stage-t760.service','stage-t760-offline-finalizer.service']:stopped(u)
    assert read(DOC/'PREFLIGHT.json')['state']=='PASS' and not (OUT/'protocol.json').exists() and (DOC/'PRIMARY_REVIEW.md').exists()
    p=read(OUT/'prepared.json');now=time.time();p.update(registration_epoch=now,absolute_all_stop=min(now+3*3600,p['absolute_all_stop']),
        absolute_construction_stop=min(now+3*3600,p['absolute_learning_stop']))
    assert now+3600+3600+300<p['absolute_all_stop'] and now+3600+3600<p['absolute_construction_stop']
    old=read(ROOT/'stage/experiments/t759_action_risk_signal/inputs.json');files={f:h for f,h,size,stamp in old}
    for folder in [ROOT/'stage/experiments/t759_action_risk_signal',ROOT/'stage/runs/t759_action_risk_signal']:
        files.update({str(f):sha(f) for f in folder.rglob('*') if f.is_file()})
    files.update(p.pop('source_inputs'));files.update({str(f):sha(f) for f in HERE.glob('*') if f.is_file()})
    files.update({str(f):sha(f) for f in DOC.glob('*') if f.is_file() and f.suffix in ['.json','.md']})
    for f in [OUT/'shared_model.pt.gz',OUT/'model_configuration.json',OUT/'loader_fixture.npz',OUT/'loader_deny_originals.json',OUT/'prepared.json',OUT/'loader_probe.json']:
        files[str(f)]=sha(f)
    entries=[[f,h,Path(f).stat().st_size,Path(f).stat().st_mtime_ns] for f,h in sorted(files.items())]
    save(HERE/'inputs.json',entries);p['input_manifest']=dict(path=str(HERE/'inputs.json'),sha256=sha(HERE/'inputs.json'))
    save(HERE/'protocol.json',p);save(OUT/'protocol.json',p);global _p;_p=None;guard(protocol(),True)
    registry=read(WEEK/'STUDY_REGISTRY.json');assert len(registry['studies'])==11
    reserved=dict(science_seconds=6000,audit_seconds=6000,physics=0,commands=32,Actor_per_role=0,Value_per_role=0,closed_form_per_role=1,max_bytes=p['max_bytes'])
    for k,cap in [('science_seconds',100000),('audit_seconds',30000),('physics',250000000),('commands',16000)]:assert sum(x['reserved'].get(k,0) for x in registry['studies'])+reserved[k]<=cap
    assert max(sum(x['reserved'].get('closed_form_per_role',0) for x in registry['studies'])+1,0)<=16
    registry['studies'].append(dict(id='T760_EXACT_SHARED_BACKBONE',state='REGISTERED',root=str(OUT),docs=str(DOC),reserved=reserved,
        engineering_control_not_navigation=True,new_learning_mechanism=False))
    save(WEEK/'STUDY_REGISTRY.json',registry);save(DOC/'REGISTERED.json',dict(state='REGISTERED',epoch=now,inputs=len(entries),reserved=reserved))

def helper():
    h=module('t760_standard_process_resource_helper',ROOT/'stage/experiments/t699_unexecuted_continuation/run.py')
    test=len(sys.argv)>2 and sys.argv[2]=='preflight'
    h.OUT=OUT/'helper_preflight' if test else OUT;h.DOC=DOC/'helper_preflight' if test else DOC
    h.UNIT='stage-t760-helper-test.service' if test else UNIT;h.helper()

def launch():
    previous();stopped(UNIT);stopped('stage-t760-offline-finalizer.service');p=protocol();guard(p,True);assert not (OUT/'launch.json').exists()
    source=read(DOC/'LOCAL_SOURCE_SNAPSHOT.json');assert source['tree']==subprocess.check_output(['git','rev-parse','HEAD^{tree}'],text=True).strip()
    args=['systemd-run','--user','--unit=stage-t760','--collect','--slice=stage-weekend-20261127.slice','--property=Type=exec',
        '--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=800%','--property=Nice=19','--property=MemoryMax=8G','--property=MemorySwapMax=0',
        '--property=KillMode=control-group','--property=TimeoutStopSec=5',f'--property=RuntimeMaxSec={int(p["absolute_all_stop"]-time.time()-2)}',
        f'--property=WorkingDirectory={ROOT}',f'--property=StandardOutput=append:{OUT}/driver.log','--property=StandardError=inherit','--setenv=CUDA_VISIBLE_DEVICES=',
        str(ROOT/'run_stage.sh'),str(HERE/'run.py'),'driver']
    r=subprocess.run(args,capture_output=True,text=True);assert r.returncode==0,r.stderr
    save(OUT/'launch.json',dict(epoch=time.time(),unit=UNIT,source=source,remote='DEFERRED'))

def independent_pack(p,A):
    manifest=read(p['parent_manifest']);states={}
    for label in ['normal','recovery']:
        saved=A.torch.load(io.BytesIO(gzip.decompress(Path(manifest[label]['path']).read_bytes())),map_location='cpu',weights_only=False)
        assert saved['policy_hash']==manifest[label]['policy_hash'];states[label]=saved['joint_state']['actor']
    keys=sorted(set(states['normal'])&set(states['recovery']));assert len(keys)==21
    for k in keys:assert A.same(states['normal'][k],states['recovery'][k])
    with A.np.load(manifest['geometry']['path'],allow_pickle=False) as z:centers=z['centers'].copy();radii=z['radii'].copy()
    value=dict(architecture=A.ARCH,states=dict(common={k:states['normal'][k].clone() for k in keys},
        normal={k:v.clone() for k,v in states['normal'].items() if k not in keys},recovery={k:v.clone() for k,v in states['recovery'].items() if k not in keys}),
        configuration=copy.deepcopy(p['configuration']),normal_policy_hash=manifest['normal']['policy_hash'],recovery_policy_hash=manifest['recovery']['policy_hash'],
        centers=A.torch.tensor(centers),radii=A.torch.tensor(radii),integration='latched',common_keys=keys,new_learning=0)
    value['content_hash']=A.content_hash(value);return value

def compare_catalog(role,independent=False):
    p=protocol();guard(p,True);A,K=api();REAL_AFFINITY(0,{15});assert os.sched_getaffinity(0)=={15}
    start=time.time();assert not (OUT/(role+'_summary.json')).exists()
    assert time.time()<p['absolute_construction_stop']
    if role=='live':value=A.unpack(Path(p['shared_model']['path']).read_bytes())
    else:
        event(role,'BEFORE_COPY_PACK')
        if independent:value=independent_pack(p,A)
        else:
            q=A.Parent.frozen(p['configuration'],p['parent_manifest']);value=A.pack(p['configuration'],q.normal,q.recovery,q.centers,q.radii)
        event(role,'AFTER_COPY_PACK')
        assert value['content_hash']==p['shared_model']['content_hash']
        rebuilt=A.unpack(A.blob(value));assert rebuilt['content_hash']==value['content_hash']
    rows=read(p['catalog_path']);assert sha(p['catalog_path'])==p['catalog_sha256'] and len(rows)==436
    old=A.Parent.frozen(p['configuration'],p['parent_manifest']);q=A.Actor(value)
    assert q.equivalent_parent_hash()==old.phash();results=[];pairs=0;old_seconds=shared_seconds=0.
    if role=='shadow':rows=[rows[0],rows[-1]]
    timing=[]
    if role=='shadow':
        # No new pack is consumed: corrupt copies of this role's already
        # constructed payload exercise the decoder/schema rejection boundary.
        rejected=[]
        for name in ['missing_key','extra_key','wrong_shape','wrong_dtype','geometry','truncated']:
            corrupt=copy.deepcopy(value)
            if name=='missing_key':corrupt['states']['common'].pop('mean')
            elif name=='extra_key':corrupt['states']['common']['unexpected']=A.torch.zeros(1)
            elif name=='wrong_shape':corrupt['states']['common']['mean']=corrupt['states']['common']['mean'][:-1]
            elif name=='wrong_dtype':corrupt['states']['common']['mean']=corrupt['states']['common']['mean'].float()
            elif name=='geometry':corrupt['radii'][0]+=1.
            damaged=A.blob(corrupt)
            if name=='truncated':damaged=damaged[:len(damaged)//2]
            try:A.unpack(damaged)
            except (AssertionError,EOFError,RuntimeError,OSError):rejected.append(name)
            else:raise AssertionError('Corrupt standalone pack accepted: '+name)
        assert len(rejected)==6
        probe=A.Actor(value)
        try:probe.step(A.torch.zeros((1,120),dtype=A.torch.float32),A.torch.ones((1,1,64),dtype=A.torch.float64))
        except AssertionError:pass
        else:raise AssertionError('Wrong reset carry accepted')
        save(OUT/'shadow_redgreen.json',dict(state='PASS',corrupt_packs_rejected=rejected,
            wrong_reset_carry_rejected=True,no_extra_pack_construction=True))
    for index,r in enumerate(rows):
        guard(p);assert sha(r['path'])==r['sha256'];data,_=K.decode(Path(r['path']).read_bytes(),r['reference'])
        old.reset_noise();q.reset_noise();h0=h1=None;before_calls=q.body_calls;output_hash=hashlib.sha256()
        time0,time1=old_seconds,shared_seconds
        with A.torch.no_grad():
            for i,x in enumerate(data['states']):
                if i%100==0:guard(p)
                xx=A.torch.tensor(x[None]);first_shared=(index%2==1) if not independent else index%2==0
                if first_shared:
                    t=time.perf_counter();new=q.step(xx,h1);shared_seconds+=time.perf_counter()-t
                    t=time.perf_counter();original=old.step(xx,h0);old_seconds+=time.perf_counter()-t
                else:
                    t=time.perf_counter();original=old.step(xx,h0);old_seconds+=time.perf_counter()-t
                    t=time.perf_counter();new=q.step(xx,h1);shared_seconds+=time.perf_counter()-t
                assert len(original)==len(new)==4
                for a,b in zip(original,new):
                    if independent:assert a.dtype==b.dtype and a.shape==b.shape and a.numpy().tobytes()==b.numpy().tobytes()
                    else:assert A.same(a,b)
                h0,h1=original[2],new[2]
                for key,v in {**old.tape[-1],**old.tree_tape[-1]}.items():
                    assert K.same(v,np_value(q,key)) and K.same(v,data[key][i]),(role,r['id'],i,key)
                for label in ['normal','recovery']:
                    left=getattr(old,label);right=getattr(q,label)
                    assert A.same(left.previous_raw,right.previous_raw) and A.same(left.previous_location,right.previous_location)
                    assert left.sample==right.sample==False and left.rng is right.rng is None
                assert K.same(new[0][0].numpy(),data['actions'][i]) and K.same(h1[0,0].numpy(),data['normal_hidden_after'][i])
                output_hash.update(new[0].numpy().tobytes());output_hash.update(h1.numpy().tobytes())
                pairs+=1;assert pairs<=1500000
        assert q.body_calls-before_calls==len(data['states'])
        assert q.actual_unique_tensor_bytes()==2945672 and q.equivalent_parent_hash()==old.phash()
        record=dict(id=r['id'],source_sha256=r['sha256'],decisions=len(data['states']),output_and_carry_sha256=output_hash.hexdigest(),
            complete_output_tape_gate_and_actual_actions_equal=True,one_body_call_per_step=True)
        results.append(record)
        timing.append(dict(id=r['id'],decisions=len(data['states']),old_seconds=old_seconds-time0,
            shared_seconds=shared_seconds-time1,shared_over_old=(shared_seconds-time1)/(old_seconds-time0)))
        with (OUT/(role+'_timing.jsonl')).open('a') as f:f.write(json.dumps(timing[-1],separators=(',',':'))+'\n')
        with (OUT/(role+'_cases.jsonl')).open('a') as f:f.write(json.dumps(record,separators=(',',':'))+'\n')
        save(OUT/'progress.json',dict(role=role,cases=len(results),of=len(rows),step_pairs=pairs,old_seconds=old_seconds,shared_seconds=shared_seconds,epoch=time.time()))
    guard(p,True)
    save(OUT/(role+'_summary.json'),dict(state='PASS',pid=os.getpid(),seconds=time.time()-start,cases=len(results),step_pairs=pairs,
        content_hash=value['content_hash'],unique_tensor_bytes=q.actual_unique_tensor_bytes(),old_actor_step_seconds=old_seconds,
        shared_actor_step_seconds=shared_seconds,timing_is_whole_actor_step_not_native=True,no_speedup_requirement=True,
        ratio_shared_over_old=shared_seconds/old_seconds,
        per_trace_ratio_quantiles=A.np.quantile([r['shared_over_old'] for r in timing],[.25,.5,.75]).tolist(),
        exact_forward_scope='normalization_encoder_GRU_once; common compatibility readout recomputed in both heads',
        role=role,independent_code_partition=independent,new_native=0,new_optimizer=0))
    if independent:
        prior=[json.loads(line) for line in (OUT/'live_cases.jsonl').read_text().splitlines()]
        assert prior==results,'Independent complete role output differs'
        save(OUT/'audit.json',dict(state='PASS',all436_complete_sequences=True,independent_role_same_hashes=True,
            all_output_carry_tapes_gates_actual_actions_bitwise=True,new_native=0,new_optimizer=0))

def main():compare_catalog('live');compare_catalog('shadow')
def audit():
    assert not Path('/proc',str(read(OUT/'live_summary.json')['pid'])).exists()
    compare_catalog('independent',True)

def driver():
    p=protocol();guard(p,True);assert not (OUT/'DRIVER_STARTED.json').exists();os.sched_setaffinity(0,{15})
    save(OUT/'DRIVER_STARTED.json',dict(pid=os.getpid(),epoch=time.time()))
    log=(OUT/'helper.log').open('xb');h=subprocess.Popen([sys.executable,str(HERE/'run.py'),'helper'],stdout=log,stderr=log)
    ids=[h.pid];items=[];error=None
    try:
        until=time.time()+10
        while not (DOC/'AFFINITY_GUARD.json').exists() and time.time()<until:time.sleep(.05)
        assert read(DOC/'AFFINITY_GUARD.json')['pid']==h.pid and h.poll() is None
        for mode,seconds in [('main',3600),('audit',3600)]:
            begin=time.time();guard(p,True)
            with (OUT/(mode+'.log')).open('xb') as f:
                child=subprocess.Popen([str(ROOT/'run_stage.sh'),str(HERE/'run.py'),mode],stdout=f,stderr=f,start_new_session=True);ids.append(child.pid)
                save(OUT/'status.json',dict(state='ACTIVE',action=mode,child_pid=child.pid,absolute_action_stop=min(begin+seconds,p['absolute_all_stop']),epoch=begin))
                try:child.wait(timeout=min(seconds,p['absolute_all_stop']-begin-5));assert child.returncode==0,(mode,child.returncode)
                except BaseException:
                    if child.poll() is None:
                        os.killpg(child.pid,signal.SIGCONT);os.killpg(child.pid,signal.SIGTERM)
                        try:child.wait(timeout=5)
                        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                    raise
                finally:items.append(dict(mode=mode,pid=child.pid,returncode=child.returncode,seconds=time.time()-begin))
            assert h.poll() is None
    except BaseException:error=traceback.format_exc();save(OUT/'failure.json',dict(error=error,originals_preserved=True))
    finally:
        (OUT/'HELPER_STOP').touch()
        try:h.wait(timeout=5)
        except subprocess.TimeoutExpired:h.terminate();h.wait(timeout=3)
        log.close();alive=[i for i in ids if Path('/proc',str(i)).exists()];state='COMPLETE' if not error and not alive else 'FAILED'
        events=[json.loads(line) for line in (OUT/'construction_events.jsonl').read_text().splitlines()]
        actual={role:dict(before=sum(e['role']==role and e['state']=='BEFORE_COPY_PACK' for e in events),
            after=sum(e['role']==role and e['state']=='AFTER_COPY_PACK' for e in events)) for role in ['live','shadow','independent']}
        assert all(v['before']<=1 and v['after']<=v['before'] for v in actual.values())
        overhead=max(0.,time.time()-read(OUT/'DRIVER_STARTED.json')['epoch']-sum(x['seconds'] for x in items))
        save(OUT/'LEDGER.json',dict(state=state,children=items,totals=dict(physics=0,commands=16,Actor=0,Value=0,optimizer=0,
            closed_form_per_role_conservative={role:v['before'] for role,v in actual.items()},construction_actual_events=actual,
            science_seconds=600+overhead+sum(x['seconds'] for x in items if x['mode']=='main'),audit_seconds=sum(x['seconds'] for x in items if x['mode']=='audit'),
            driver_overhead=overhead,preparation_upper_once=600,uncompleted_role_counts_are_missing_not_zero=True)))
        seal=dict(state=state,error=error,scientific_pids=ids,all_scientific_processes_stopped=not alive,helper_stopped=h.poll() is not None,epoch=time.time())
        for f in [OUT/'SEALED.json',OUT/'FINAL_REPORT.json',OUT/'status.json',DOC/'FINAL_REPORT.json']:save(f,seal)

if __name__=='__main__':
    try:globals()[sys.argv[1]]()
    except BaseException:
        save(DOC/('FAILURE_'+sys.argv[1]+'.json'),dict(epoch=time.time(),error=traceback.format_exc(),originals_preserved=True));raise
