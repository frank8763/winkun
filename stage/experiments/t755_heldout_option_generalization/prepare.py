"""Single prospective reset/loader/codec/worker preflight, zero native steps."""
from pathlib import Path
import copy,gzip,importlib.util,json,math,os,subprocess,sys,time,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t755_prepare_controller',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE));import t755_native as N;import t755_runtime as R
K,A,np,torch=N.K,N.A,N.np,N.torch


def expanded(path):
    p=C.read(path)
    if '_study_data' in p:p.update(C.read(p['_study_data']['path']))
    return p


def main():
    start=time.time();bound=C.read(C.DOC/'PREPARATION_BOUND.json');stop=bound['absolute_stop']
    assert start<stop and not (C.OUT/'protocol.json').exists();C.previous();C.unit_stopped(C.UNIT);C.unit_stopped('stage-t755-offline-finalizer.service');C.unit_stopped('stage-t755-helper-test.service');C.OUT.mkdir(exist_ok=True)
    N.Base.G._real_affinity(0,{15});assert os.sched_getaffinity(0)=={15}
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    spec=importlib.util.spec_from_file_location('t755_preflight_resources',C.ROOT/'stage/experiments/t699_matched_value/t699_common.py')
    resource=importlib.util.module_from_spec(spec);spec.loader.exec_module(resource);resource.resources()
    import mujoco
    def forbidden(*args,**kwargs):raise AssertionError('T755 zero-native frozen preflight forbids native/grad/optimizer')
    mujoco.mj_step=forbidden;torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;torch.optim.Adam.step=forbidden
    parent=expanded(C.ROOT/'stage/experiments/t754_protected_option_validation/protocol.json')
    p={k:v for k,v in parent.items() if k not in ['inputs','input_manifest','_study_data','input_stats'] and
       (not isinstance(v,(dict,list)) or len(json.dumps(v))<8000)}
    p.update(C.read(C.DOC/'AUTHORIZATION.json'))
    manifest=C.read(C.ROOT/'stage/experiments/t754_protected_option_validation/latched_model.json')
    p.update(stage_cpus=list(range(8,16)),worker_log_bytes=65536,compact_bytes=32768,metadata_row_upper=6000)
    p['models']=dict(normal=manifest['normal'],latched=parent['models']['latched'])
    p['layout_rules']={'nominal':dict(seed=0,translation_bound_m=0.),
        'heldout_A':dict(seed=202611277551,translation_bound_m=.11),
        'heldout_B':dict(seed=202611277552,translation_bound_m=.11)}
    base=expanded(C.ROOT/'stage/runs/t743_coupled_support/protocol.json')
    jobs=[]
    for sector in [0,2,4,6]:
        j=copy.deepcopy(next(j for j in base['field_jobs'] if j['id']==f't502_field_sector{sector}_offset2'))
        for k in ['initial_contract','prospective_initial','layout_initial_contract','heldout_contract','recovery_first']:
            j.pop(k,None)
        angle=sector*math.pi/4;pose=j['fullfield_start_pose']
        pose[0]+=-math.sin(angle)*.071;pose[1]+=math.cos(angle)*.071;pose[2]+=math.radians(1.7)
        j.update(id=f'T755_nominal_sector{sector}',source_reset_id=f'T755_nominal_sector{sector}',layout_id='nominal',
            expected_initial120_sha256=None,delta_x_m=0.,delta_y_m=0.,delta_yaw_deg=0.,panel='new_starts')
        j['case']['step_cap']=64112;jobs.append(j)
    for layout in ['heldout_A','heldout_B']:
        for source in [jobs[0],jobs[2]]:
            j=copy.deepcopy(source);j.update(id=source['id'].replace('nominal',layout),layout_id=layout,panel='new_layouts')
            j['source_reset_id']=j['id'];jobs.append(j)
    assert len(jobs)==8
    C.save(C.DOC/'PROPOSED_JOBS.json',dict(jobs=jobs,layout_rules=p['layout_rules'],locked_before_model_outcomes=True,no_replacements=True))
    # Inspect actual historical hash metadata, not success labels. Hash-only
    # novelty includes failed histories and layouts as well as protected ones.
    files={};historical=set();scene_hashes=set();metadata_rows=0
    metadata=sorted((C.ROOT/'stage/runs').glob('**/cases.jsonl.gz'))
    for f in metadata:
        assert time.time()<stop
        files[str(f)]=C.sha(f)
        for line in gzip.decompress(f.read_bytes()).decode().splitlines():
            r=json.loads(line);h=r.get('array_hashes',{})
            keys=['initial_native_integration','scene_sha256','task_goal_xy']
            if all(k in h for k in keys):
                historical.add(tuple(h[k] for k in keys));scene_hashes.add(h['scene_sha256']);metadata_rows+=1
    folder=C.OUT/'geometry_preflight_remaining';folder.mkdir();N.E.N.offline();N.Base.C.ACTIVE=p
    module,native,create,w,_=N.setup_native(folder,p);original=copy.deepcopy(module.ACTIVE)
    prior_contracts=C.read(C.DOC/'NOVELTY_AND_RESET_AUDIT_002.json')['contracts']
    done={c['id']:c for c in prior_contracts};seen=set();contracts=[];invalid=[];reset_model=None
    try:
        for j in jobs:
            if j['id'] in done:
                c={k:v for k,v in done[j['id']].items() if k not in ['id','zero_native']}
                j['heldout_contract']=c;contracts.append(done[j['id']]);continue
            assert time.time()<stop;resource.resources();module.ACTIVE=copy.deepcopy(original);module.ACTIVE['circle_shift_x_m']=j.get('circle_shift_x_m',.6)
            current=None
            try:
                current=N.Session(j,native,create,w,lambda *args:None,forbidden,None)
                packet=current.packet();pose=np.asarray(current.env._pose()[:3]);hp,hg,ht=w.get(current.env)
                assert not current.env._collision() and not current.done() and not current.hidden.any()
                assert np.max(abs(pose-j['fullfield_start_pose']))<1e-10 and max(abs(pose[:2]))<=7
                assert np.max(abs(hp-pose))<1e-10 and np.all(hg==j['fullfield_goal_xy']) and not ht.any()
                assert current.env.data.time==0 and current.steps==0
                assert np.max(abs(N.E.N.K.H.rebuild(packet,pose,hp,current.goal,hg)-packet))<=2e-6
                c=dict(native_hash=A.digest(current.initial),scene=current.scene,
                    packet_hash=A.digest(packet),goal_hash=A.digest(current.goal))
                scene_array_hash=A.digest(np.frombuffer(bytes.fromhex(current.scene),np.uint8))
                key=(c['native_hash'],scene_array_hash,c['goal_hash'])
                assert key not in historical and key not in seen,'DUPLICATE_INITIAL_SCENE_GOAL'
                if j['layout_id']!='nominal':assert scene_array_hash not in scene_hashes,'LAYOUT_ALREADY_EXPOSED'
                seen.add(key);j['heldout_contract']=c;contracts.append(dict(id=j['id'],**c,zero_native=True))
                reset_model=current.env
            except BaseException:invalid.append(dict(id=j['id'],error=traceback.format_exc()))
            finally:
                if current:current.close()
    finally:w.close()
    C.save(C.DOC/'NOVELTY_AND_RESET_AUDIT.json',dict(state='PASS' if not invalid else 'NOT_ADMITTED',
        contracts=contracts,invalid=invalid,historical_metadata_files=len(metadata),historical_rows=metadata_rows,
        historical_unique_initial_scene_goals=len(historical),historical_scene_hashes=len(scene_hashes),
        coverage='all extant Stage cases.jsonl.gz array hashes; no claim inaccessible/deleted history read',
        no_policy_outcome_filter=True,new_native=0))
    assert not invalid and len(contracts)==8,'No replacement permitted for invalid or duplicate initial'
    p.update(jobs=jobs,exact_jobs=copy.deepcopy([jobs[0],jobs[4]]),record_bounds={j['id']:3072*642+65536 for j in jobs},
        failure_file_bytes=3584*642+65536,max_physics=1282240,per_arm_physics=641120,per_arm_commands=14,
        max_commands=70,worker_count=2)
    full=sum(p['record_bounds'].values())*2;exact=4*32768;fail=2*p['failure_file_bytes']
    metadata_bound=3*2**20;structural=full+exact+fail+metadata_bound
    outside=C.used(C.ROOT/'stage/runs')-C.used(C.OUT)
    assert structural<p['max_bytes'] and outside+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    C.save(C.DOC/'BUDGET.json',dict(structural_upper=structural,full_records=full,exact_records=exact,
        two_complete_inflight_failures=fail,metadata_logs_receipts_peaks=metadata_bound,
        max_bytes=p['max_bytes'],outside=outside,physics=p['max_physics'],commands=p['max_commands'],
        science_seconds=4000,audit_seconds=1500,prepare_science_upper_once=600,
        all_literal_bound=True,no_average_compression=True,new_learning=0,new_geometry=0))
    # A complete actual audited field trajectory exercises both frozen loaders
    # and the full-payload inspector; it is not another native rollout.
    oldp=parent;folder=C.ROOT/'stage/runs/t754_protected_option_validation/latched'
    rr=[R.decode_row(json.loads(line),oldp) for line in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
    r=next(r for r in rr if not r['exact'] and 'fullfield_start_pose' in r['request']['job'] and R.safe(r) and r['record_reference'])
    data,_=K.decode(Path(r['path']).read_bytes(),r['record_reference'])
    # Determine telemetry names from the frozen implementation, never labels.
    q=A.frozen(p,p['models']['latched']['path']);q.step(torch.tensor(data['states'][:1]),None);tree_keys=set(q.tree_tape[0])
    forwards=1
    for arm in ['normal','latched']:
        resource.resources()
        q=A.frozen(p,p['models'][arm]['path']);h=None
        assert q.phash()==p['models'][arm]['policy_hash']
        with torch.no_grad():
            for x,action in zip(data['states'],data['actions']):
                command,_,h,_=q.step(torch.tensor(x[None]),h);forwards+=1
                assert K.same(command[0].numpy(),action)
        logical={k:v.copy() for k,v in data.items() if arm=='latched' or k not in tree_keys}
        j=copy.deepcopy(r['request']['job']);j['layout_id']='nominal';j['heldout_contract']=dict(native_hash=A.digest(logical['initial_native_integration']),
            scene=bytes(logical['scene_sha256']).hex(),packet_hash=A.digest(logical['states'][0]),goal_hash=A.digest(logical['task_goal_xy']))
        row=copy.deepcopy(r);row.update(policy_hash=q.phash(),request=dict(model=p['models'][arm]['path'],job=j),
            array_hashes={k:A.digest(v) for k,v in logical.items()},array_digest=A.digest(logical))
        N.inspect(p,logical,row);forwards+=len(logical['states'])
        blob,_=K.encode(logical);rebuilt,_=K.decode(blob);R.compare(logical,rebuilt)
        assert len(blob)<=3072*len(logical['states'])+65536
        bad={k:v.copy() for k,v in logical.items()};bad['actions'][0,0]+=.01
        wrong=copy.deepcopy(row);wrong.update(array_hashes={k:A.digest(v) for k,v in bad.items()},array_digest=A.digest(bad))
        try:N.inspect(p,bad,wrong)
        except AssertionError:pass
        else:raise AssertionError('Corrupt actions accepted')
    assert K.selftest()['state']=='PASS'
    # Same real two-worker native factory/geometry and loader, cancelled before
    # the first physical step, including both novel scene rules and both arms.
    ctx=R.mp.get_context('spawn');counts=ctx.RawArray('q',3)
    folder=C.OUT/'worker_preflight';folder.mkdir()
    wp=dict(p,out=str(folder),native_stop_epoch=stop-5,max_physics=1)
    pool=R.Pool(wp,counts,lambda:None)
    try:
        for arm in ['normal','latched']:
            for batch in [jobs[:2],jobs[4:6],jobs[6:8]]:
                values,error=pool.request([dict(model=p['models'][arm]['path'],job=j,seed=None,query=False,cancel_probe=True) for j in batch])
                assert error is None and len(values)==2 and all(v['state']=='CANCEL_PASS' for _,v in values) and sum(counts)==0
    finally:pool.close()
    hp=C.OUT/'helper_preflight';hp.mkdir();(C.DOC/'helper_preflight').mkdir()
    C.save(hp/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(hp/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t755-helper-test','--collect','--wait','--pipe','--slice=stage-weekend-20261127.slice',
        '--property=AllowedCPUs=15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M',
        '--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}',
        sys.executable,str(HERE/'run.py'),'helper','preflight']
    x=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert x.returncode==0,x.stderr
    for v in p['models'].values():files[v['path']]=v['sha256']
    files[manifest['geometry']['path']]=manifest['geometry']['sha256']
    p['source_files']=files;C.save(C.OUT/'prepared.json',p)
    assert time.time()<stop
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',elapsed_seconds=time.time()-start,management_commands=34,
        actual_model_forward_steps=forwards,zero_native=0,Actor=0,Value=0,optimizer=0,new_geometry=0,
        all_eight_actual_resets=True,initial_history_and_scene_hash_verified=True,
        real_workers_both_models_three_scene_rules_cancel=True,corrupt_payload_rejected=True,codec_red_green=True,
        actual_helper=True,structural_upper=structural))
    print('T755_PREFLIGHT_PASS',flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'PREPARATION_FAILURE.json',dict(epoch=time.time(),error=traceback.format_exc(),raw_preserved=True));raise
