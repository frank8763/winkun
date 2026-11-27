"""One fixed prospective preflight; no native physics or model construction."""
from pathlib import Path
import copy,gzip,importlib.util,json,math,os,subprocess,sys,time,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t761_prepare_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE));import t761_native as N;import t761_runtime as R;import t761_geometry as Geo
K,A,np,torch=N.K,N.A,N.np,N.torch

def expanded(path):
    p=C.read(path)
    if '_study_data' in p:p.update(C.read(p['_study_data']['path']))
    return p

def main():
    start=time.time();stop=C.read(C.DOC/'PREPARATION_BOUND.json')['absolute_stop'];assert start<stop
    C.previous();assert not (C.OUT/'protocol.json').exists() and not (C.DOC/'PREFLIGHT.json').exists()
    N.Base.G._real_affinity(0,{15});assert os.sched_getaffinity(0)=={15}
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    resource=C.__dict__.get('resource')
    spec=importlib.util.spec_from_file_location('t761_metadata_resources',C.ROOT/'stage/experiments/t698_cross_representation_success/t698_resources.py')
    resource=importlib.util.module_from_spec(spec);spec.loader.exec_module(resource);resource.resources()
    import mujoco
    def forbidden(*a,**kw):raise AssertionError('T761 preflight0native/grad/optimizer')
    mujoco.mj_step=forbidden;torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;torch.optim.Adam.step=forbidden
    C.save(C.DOC/'GEOMETRY_COMPONENT_PREFLIGHT.json',Geo.selftest())
    parent=expanded(C.ROOT/'stage/experiments/t754_protected_option_validation/protocol.json')
    p={k:v for k,v in parent.items() if k not in ['inputs','input_manifest','_study_data','input_stats'] and (not isinstance(v,(dict,list)) or len(json.dumps(v))<8000)}
    p.update(C.read(C.DOC/'AUTHORIZATION.json'));manifest=C.read(C.ROOT/'stage/experiments/t754_protected_option_validation/latched_model.json')
    shared=C.read(C.WEEK/'t760/SHARED_INFERENCE_RESULTS.json')['standalone_model']
    p.update(models=dict(normal=manifest['normal'],latched=shared),stage_cpus=list(range(8,16)),worker_log_bytes=65536,
        compact_bytes=32768,metadata_row_upper=6000,worker_count=1,layout_rules={})
    p.update(max_physics=641120,per_arm_physics=320560,per_arm_commands=9,max_commands=64,
        failure_file_bytes=3584*642+65536)
    base=expanded(C.ROOT/'stage/runs/t743_coupled_support/protocol.json');jobs=[]
    for index,sector in enumerate([0,2,4,6]):
        j=copy.deepcopy(next(j for j in base['field_jobs'] if j['id']==f't502_field_sector{sector}_offset2'))
        for k in ['initial_contract','prospective_initial','layout_initial_contract','heldout_contract','recovery_first']:j.pop(k,None)
        angle=sector*math.pi/4;pose=j['fullfield_start_pose'];pose[0]+=math.sin(angle)*.053;pose[1]-=math.cos(angle)*.053;pose[2]-=math.radians(1.1)
        j.update(id=f'T761_layout{index}_sector{sector}',source_reset_id=f'T761_layout{index}_sector{sector}',layout_id=f'T761_layout{index}',
            expected_initial120_sha256=None,delta_x_m=0.,delta_y_m=0.,delta_yaw_deg=0.,panel='new_layouts')
        j['case']['step_cap']=64112;jobs.append(j)
    # Pure job definitions fixed before any reset, output or policy call.
    C.save(C.DOC/'PROPOSED_JOBS.json',dict(jobs=jobs,seeds=[2026112876101+i for i in range(4)],
        sort='lexicographic MuJoCo geom name',draw_order='all XY uniform(-.25,.25,(n,2)) then radii uniform(.85,1.15,n)',
        numpy_version=np.__version__,generator='default_rng PCG64',one_generator_family=True,no_replacements=True))
    N.E.N.offline();N.Base.C.ACTIVE=p
    folder=C.OUT/'geometry_preflight';folder.mkdir();module,native,create,w,_=N.setup_native(folder,p);original=copy.deepcopy(module.ACTIVE)
    try:
        source=copy.deepcopy(jobs[0]);source['layout_id']='nominal';env,_,_=N.E.N.K.R.task_env(create,source)
        try:
            circles=sorted([(env.model.geom(i).name,i) for i in range(env.model.ngeom) if env.model.geom(i).name.startswith('real_circle_obs_')])
            assert circles
            for index in range(4):
                seed=2026112876101+index;rng=np.random.default_rng(seed);delta=rng.uniform(-.25,.25,(len(circles),2));scales=rng.uniform(.85,1.15,len(circles));rows=[]
                for n,(name,i) in enumerate(circles):
                    pos=env.model.geom_pos[i].copy();size=env.model.geom_size[i].copy();newpos=pos.copy();newpos[:2]+=delta[n];newsize=size.copy();newsize[0]*=scales[n]
                    rows.append(dict(name=name,original_pos=pos.tolist(),original_size=size.tolist(),position=newpos.tolist(),size=newsize.tolist()))
                p['layout_rules'][f'T761_layout{index}']=dict(seed=seed,circles=rows)
        finally:env.close()
        C.save(C.DOC/'FIXED_LAYOUT_ARRAYS.json',dict(rules=p['layout_rules'],before_any_policy_forward=True,version=mujoco.__version__))
        files={};historical=set();scenes=set();rows_count=0
        metadata=sorted((C.ROOT/'stage/runs').glob('**/cases.jsonl.gz'))
        for f in metadata:
            assert time.time()<stop;files[str(f)]=C.sha(f)
            for line in gzip.decompress(f.read_bytes()).decode().splitlines():
                row=json.loads(line);hashes=row.get('array_hashes',{});keys=['initial_native_integration','scene_sha256','task_goal_xy']
                if all(k in hashes for k in keys):historical.add(tuple(hashes[k] for k in keys));scenes.add(hashes['scene_sha256']);rows_count+=1
        contracts=[];seen=set()
        for j in jobs:
            assert time.time()<stop;resource.resources();module.ACTIVE=copy.deepcopy(original);current=None
            try:
                current=N.Session(j,native,create,w,lambda *a:None,forbidden,None);packet=current.packet();pose=np.asarray(current.env._pose()[:3]);hp,hg,ht=w.get(current.env)
                assert not current.env._collision() and not current.done() and not current.hidden.any()
                assert current.steps==0 and current.env.data.time==0 and np.max(abs(pose-j['fullfield_start_pose']))<1e-10
                assert np.max(abs(hp-pose))<1e-10 and np.all(hg==j['fullfield_goal_xy']) and not ht.any()
                assert np.max(abs(N.E.N.K.H.rebuild(packet,pose,hp,current.goal,hg)-packet))<=2e-6
                c=dict(native_hash=A.digest(current.initial),scene=current.scene,packet_hash=A.digest(packet),goal_hash=A.digest(current.goal))
                key=(c['native_hash'],A.digest(np.frombuffer(bytes.fromhex(c['scene']),np.uint8)),c['goal_hash'])
                assert key not in historical and key not in seen and key[1] not in scenes,'NO_REPLACEMENT_DUPLICATE'
                seen.add(key);j['heldout_contract']=c;contracts.append(dict(id=j['id'],**c))
            finally:
                if current:current.close()
    finally:w.close()
    C.save(C.DOC/'NOVELTY_AND_RESET_AUDIT.json',dict(state='PASS',contracts=contracts,historical_metadata_files=len(metadata),historical_rows=rows_count,
        historical_unique_keys=len(historical),historical_scene_count=len(scenes),coverage='all extant Stage cases.jsonl.gz array hashes; not inaccessible history',
        no_outcome_filter=True,new_native=0,one_family=True))
    p.update(jobs=jobs,exact_jobs=copy.deepcopy(jobs[:1]),record_bounds={j['id']:3072*642+65536 for j in jobs})
    full=sum(p['record_bounds'].values())*2;exact=2*32768;failure=p['failure_file_bytes'];meta=3*2**20;structural=full+exact+failure+meta
    outside=C.used(C.ROOT/'stage/runs')-C.used(C.OUT)
    assert structural<p['max_bytes'] and outside+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    C.save(C.DOC/'BUDGET.json',dict(structural_upper=structural,full_records=full,exact_records=exact,one_complete_inflight_failure=failure,
        metadata_logs_write_peaks=meta,own_max=p['max_bytes'],outside=outside,all_literal_bound=True,new_model_copies=0,physics=641120,
        science=4000,audit=1500,preparation600_once_includes_prior_synthetic_inspection_upper60=True))
    # Full actual immutable inactive field fixture, both own reset carries.
    rr=[R.decode_row(json.loads(x),parent) for x in gzip.decompress((C.ROOT/'stage/runs/t754_protected_option_validation/latched/cases.jsonl.gz').read_bytes()).decode().splitlines()]
    row=next(r for r in rr if not r['exact'] and 'fullfield_start_pose' in r['request']['job'] and R.safe(r) and r['record_reference'])
    data,_=K.decode(Path(row['path']).read_bytes(),row['record_reference']);q=A.frozen(p,p['models']['latched']['path']);q.step(torch.tensor(data['states'][:1]),None);tree=set(q.tree_tape[0]);forwards=1
    for arm in ['normal','latched']:
        q=A.frozen(p,p['models'][arm]['path']);h=None
        with torch.no_grad():
            for x,act in zip(data['states'],data['actions']):
                command,_,h,_=q.step(torch.tensor(x[None]),h);assert K.same(command[0].numpy(),act);forwards+=1
        logical={k:v.copy() for k,v in data.items() if arm=='latched' or k not in tree}
        j=copy.deepcopy(row['request']['job']);j.update(layout_id='nominal',heldout_contract=dict(native_hash=A.digest(logical['initial_native_integration']),scene=bytes(logical['scene_sha256']).hex(),packet_hash=A.digest(logical['states'][0]),goal_hash=A.digest(logical['task_goal_xy'])))
        r=copy.deepcopy(row);r.update(policy_hash=q.phash(),request=dict(model=p['models'][arm]['path'],job=j),array_hashes={k:A.digest(v) for k,v in logical.items()},array_digest=A.digest(logical))
        N.inspect(p,logical,r);forwards+=len(logical['states'])
        blob,_=K.encode(logical);rebuilt,_=K.decode(blob);R.compare(logical,rebuilt);assert len(blob)<=3072*len(logical['states'])+65536
        bad={k:v.copy() for k,v in logical.items()};bad['actions'][0,0]+=.01;wrong=copy.deepcopy(r);wrong.update(array_hashes={k:A.digest(v) for k,v in bad.items()},array_digest=A.digest(bad))
        try:N.inspect(p,bad,wrong)
        except AssertionError:pass
        else:raise AssertionError('Corrupt actions accepted')
    assert K.selftest()['state']=='PASS'
    ctx=R.mp.get_context('spawn');counts=ctx.RawArray('q',2);folder=C.OUT/'worker_preflight';folder.mkdir()
    pool=R.Pool(dict(p,out=str(folder),native_stop_epoch=stop-5,max_physics=1),counts,lambda:None)
    try:
        for arm in ['normal','latched']:
            for j in jobs:
                values,error=pool.request([dict(model=p['models'][arm]['path'],job=j,seed=None,query=False,cancel_probe=True)])
                assert error is None and len(values)==1 and values[0][1]['state']=='CANCEL_PASS' and sum(counts)==0
    finally:pool.close()
    hp=C.OUT/'helper_preflight';hp.mkdir();(C.DOC/'helper_preflight').mkdir();C.save(hp/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(hp/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t761-helper-test','--collect','--wait','--pipe','--slice=stage-weekend-20261127.slice','--property=AllowedCPUs=15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}',sys.executable,str(HERE/'run.py'),'helper','preflight']
    x=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert x.returncode==0,x.stderr
    for v in p['models'].values():files[v['path']]=v['sha256']
    # Link complete immutable source and historical identity evidence, not controls.
    for f,h,size,stamp in C.read(C.ROOT/'stage/experiments/t760_exact_shared_backbone/inputs.json'):files[f]=h
    for folder in [C.ROOT/'stage/experiments/t760_exact_shared_backbone',C.ROOT/'stage/runs/t760_exact_shared_backbone',C.WEEK/'t760']:
        for f in folder.rglob('*'):
            if f.is_file():files[str(f)]=C.sha(f)
    p['source_files']=files;C.save(C.OUT/'prepared.json',p);assert time.time()<stop
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',elapsed_seconds=time.time()-start,management_commands=18,actual_model_forward_steps=forwards,
        native=0,Actor=0,Value=0,optimizer=0,new_geometry_construction=0,new_model_pack_copy=0,all4reset_novel=True,
        actual_one_worker_both_models_all4cancel=True,full_schema_inspector_codec_corrupt_redgreen=True,helper=True,structural_upper=structural))
    print('T761_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'PREPARATION_FAILURE.json',dict(epoch=time.time(),error=traceback.format_exc(),originals_preserved=True));raise
