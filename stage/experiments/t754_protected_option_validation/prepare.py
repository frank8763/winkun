"""Full zero-native preflight and structural, worst-case admission."""
from pathlib import Path
import copy, gzip, importlib.util, io, json, os, subprocess, sys, time, traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t754_bounded_preflight_controller',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE))
import t754_native as N
import t754_runtime as R
import t754_codec as K
A,np,torch,digest=N.A,N.np,N.torch,N.digest


def expanded(path):
    p=C.read(path)
    if '_study_data' in p:p.update(C.read(p['_study_data']['path']))
    return p
def rows(path):return [json.loads(x) for x in gzip.decompress(Path(path).read_bytes()).decode().splitlines()]


def reference_container_bound(source,max_n,reference):
    """Exact JSON/ZIP/header ceiling; literal DATA is budgeted separately.

    Successful inactive records require base fields equal to canonical, branch
    carry aliases exact, and zero gate flags. Seven remaining arrays may be
    literal, conservatively including the already-shared hold witness.
    """
    n=len(source['states']);schema={k:(v.dtype,tuple(max_n if x==n else max_n+1 if x==n+1 else x for x in v.shape))
        for k,v in source.items() if k not in ['source_prefix_actions','recovery_first']}
    extras={k:('u1',(max_n,)) for k in ['gate_mode','gate_support','gate_signal']}
    extras.update(gate_entries=('<u2',(max_n,)),gate_tick=('<i8',(max_n,)),gate_last_progress=('<i8',(max_n,)),gate_reference=('<f8',(max_n,)))
    for k in ['normal_hidden_after','recovery_hidden_before','recovery_hidden_after']:extras[k]=('<f8',(max_n,64))
    for k in ['normal_command','recovery_command']:extras[k]=('<f4',(max_n,2))
    for k in ['normal_raw','recovery_raw','normal_location','recovery_location']:extras[k]=('<f8',(max_n,2))
    fields={};longest=max([*schema,*extras],key=len)
    for k,(dt,shape) in {**schema,**extras}.items():
        dt=np.dtype(dt);count=1
        for x in shape:count*=x
        desc=dict(dtype=dt.str,shape=list(shape),bytes_sha256='f'*64,nbytes=count*dt.itemsize)
        if k in schema:methods=[dict(kind='reference',field=k)]
        elif k in ['gate_mode','gate_support','gate_signal','gate_entries']:methods=[dict(kind='constant',scalar_bytes='f'*(2*dt.itemsize))]
        elif k in ['normal_hidden_after','recovery_hidden_after']:
            methods=[dict(kind='shifted_hidden',before='hidden_before',last='last_hidden_after'),dict(kind='alias',field=longest)]
        elif k in ['normal_command','normal_raw','normal_location','recovery_hidden_before']:
            methods=[dict(kind='alias',field=longest)]
        else:methods=[dict(kind='literal',member='literal_127.npy'),dict(kind='constant',scalar_bytes='f'*(2*dt.itemsize)),dict(kind='alias',field=longest)]
        method=max(methods,key=lambda x:len(json.dumps(x,separators=(',',':'))));fields[k]=dict(**desc,**method)
    meta=dict(version=1,reference=reference,order=list(fields),fields=fields)
    metadata=len(json.dumps(meta,separators=(',',':')).encode())
    # ZIP_STORED, seekable BytesIO: one manifest + <=7 literals, no ZIP64.
    zip_headers=22+(30+46+2*len('manifest.json'))+7*(30+46+2*len('literal_127.npy'))
    return metadata+zip_headers+7*256


def main():
    start=time.time();bound=C.read(C.DOC/'PREPARATION_UNEXECUTED_BOUND.json');stop=bound['absolute_preparation_stop']
    assert start<stop;w=C.previous();C.unit_stopped(C.UNIT);C.unit_stopped('stage-t754-offline-finalizer.service')
    resume=len(sys.argv)>1 and sys.argv[1]=='unexecuted'
    if resume:
        assert C.OUT.exists() and not (C.OUT/'protocol.json').exists()
        assert 'Structural admission rejected' in C.read(C.DOC/'PREPARATION_FAILURE_001.json')['error']
    else:assert not C.OUT.exists();C.OUT.mkdir()
    N.Base.G._real_affinity(0,{15});assert os.sched_getaffinity(0)=={15}
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    import mujoco
    def forbidden(*args,**kwargs):raise AssertionError('Preflight forbids all new native/gradient/optimizer work')
    mujoco.mj_step=forbidden;torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;torch.optim.Adam.step=forbidden
    base=expanded(C.ROOT/'stage/runs/t743_coupled_support/protocol.json')
    # Retain scalar factory configuration and small actor configuration only;
    # unrelated historical training datasets are not copied into new outputs.
    p={k:v for k,v in base.items() if k not in ['inputs','input_stats','_input_manifest','_study_data','schedule'] and
        (not isinstance(v,(dict,list)) or len(json.dumps(v))<8000)}
    p.update(C.read(C.DOC/'AUTHORIZATION.json'));p.update(raw_sigma=[.05,.05],stage_cpus=list(range(8,16)),worker_log_bytes=65536)
    qual=expanded(C.ROOT/'stage/runs/t753_unexecuted_helper_recovery/protocol.json')
    live=C.read(C.ROOT/'stage/runs/t753_unexecuted_helper_recovery/live.json')
    assert live['qualified'] and C.read(C.WEEK/'t753/unexecuted_helper_recovery/FINAL_CHECK.json')['geometry_qualified']
    geometry_path=C.ROOT/'stage/runs/t753_unexecuted_helper_recovery/live_geometry.npz'
    geometry=dict(path=str(geometry_path),sha256=C.sha(geometry_path),centers_hash=live['center_hash'],radii_hash=live['radii_hash'])
    parent=C.read(C.ROOT/'stage/runs/t751_committed_recovery_rl/learn/final_hybrid_model.json')
    models={};files={str(geometry_path):C.sha(geometry_path)}
    for arm in ['latched','instantaneous']:
        manifest=dict(architecture=A.ARCH,integration=arm,normal=parent['normal'],recovery=parent['recovery'],geometry=geometry)
        path=HERE/(arm+'_model.json')
        if resume:assert C.read(path)==manifest
        else:assert not path.exists();C.save(path,manifest)
        q=A.frozen(p,path);models[arm]=dict(path=str(path),sha256=C.sha(path),policy_hash=q.phash())
        files[str(path)]=C.sha(path)
    files.update({parent[k]['path']:parent[k]['sha256'] for k in ['normal','recovery']})
    old_folder=C.ROOT/'stage/runs/t743_coupled_support/candidate_old410'
    new_folder=C.ROOT/'stage/runs/t743_coupled_support/candidate_new174'
    old_rows=[r for r in rows(old_folder/'cases.jsonl.gz') if not r.get('exact')]
    new_rows=[r for r in rows(new_folder/'cases.jsonl.gz') if not r.get('exact')]
    for folder in [old_folder,new_folder]:
        assert C.read(folder/'audit.json')['state']=='PASS'
        for name in ['cases.jsonl.gz','summary.json','audit.json']:files[str(folder/name)]=C.sha(folder/name)
    pilot=expanded(C.ROOT/'stage/runs/t747_rl_tree_pilot/protocol.json')
    new_jobs=pilot['panels']['pilot18']['jobs'];old_jobs=base['panels']['old410']['jobs']
    assert len(old_jobs)==410 and len(new_jobs)==18
    selected=old_rows+[next(r for r in new_rows if r['job_id']==j['id']) for j in new_jobs]
    jobs=copy.deepcopy(old_jobs+new_jobs);assert len({j['id'] for j in jobs})==428
    stats={x['path']:x for x in live['row_stats']};by_id={r['job_id']:r for r in selected}
    assert [j['id'] for j in old_jobs]==[r['job_id'] for r in old_rows]
    record_bounds={};decision_counts={};active=[]
    for job in jobs:
        r=by_id[job['id']];stat=stats[r['path']]
        assert r['policy_hash']==parent['normal']['policy_hash']
        inactive=not any(x['active_decisions'] for x in stat['baseline_path_gate'])
        job['t754_no_baseline_gate']=inactive
        job['t754_record_reference']=dict(path=r['path'],sha256=r['sha256'])
        # These are historical acquisition annotations, never physical reset fields.
        for key in ['recovery_first','gap_teacher_first','branch_decision','branch_command','branch_latent']:
            job.pop(key,None)
        n=stat['decisions'];decision_counts[job['id']]=n
        if inactive:record_bounds[job['id']]=96*n+14000
        else:
            assert 'fullfield_start_pose' in job
            active.append(job['id']);record_bounds[job['id']]=3072*((job['case']['step_cap']+99)//100)+65536
        files[r['path']]=r['sha256']
    assert len(active)==4 and set(active)<=set(j['id'] for j in new_jobs)
    exact_jobs=copy.deepcopy(jobs[:7]+jobs[410:]);assert len(exact_jobs)==25
    maximum_holds=max((j['case']['step_cap']+99)//100 if not j['t754_no_baseline_gate'] else decision_counts[j['id']]+1 for j in jobs)
    fixture=K.load_npz(old_rows[0]['path'])
    longest_ref=max((j['t754_record_reference'] for j in jobs),key=lambda x:len(json.dumps(x)))
    container_upper=reference_container_bound(fixture,maximum_holds,longest_ref)
    assert container_upper<=14000,('Reference container ceiling not proven',container_upper)
    failure_file=3584*maximum_holds+65536
    compact=32768
    # The factual job is compared to the immutable protocol catalog before a
    # SHA-bound metadata reference replaces its repeated JSON representation.
    metadata_per_row=6000
    fresh=2*sum(record_bounds.values());exact=2*sum(12*((j['case']['step_cap']+99)//100)+4096 for j in exact_jobs)
    # Includes two protocols/prepared metadata, full seven-worker failure
    # prefixes (also exact mismatch), every row/receipt/log, and write peaks.
    metadata=906*metadata_per_row+50*16384+2*2**20+14*65536+512*2**10
    structural=fresh+exact+7*failure_file+metadata
    assert structural<p['max_bytes'],('Structural admission rejected',structural,p['max_bytes'])
    p.update(jobs=jobs,exact_jobs=exact_jobs,models=models,record_bounds=record_bounds,decision_counts=decision_counts,
        failure_file_bytes=failure_file,compact_bytes=compact,metadata_row_upper=metadata_per_row,
        max_physics=2*sum(j['case']['step_cap'] for j in jobs+exact_jobs),per_arm_physics=sum(j['case']['step_cap'] for j in jobs+exact_jobs),
        max_commands=964,per_arm_commands=467,required403_ids=base['required403_ids'],source_ids=base['source_ids'],
        new18_ids=[j['id'] for j in new_jobs],baseline18=[dict(id=j['id'],safe=R.safe(by_id[j['id']])) for j in new_jobs],
        prior_T751_gain_ids=C.read(C.WEEK/'t751/PAIRED_RESULTS.json')['gained'])
    fixture=K.load_npz(old_rows[0]['path'])
    p['shared_reference_fields']=[k for k in fixture if k not in ['source_prefix_actions','recovery_first']]
    assert p['max_physics']<=100000000 and p['max_commands']<=1600
    outside=C.used(C.ROOT/'stage/runs')-C.used(C.OUT)
    assert outside+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    # Every full protected fixture is source-native evidence, not a newly run
    # hybrid. This preflight validates executable identity and record format.
    protected_new=[r for r in selected[410:] if R.safe(r)];assert len(protected_new)==14
    fixtures=[old_rows[0],max(old_rows,key=lambda r:stats[r['path']]['decisions'])]+protected_new
    forwards=0;largest_slope=0;largest_record=0;last_fixture=None
    for arm in models:
        for r in fixtures:
            assert time.time()<stop;w.C.previous().C.resources()
            a=K.load_npz(r['path']);q=A.frozen(p,models[arm]['path']);h=None
            with torch.no_grad():
                for index,x in enumerate(a['states']):
                    command,_,h,_=q.step(torch.tensor(x[None]),h);forwards+=2
                    assert K.same(command[0].numpy(),a['actions'][index])
                    for k,v in q.tape[-1].items():assert K.same(np.asarray(v),a[k][index])
            logical={k:v for k,v in a.items() if k not in ['source_prefix_actions','recovery_first']}
            logical.update({k:np.asarray([x[k] for x in q.tree_tape]) for k in q.tree_tape[0]})
            row=copy.deepcopy(r);job=next(j for j in jobs if j['id']==r['job_id'])
            row.update(seed=None,actual_unforced=True,request=dict(model=models[arm]['path'],job=job),policy_hash=q.phash(),
                array_hashes={k:digest(v) for k,v in logical.items()},array_digest=digest(logical))
            N.inspect(p,logical,row);forwards+=2*len(a['states'])
            encoded,meta=K.encode(logical,job['t754_record_reference']);rebuilt,_=K.decode(encoded,job['t754_record_reference'])
            R.compare(logical,rebuilt);assert len(encoded)<=record_bounds[job['id']]
            full,full_meta=K.encode(logical,None);restored,_=K.decode(full);R.compare(logical,restored)
            assert full_meta['fields']['next_states']['kind']=='shifted_states'
            assert len(full)<3072*len(a['states'])+65536
            largest_record=max(largest_record,len(encoded));last_fixture=(logical,row)
            # Numeric payload dimension bound is fixed by schema; source-only
            # extra keys were excluded and native clock/normalization unchanged.
            n=len(a['states']);slope=fixed=0
            for k,v in logical.items():
                if k=='next_states':fixed+=v[0].nbytes
                elif v.ndim and len(v)==n:slope+=v[0].nbytes
                elif k.startswith('history_') and len(v)==n+1:slope+=v[0].nbytes;fixed+=v[0].nbytes
                else:fixed+=v.nbytes
            assert slope<=3072 and fixed<=8192;(largest_slope:=max(largest_slope,slope))
    logical,row=last_fixture
    rejected=0
    for key in ['gate_mode','recovery_hidden_before','rewards']:
        bad={k:v.copy() for k,v in logical.items()};bad[key].reshape(-1)[0]+=.001 if bad[key].dtype.kind=='f' else 1
        wrong=copy.deepcopy(row);wrong.update(array_hashes={k:digest(v) for k,v in bad.items()},array_digest=digest(bad))
        try:N.inspect(p,bad,wrong)
        except AssertionError:rejected+=1
        else:raise AssertionError('Corrupt full payload accepted: '+key)
    assert rejected==3
    assert K.selftest()['state']=='PASS'
    # Start the same seven worker/factory code used in science, zero mj_step.
    folder=C.OUT/'worker_preflight';folder.mkdir();ctx=R.mp.get_context('spawn');counts=ctx.RawArray('q',8)
    wp=dict(p,out=str(folder),native_stop_epoch=min(stop,time.time()+90),max_physics=1000,worker_log_bytes=4096)
    pool=R.Pool(wp,counts,lambda:None)
    try:
        for model in models.values():
            values,error=pool.request([dict(model=model['path'],job=j,seed=None,query=False,cancel_probe=True) for j in jobs[:7]])
            assert error is None and len(values)==7 and all(v['state']=='CANCEL_PASS' for request,v in values)
            assert sum(counts)==0
    finally:pool.close()
    hp=C.OUT/'helper_preflight';hp.mkdir();(C.DOC/'helper_preflight').mkdir()
    C.save(hp/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(hp/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t754-helper-test','--collect','--wait','--pipe','--slice=stage-weekend-20261127.slice',
        '--property=AllowedCPUs=15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M',
        '--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}',
        sys.executable,str(HERE/'run.py'),'helper','preflight']
    x=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert x.returncode==0,x.stderr
    assert time.time()<stop
    p['source_files']=files;C.save(C.OUT/'prepared.json',p)
    assert (C.OUT/'prepared.json').stat().st_size<2*2**20
    budget=dict(state='FULL_WORST_STRUCTURAL',fresh_records=fresh,exact_records=exact,all_seven_full_failure_prefixes=7*failure_file,
        metadata_logs_receipts_and_write_peaks=metadata,structural_upper=structural,own_bytes=p['max_bytes'],outside_bytes=outside,
        margin_bytes=p['margin_bytes'],physics=p['max_physics'],commands=p['max_commands'],science_seconds=14000,audit_seconds=6000,
        prepare_upper_once=600,component_upper180_included=True,main_each4500=True,audit_each1800=True,
        actual_payload_slope=largest_slope,largest_tested_reference_record=largest_record,reference_container_schema_upper=container_upper,Actor=0,Value=0,optimizer=0,new_geometry=0,
        actual_two_frozen_model_tensor_bytes=5563220,gate_tensor_bytes=4428,shared_body=False)
    C.save(C.DOC/'BUDGET_PROPOSAL.json',budget)
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',elapsed_seconds=time.time()-start,policy_forward_steps=forwards,
        management_commands=30,new_native=0,new_geometry=0,new_optimizer=0,actual_seven_workers_both_model_cancel=True,
        actual_canonical_factory_and_helper=True,full_fixture_carry_actions_payload_codec_and_independent_inspector=True,
        corrupt_payload_rejections=3,all_originals_preserved=True,fixtures_reuse_old_physics_NOT_new_hybrid_native=True,
        source_files=len(files),structural_upper=structural,terminal_metadata='fixed scalar outcomes + contact count; no unbounded text contact list'))
    print('T754_COMPLETE_ZERO_NATIVE_PREFLIGHT_PASS',json.dumps(budget),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'PREPARATION_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
