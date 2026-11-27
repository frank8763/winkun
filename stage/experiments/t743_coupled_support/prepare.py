"""Zero-learning source, payload, actual worker/helper and budget preflight."""
from pathlib import Path
import importlib.util,sys,copy,gzip,json,time,os,subprocess,traceback,resource,shutil
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('t743_prepare_controller',HERE/'run.py');C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
import acquisition_native as RN
A,np,torch=C.A,C.A.np,C.A.torch

def main():
    started=time.time();deadline=started+600;C.old_stopped();C.unit_stopped(C.UNIT);C.unit_stopped('stage-t743-zero-geometry.service')
    assert not (C.OUT/'prepared.json').exists() and not (C.DOC/'PREFLIGHT.json').exists()
    RN.Base.G._real_affinity(0,{15});torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    import mujoco
    def forbidden(*a,**kw):raise AssertionError('No preparation gradients/optimizer/native')
    mujoco.mj_step=forbidden;torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;torch.optim.Adam.step=forbidden
    p=C.read(C.ROOT/'stage/runs/t741_stochastic_recovery/protocol.json');p.update(C.read(p['_study_data']['path']))
    for key in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(key,None)
    original=C.read(C.ROOT/'stage/runs/t703_projected_local/protocol.json')
    for key in ['input_mean','input_scale','initial','protected403_rows','novel_rows','required403_ids','source_ids']:
        p[key]=copy.deepcopy(original[key])
    p.update(id='T743_COUPLED_SUPPORT',raw_sigma=[.05,.05],new_learning_window_authorized=False,new_RL=False,
        new_Adam=0,new_Value=0,max_bytes=504*2**20,child_bytes=256*2**20,admission_bytes=int(9.75*2**30),
        margin_bytes=128*2**20,global_bytes=10*2**30,absolute_all_stop=deadline,absolute_native_stop=deadline,
        absolute_learning_stop=0,new_science_seconds=9000,new_audit_seconds=3000)
    reference=C.read(C.ROOT/'stage/runs/t703_projected_local/fit/summary.json')['finals']['proj8']['model']
    replay=C.read(C.ROOT/'stage/runs/t712_retention_tradeoff/new_replay50/summary.json')['model']
    p['support_reference']=reference;p['reference_models']=dict(compact=reference,replay50=replay)
    inputs=set();evidence={}
    def source(path):
        path=Path(path);inputs.add(str(path));return path
    def guard():assert time.time()<deadline;C.C.resources()
    def cases(rel):
        folder=C.ROOT/rel;summary=C.read(source(folder/'summary.json'));audit=C.read(source(folder/'audit.json'))
        assert summary['state']=='COMPLETE' and audit['state']=='PASS'
        source(folder/'cases.jsonl.gz');rr=[json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
        rr=[x for x in rr if not x.get('exact')]
        for row in rr:
            guard();assert C.sha(source(row['path']))==row['sha256']
        return rr,summary
    compact1,s1=cases('stage/runs/t703_projected_local/new_proj8');compact2,s2=cases('stage/runs/t711_fresh_starts/new_compact')
    assert s1['model']==s2['model']==reference
    compact=compact1+compact2;assert len(compact)==len({r['job_id'] for r in compact})==174
    replay78,sr=cases('stage/runs/t712_retention_tradeoff/new_replay50');assert sr['model']==replay and len(replay78)==78
    known_compact=C.read(source(C.ROOT/'stage/runs/t703_projected_local/known_proj8/summary.json'))
    assert C.read(source(C.ROOT/'stage/runs/t703_projected_local/known_proj8/audit.json'))['state']=='PASS'
    known_replay=C.read(source(C.ROOT/'stage/runs/t712_retention_tradeoff/known_replay50/summary.json'))
    assert C.read(source(C.ROOT/'stage/runs/t712_retention_tradeoff/known_replay50/audit.json'))['state']=='PASS'
    assert known_compact['state']=='COMPLETE' and known_compact['model']==reference
    assert known_replay['state']=='COMPLETE' and known_replay['model']==replay
    source(C.ROOT/'stage/runs/t703_projected_local/protocol.json');source(C.ROOT/'stage/runs/t712_retention_tradeoff/protocol.json')
    baselines={x['job_id']:x for x in p['panels']['exposed174']['baseline_rows']}
    compact_by={x['job_id']:x for x in compact}
    for row in compact+replay78:
        guard();base=baselines[row['job_id']];a=RN.Base.C.E.N.S.arrays(row['path']);b=RN.Base.C.E.N.S.arrays(base['path'])
        source(base['path']);assert C.sha(base['path'])==base['sha256']
        for key in ['states','poses','history_poses','history_goals','history_times']:assert np.array_equal(a[key][0],b[key][0]),('baseline_initial',row['job_id'],key)
        for key in ['initial_native_integration','task_goal_xy','scene_sha256']:assert np.array_equal(a[key],b[key]),('baseline_initial',row['job_id'],key)
        jobs={x['id']:x for x in p['panels']['exposed174']['jobs']}
        assert row['request']['job']['case']==jobs[row['job_id']]['case']
    safe=lambda r:bool(r['success'] and not r['collision'] and not r.get('field_boundary'))
    assert sum(safe(r) for r in compact)==77 and sum(r['collision'] for r in compact)==53
    evidence.update(compact174_rows=compact,replay78_rows=replay78,compact_known=known_compact,replay_known=known_replay,
        compact174_safe=77,compact174_collision=53,all_initial_pairing_exact=True)
    old403=p['panels']['old403'];source_jobs=[j for j in original['evaluation_jobs'] if j['id'] in original['source_ids']]
    assert len(source_jobs)==7 and not set(j['id'] for j in source_jobs)&set(j['id'] for j in old403['jobs'])
    p['panels']['old410']=dict(jobs=old403['jobs']+source_jobs,exact_jobs=old403['jobs'][:4]+source_jobs,
        baseline_rows=old403['baseline_rows']+[dict(job_id=r['id'],path=r['path'],sha256=r['sha256']) for r in original['novel_rows']])
    p['panels']['exposed174']['exact_jobs']=p['panels']['exposed174']['jobs'][:4]
    p['panels']['prospective24']['exact_jobs']=p['panels']['prospective24']['jobs'][:1]
    done={r['job_id'] for r in replay78};missing=[j for j in p['panels']['exposed174']['jobs'] if j['id'] not in done];assert len(missing)==96
    p['panels']['missing96']=dict(jobs=missing,exact_jobs=missing[:4],baseline_rows=[baselines[j['id']] for j in missing])
    del p['panels']['old403']
    p['existing_replay78_ids']=sorted(done)
    def bound(j):
        raw=1368*((j['case']['step_cap']+99)//100)+4488
        return raw+raw//4096+raw//16384+65536
    p['job_file_bounds']={j['id']:bound(j) for v in p['panels'].values() for j in v['jobs']+v['exact_jobs']}
    schedule=C.schedule(p);raw=sum(sum(bound(j) for j in p['panels'][x['panel']]['jobs']+p['panels'][x['panel']]['exact_jobs']) for x in schedule if x['kind']=='evaluate')
    structural=raw+48*2**20
    assert structural<p['max_bytes'],('Storage not admitted',structural,p['max_bytes'])
    outside=C.outside_bytes();assert outside+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    assert shutil.disk_usage(C.ROOT).free>40*2**30
    for model in p['reference_models'].values():
        guard();assert C.sha(source(model['path']))==model['sha256']
        q=A.frozen(p,model['path']);assert q.phash()==model['policy_hash'];del q
    # Complete positive payload and a corruption rejection, with the new session schema.
    fixture=compact1[0];a=RN.Base.C.E.N.S.arrays(fixture['path']);a=dict(a,recovery_first=np.asarray(0,np.int64),source_prefix_actions=np.zeros_like(a['actions']))
    fr=dict(fixture,array_hashes={k:A.digest(v) for k,v in a.items()})
    RN.inspect(p,a,fr);bad=dict(a);bad['rewards']=a['rewards'].copy();bad['rewards'][0]+=.001
    try:RN.inspect(p,bad,fr)
    except AssertionError:pass
    else:raise AssertionError('Corrupt reward accepted')
    # One real worker loads both immutable architectures; cancel occurs before native.
    folder=C.OUT/'worker_preflight';folder.mkdir();wp=dict(p,out=str(folder),native_stop_epoch=deadline,max_physics=1000)
    ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);left,right=ctx.Pipe();child=ctx.Process(target=RN.worker,args=(right,0,wp,counts));child.start();right.close();management=2
    try:
        assert left.poll(30);assert left.recv()['state']=='READY' and os.sched_getaffinity(child.pid)=={8}
        for model in p['reference_models'].values():
            left.send(dict(model=model['path'],job=p['panels']['exposed174']['jobs'][0],seed=None,query=False,cancel_probe=True));management+=1
            assert left.poll(30);assert left.recv()['state']=='CANCEL_PASS' and sum(counts)==0
        left.send(None);child.join(10);assert child.exitcode==0
    finally:
        if child.is_alive():child.terminate();child.join(5)
        left.close()
    test=C.OUT/'helper_preflight';test.mkdir();(C.DOC/'helper_preflight').mkdir()
    C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(test/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t743-helper-test','--collect','--wait','--pipe','--property=Type=exec','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight']
    result=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert result.returncode==0,result.stderr
    budget=dict(state='COMPLETE_STATIC_BUDGET',own_bytes=p['max_bytes'],structural_bytes=structural,raw_upper=raw,
        outside_bytes=outside,margin_bytes=p['margin_bytes'],admission_bytes=p['admission_bytes'],hard_bytes=10*2**30,
        formal_physics=sum(x['max_physics'] for x in schedule),formal_commands=sum(x['max_commands'] for x in schedule),preflight_management=management,
        new_science_seconds=9000,new_audit_seconds=3000,preparation_reserved_seconds=900,finalization_seconds=180,
        worst_wall_seconds=900+sum(x['main_seconds']+x['audit_seconds']+60 for x in schedule)+180,
        closed_form_Actor_each=1,Adam=0,Value=0,RL=0,original_campaign_frozen=True)
    evidence['input_files']=sorted(inputs)
    C.save(C.DOC/'REFERENCE_EVIDENCE.json',evidence);C.save(C.DOC/'BUDGET_PROPOSAL.json',budget)
    C.save(C.OUT/'prepared.json',p)
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',full_positive_payload=True,corrupt_payload_rejected=True,real_worker_both_models_zero_native=True,
        helper_cgroup=True,management_commands=management,new_Actor=0,new_optimizer=0,new_gradients=0,new_native=0,
        real_candidate_construction='AFTER_NEW_WINDOW_AUTHORIZATION_AND_REGISTRATION',elapsed_seconds=time.time()-started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    print('T743_PIPELINE_PREFLIGHT_PASS',json.dumps(budget),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        name='PREPARATION_FAILURE_002.json' if (C.DOC/'PREPARATION_FAILURE.json').exists() else 'PREPARATION_FAILURE.json'
        C.save(C.DOC/name,dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True,new_optimizer=0))
        raise
