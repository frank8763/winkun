"""Bounded saved-history diagnosis; no actor forward, gradient, fit or native."""
from pathlib import Path
import ast,fcntl,gzip,hashlib,importlib.util,io,json,os,shutil,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'stage/runs/t745_unexecuted_analysis'
DOC=ROOT/'stage/docs/day_20261127/t745/continuation'

def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    tmp=Path(str(p)+'.writing');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def used(folder):
    total=0
    for base,dirs,files in os.walk(folder):
        for name in files:
            try:total+=(Path(base)/name).stat().st_size
            except FileNotFoundError:pass
    return total
def outside_bytes():return sum(used(x) if x.is_dir() else x.stat().st_size for x in (ROOT/'stage/runs').iterdir() if x!=OUT)
def cases(folder):return [json.loads(x) for x in gzip.decompress((Path(folder)/'cases.jsonl.gz').read_bytes()).decode().splitlines() if not json.loads(x).get('exact')]
def safe(row):
    applies='fullfield_start_pose' in row['request']['job']
    return bool(row['complete'] and row['success'] and not row['collision'] and (not applies or not row.get('field_boundary',False)))

def main():
    p=read(OUT/'protocol.json');assert not (OUT/'STARTED.json').exists()
    started=time.time();save(OUT/'STARTED.json',dict(pid=os.getpid(),epoch=started))
    spec=importlib.util.spec_from_file_location('t745_history_exit_guard',ROOT/'stage/experiments/t744_frozen_layout_transfer/run.py')
    C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C);C.stopped()
    origin=ROOT/'stage/runs/t745_saved_support_coverage'
    failure=read(origin/'ERROR.json');assert not Path('/proc',str(failure['pid'])).exists()
    st=subprocess.check_output(['systemctl','--user','show','stage-t745-saved-support.service','-p','MainPID','-p','ActiveState'],text=True)
    assert 'MainPID=0' in st and 'ActiveState=failed' in st
    assert read(ROOT/'stage/docs/day_20261127/t744/FINALIZER_DONE.json')['all_actual_science_driver_helper_workers_exited']
    fin=read(ROOT/'stage/docs/day_20261127/t744/FINALIZER_STARTED.json');assert not Path('/proc',str(fin['pid'])).exists()
    lock=(ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    outside=outside_bytes()
    assert outside+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    assert shutil.disk_usage(ROOT).free>40*2**30
    # Historical scientific imports re-pin to CPU14; restore actual CPU15.
    C.M.N.N.G._real_affinity(0,{15})
    assert os.sched_getaffinity(0)=={15}
    def guard(full=False):
        assert time.time()<p['absolute_all_stop']-5,'Original bounded diagnosis deadline'
        assert used(OUT)<p['max_bytes'] and shutil.disk_usage(ROOT).free>40*2**30
        C.M.resource_wait(p['absolute_all_stop']-5)
        for path,h,size,mtime in p['inputs']:
            stat=Path(path).stat();assert (stat.st_size,stat.st_mtime_ns)==(size,mtime),path
            if full:assert sha(path)==h,path
        if full:assert outside_bytes()==outside,'Other Stage run changed during diagnosis'
    guard(True)
    import torch
    import numpy as np
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    def forbidden(*args,**kwargs):raise AssertionError('No gradients/optimizer/model forward in saved-history diagnosis')
    torch.autograd.grad=forbidden;torch.Tensor.backward=forbidden;torch.optim.Adam.step=forbidden
    def checkpoint(path):return torch.load(io.BytesIO(gzip.decompress(Path(path).read_bytes())),map_location='cpu',weights_only=False)['joint_state']['actor']
    old=checkpoint(p['compact_model']['path']);new=checkpoint(p['candidate_model']['path'])
    assert set(old)==set(new)
    assert all(torch.equal(old[k],new[k]) for k in old if k not in ['projected_radii','projected_weights'])
    assert sum(v.numel()*v.element_size() for v in old.values())==sum(v.numel()*v.element_size() for v in new.values())==2779660
    matrix=old['projection'];centers=old['projected_centers'];assert centers.shape==(1737,8)
    def project(features):
        return torch.stack([torch.stack([(row*matrix[:,j]).sum() for j in range(8)]) for row in features])
    def basis(z,state):return torch.relu(1-((z[:,None]-centers[None,:])**2).sum(-1)/state['projected_radii'].double().square()).square()
    # Reduction/basis contracts using synthetic inputs, including a corruption.
    synthetic=torch.arange(3*184,dtype=torch.float64).reshape(3,184)/997
    zp=project(synthetic);assert torch.equal(zp,torch.cat([project(row[None]) for row in synthetic]))
    npz=np.stack([np.stack([(row.numpy()*matrix[:,j].numpy()).sum() for j in range(8)]) for row in synthetic])
    assert np.allclose(npz,zp.numpy(),rtol=1e-13,atol=1e-12)
    fixture=centers[:7];bp=basis(fixture,old);assert torch.equal(bp[torch.arange(7),torch.arange(7)],torch.ones(7,dtype=torch.float64))
    assert not basis(fixture+1e8,old).any()
    model_changes=dict(radii_changed=int((old['projected_radii']!=new['projected_radii']).sum()),weights_changed=int((old['projected_weights']!=new['projected_weights']).any(-1).sum()))
    panels={
        'exposed174':(read(ROOT/'stage/docs/day_20261127/t743/REFERENCE_EVIDENCE.json')['compact174_rows'],cases(ROOT/'stage/runs/t743_coupled_support/candidate_new174')),
        'changed_layout72':(read(ROOT/'stage/docs/day_20261127/t744/REFERENCE_EVIDENCE.json')['references']['compact']['rows'],cases(ROOT/'stage/runs/t744_frozen_layout_transfer/candidate_layout72'))}
    output=[];projection_crosschecks=0
    def activation(a):
        nonlocal projection_crosschecks
        states=torch.tensor(a['states'],dtype=torch.float64)
        # h_after[t] equals saved h_before[t+1], with saved final carry appended.
        # This reuse relies on completed immutable payload/owncarry audits.
        after=np.concatenate([a['hidden_before'][1:],a['last_hidden_after'][None]],axis=0)
        assert after.shape==(len(states),64) and a['hidden_before'].shape==after.shape
        assert not a['hidden_before'][0].any() and not a['stochastic'].any() and not a['ownership'].any()
        assert np.array_equal(a['states'][1:,117:119],a['actions'][:-1])
        normalized=((states-old['mean'])/old['scale']).clamp(-10,10)
        f=torch.cat([torch.tensor(after,dtype=torch.float64),normalized],-1)
        count=len(f);old_active=new_active=expanded=0;delta_active=0;normsum=normsq=delta_max=0.;first=None
        old_normsum=new_normsum=0.;minimum_ratio=float('inf');crosscheck=None
        for off in range(0,count,32):
            z=project(f[off:off+32]);aa=basis(z,old);bb=basis(z,new)
            ao=(aa!=0).any(-1);bo=(bb!=0).any(-1)
            # Match the deployed row-wise matvec reduction, not GEMM.
            wa=torch.stack([row@old['projected_weights'] for row in aa])
            wb=torch.stack([row@new['projected_weights'] for row in bb])
            delta=(wb-wa).norm(dim=-1);changed=delta>1e-12
            old_active+=int(ao.sum());new_active+=int(bo.sum());expanded+=int((bo&~ao).sum());delta_active+=int(changed.sum())
            normsum+=float(delta.sum());normsq+=float(delta.square().sum());delta_max=max(delta_max,float(delta.max()))
            old_normsum+=float(wa.norm(dim=-1).sum());new_normsum+=float(wb.norm(dim=-1).sum())
            if first is None and changed.any():first=off+int(changed.nonzero()[0,0])
            distance=((z[:,None]-centers[None,:])**2).sum(-1)
            minimum_ratio=min(minimum_ratio,float((distance.sqrt()/new['projected_radii'].double()).min()))
            if off==0:
                # Independent NumPy distance/basis support count for a real row.
                q=z[0].numpy();d=np.square(q-centers.numpy()).sum(-1)
                phi=np.maximum(1-d/new['projected_radii'].double().numpy()**2,0)**2
                assert np.array_equal(phi!=0,bb[0].numpy()!=0)
                assert np.allclose(phi,bb[0].numpy(),rtol=1e-12,atol=1e-13)
                projection_crosschecks+=1
        return dict(decisions=count,compact_active=old_active,candidate_active=new_active,newly_active=expanded,
            correction_changed_gt1e12=delta_active,correction_delta_mean_norm=normsum/count,correction_delta_rms=(normsq/count)**.5,
            correction_delta_max_norm=delta_max,first_correction_change=first,
            first_correction_change_native=int(a['native_counts'][:first].sum()) if first is not None else None,
            compact_correction_mean_norm=old_normsum/count,candidate_correction_mean_norm=new_normsum/count,min_distance_over_candidate_radius=minimum_ratio)
    compared=['states','actions','native_counts','poses','next_poses','rewards','environment_rewards','hidden_before','last_hidden_after','locations','initial_native_integration','final_native_integration']
    for panel,(baseline,candidate) in panels.items():
        ba={r['job_id']:r for r in baseline};ca={r['job_id']:r for r in candidate}
        assert set(ba)==set(ca) and len(ba)==(174 if panel=='exposed174' else 72)
        for i,jid in enumerate(ba):
            guard();b,c=ba[jid],ca[jid]
            assert b['policy_hash']==p['compact_model']['policy_hash'] and c['policy_hash']==p['candidate_model']['policy_hash']
            with np.load(b['path'],allow_pickle=False) as src:ab={k:src[k] for k in src.files}
            with np.load(c['path'],allow_pickle=False) as src:ac={k:src[k] for k in src.files}
            for k in ['states','poses','history_poses','history_goals','history_times']:assert np.array_equal(ab[k][0],ac[k][0]),(panel,jid,k)
            for k in ['initial_native_integration','task_goal_xy','scene_sha256']:assert np.array_equal(ab[k],ac[k]),(panel,jid,k)
            same={k:np.array_equal(ab[k],ac[k]) for k in compared}
            # Pair actual observed arrays at the same cumulative native start time.
            tb=np.r_[0,np.cumsum(ab['native_counts'])[:-1]];tc=np.r_[0,np.cumsum(ac['native_counts'])[:-1]]
            times,ib,ic=np.intersect1d(tb,tc,return_indices=True)
            assert len(times)>0 and times[0]==0
            action_diff=(ab['actions'][ib].view(np.uint32)!=ac['actions'][ic].view(np.uint32)).any(-1)
            mu_norm=np.linalg.norm(ab['locations'][ib]-ac['locations'][ic],axis=-1)
            xy=np.linalg.norm(ab['poses'][ib,:2]-ac['poses'][ic,:2],axis=-1)
            ii=np.flatnonzero(action_diff)
            entry=dict(panel=panel,id=jid,compact_safe=safe(b),candidate_safe=safe(c),compact_collision=bool(b['collision']),candidate_collision=bool(c['collision']),
                all_compared_arrays_exact=all(same.values()),array_equality=same,
                common_native_decision_times=len(times),actual_different_commands=int(action_diff.sum()),
                first_actual_command_change_native=int(times[ii[0]]) if len(ii) else None,
                maximum_aligned_mean_difference=float(mu_norm.max()),maximum_aligned_XY_difference=float(xy.max()),
                compact_history=activation(ab),candidate_history=activation(ac),
                compact_raw_SHA=b['sha256'],candidate_raw_SHA=c['sha256'])
            output.append(entry)
            save(OUT/'status.json',dict(state='ACTIVE_SAVED_ARRAY_ANALYSIS',completed=len(output),total=246,panel=panel,epoch=time.time()))
        print(panel,'complete',len(ba),flush=True)
    summaries={}
    for panel in panels:
        rows=[r for r in output if r['panel']==panel]
        group={label:[r for r in rows if test(r)] for label,test in {
            'all':lambda r:True,'gained':lambda r:r['candidate_safe'] and not r['compact_safe'],
            'lost':lambda r:r['compact_safe'] and not r['candidate_safe'],
            'unchanged_failure':lambda r:not r['candidate_safe'] and not r['compact_safe']}.items()}
        summaries[panel]={}
        for name,rr in group.items():
            summary=dict(tasks=len(rr),actual_trajectory_arrays_exact=sum(r['all_compared_arrays_exact'] for r in rr),
                tasks_actual_command_changed=sum(r['actual_different_commands']>0 for r in rr),
                tasks_correction_changed_compact_history=sum(r['compact_history']['correction_changed_gt1e12']>0 for r in rr),
                tasks_no_candidate_basis_compact_history=sum(r['compact_history']['candidate_active']==0 for r in rr),
                tasks_candidate_basis_active_compact_history=sum(r['compact_history']['candidate_active']>0 for r in rr),
                mean_min_distance_over_radius=float(np.mean([r['compact_history']['min_distance_over_candidate_radius'] for r in rr])) if rr else None,
                total_candidate_active_decisions=sum(r['compact_history']['candidate_active'] for r in rr),
                total_decisions=sum(r['compact_history']['decisions'] for r in rr),
                maximum_XY_difference=max([r['maximum_aligned_XY_difference'] for r in rr],default=0.))
            summaries[panel][name]=summary
    guard(True);result=dict(state='COMPLETE_SAVED_HISTORY_DIAGNOSIS',summaries=summaries,model_changes=model_changes,rows=output,
        no_full_actor_forward=True,stored_carry_reuse_from_passed_audits=True,projected_readout_evaluations=492,
        numpy_real_row_crosschecks=projection_crosschecks,gradients=0,Actor=0,Value=0,optimizer=0,native=0,
        elapsed_seconds=time.time()-started,scope='Actual saved-history activation and trajectory comparison; no new causal intervention or reachability proof')
    save(OUT/'RESULTS.json',result);save(OUT/'AUDIT.json',dict(state='PASS',input_SHA_mismatches=0,common_frozen_tensors_exact=True,
        actual_initial_scene_goal_match=True,canonical_rowwise_projection=True,numpy_basis_real_rows=projection_crosschecks,
        no_carry_recomputation=True,limitations='Carry validity reused from original full audits; support presence does not establish useful correction'))
    elapsed=time.time()-started;assert elapsed<600
    save(OUT/'LEDGER.json',dict(state='COMPLETE',actual_seconds=elapsed,reserved_science_seconds=600,Actor=0,Value=0,optimizer=0,native=0,transport=0,old_caps_unchanged=True))
    lines=['# T745 saved-history support coverage diagnosis','',
        'Frozen models and all246 paired complete saved histories only; no new Actor/Value/gradient/native. After-carry is reconstructed by shifting saved hidden_before and appending saved last_hidden_after, relying on original complete payload audits. Full actor/GRU is not rerun. Projection uses original184-element reductions and original kernel with row-wise matvec arithmetic.', '',
        '| panel/group | tasks | identical saved trajectories | actual action changed | correction changed on compact history | no candidate support |',
        '|---|---:|---:|---:|---:|---:|']
    for panel,groups in summaries.items():
        for name,s in groups.items():lines.append(f"| {panel}/{name} | {s['tasks']} | {s['actual_trajectory_arrays_exact']} | {s['tasks_actual_command_changed']} | {s['tasks_correction_changed_compact_history']} | {s['tasks_no_candidate_basis_compact_history']} |")
    lines+=['','These are descriptive diagnostics at observed histories. Zero support means the new local readout has no response at those saved queries, not that a planner-free policy cannot learn those tasks. Active support with changed commands and unchanged failures points to correction usefulness rather than support presence alone; neither finding validates a larger radius or supplies a recovery teacher. No radius/seed/source search is launched. All original raw/errors/model/results remain.', '',
        'T558 already used saved-support diagnostics on an older nonrecurrent representation; this study applies that existing diagnosis to current frozen recurrent owncarry/8D support and the complete174+72 evidence, without claiming a new method.']
    (DOC/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    save(OUT/'SEALED.json',dict(state='COMPLETE',pid=os.getpid(),epoch=time.time(),new_native=0,new_Actor=0))
    print(json.dumps(dict(state=result['state'],summaries=summaries,elapsed_seconds=elapsed)),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        save(OUT/'ERROR.json',dict(state='FAILED',error=traceback.format_exc(),pid=os.getpid(),epoch=time.time(),originals_preserved=True))
        raise
