"""Runs only after full T722 postflight has exited; no formal training or native."""
from pathlib import Path
import sys,importlib.util,copy,io,gzip,json,time,os,subprocess,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('T723_prepare_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
_ls=importlib.util.spec_from_file_location('t723_function_learning',HERE/'learning.py');L=importlib.util.module_from_spec(_ls);_ls.loader.exec_module(L)
import acquisition_native as RN

def main():
    start=time.time();C.old_stopped();C.unit_stopped(C.UNIT);assert C.read(C.ROOT/'stage/docs/day_20261125/t722/PAIRED_RESULTS.json')['complete_all_panels'];assert C.read(C.ROOT/'stage/runs/t722_mc_interpolation/FINAL_REPORT.json')['state']=='COMPLETE';if_unused=C.OUT.exists()
    if if_unused:
        recovery=C.read(C.DOC/'ENGINEERING_RECOVERY.json');assert recovery['zero_previous_native_optimizer'] and recovery['original_failure_preserved'];assert time.time()<recovery['absolute_preparation_stop'];assert sorted(str(f.relative_to(C.OUT)) for f in C.OUT.rglob('*'))==['fit'];assert not (C.DOC/'PREFLIGHT_CALLS.jsonl').exists()
    else:C.OUT.mkdir();(C.OUT/'fit').mkdir()
    RN.Base.G._real_affinity(0,{15});L.torch.set_num_threads(1);L.torch.use_deterministic_algorithms(True)
    p=C.read(C.ROOT/'stage/runs/t722_mc_interpolation/protocol.json');ref=p['_study_data'];assert C.sha(ref['path'])==ref['sha256'];p.update(C.read(ref['path']));p.update(C.read(C.DOC/'AUTHORIZATION.json'));p.pop('fixed_interpolation',None);p.update(new_learning=True,new_optimizer='ActorAdam',new_Actor_Adam_each=17,initial_model=p['candidate_model'],max_bytes=1536*2**20,child_bytes=640*2**20,global_bytes=10*2**30,admission_bytes=8*2**30,fit_main_seconds=2400,fit_audit_seconds=1200)
    assert C.used(C.ROOT/'stage/runs')+p['max_bytes']+128*2**20<8*2**30
    def guard():assert time.time()<min(start+1150,p['absolute_learning_stop']-3600,C.read(C.DOC/'ENGINEERING_RECOVERY.json')['absolute_preparation_stop'] if (C.DOC/'ENGINEERING_RECOVERY.json').exists() else start+1150);C.M.resource_wait(p['absolute_all_stop'])
    import mujoco
    mujoco.mj_step=lambda *a,**k:(_ for _ in ()).throw(AssertionError('No preparation physics'))
    b0=p['learner_initial'];mc=C.read(C.ROOT/'stage/runs/t721_credit_assignment/mc1_train2/summary.json')['model'];models=[b0,mc,p['initial_model']]
    for m in models:assert C.sha(m['path'])==m['sha256']
    q0=C.A.frozen(p,b0['path']);qm=C.A.frozen(p,mc['path']);qi=C.A.frozen(p,p['initial_model']['path']);assert L.B.fixed(q0)==L.B.fixed(qm)==L.B.fixed(qi)
    # Original403 full-history features are already independently audited inT699.
    datafile=C.ROOT/'stage/runs/t699_matched_value/DATA.pt.gz';original=L.torch.load(io.BytesIO(gzip.decompress(datafile.read_bytes())),map_location='cpu',weights_only=False);assert C.read(C.ROOT/'stage/runs/t699_matched_value/fit/audit.json')['state']=='PASS'
    select=original['groups']<403;oldx=original['x'][select].clone();groups=original['groups'][select];assert len(oldx)==81956;X=[oldx];Y=[];W=[];SIDE=[L.torch.zeros(len(oldx),dtype=L.torch.uint8)];manifest=[]
    def targets(head,x):
        parts=[]
        with L.torch.no_grad():
            for off in range(0,len(x),1024):guard();parts.append(head(x[off:off+1024]).detach())
        return L.torch.cat(parts)
    Y.append(targets(q0.replay_head,oldx));lengths=L.torch.tensor([r['length'] for r in original['records'][:403]],dtype=L.torch.float64);W.append(.8/(2*403*lengths[groups]));assert len(lengths)==403
    # Fixed all288 actualMC fresh histories, including alloutcomes. No selection.
    paths=[]
    for segment in range(3):
        folder=C.ROOT/f'stage/runs/t721_credit_assignment/mc1_train{segment}';assert C.read(folder/'audit.json')['state']=='PASS';rows=[json.loads(v) for v in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()];by={r['path']:r for r in rows}
        for rec in C.read(folder/'summary.json')['rounds']:
            for file in rec['training_paths']:paths.append(by[file])
    assert len(paths)==288 and len({r['path'] for r in paths})==288
    for row in paths:
        guard();assert not row.get('exact') and row['job_id'] in p['training_ids'] and C.sha(row['path'])==row['sha256'];arr=RN.Base.C.E.N.S.arrays(row['path']);k=int(arr['recovery_first']);assert k<len(arr['states']) and not arr['ownership'][k:].any()
        features=L.B.features(qm,arr)['f'][k:].detach();X.append(features);Y.append(targets(qm.replay_head,features));W.append(L.torch.full((len(features),),.2/(2*288*len(features)),dtype=L.torch.float64));SIDE.append(L.torch.ones(len(features),dtype=L.torch.uint8));manifest.append(dict(path=row['path'],sha256=row['sha256'],job_id=row['job_id'],first=k,decisions=len(features),success=row['success'],collision=row['collision']))
    data=dict(x=L.torch.cat(X),y=L.torch.cat(Y),weight=L.torch.cat(W),side=L.torch.cat(SIDE));assert abs(float(data['weight'][data['side']==0].sum())-.4)<1e-12 and abs(float(data['weight'][data['side']==1].sum())-.1)<1e-12
    # One discarded synthetic step eachrole; no repeats and not trajectory data.
    synthetic=dict(x=data['x'][:24].clone(),y=data['y'][:24].clone(),weight=L.torch.full((24,),.5/24,dtype=L.torch.float64),side=L.torch.zeros(24,dtype=L.torch.uint8));synthetic['y']+=.01
    results=[];states=[]
    for who in ['live','shadow','independent']:
        ob=L.make(p)
        def emit(stage,k):
            with (C.DOC/'PREFLIGHT_CALLS.jsonl').open('a') as f:f.write(json.dumps(dict(who=who,stage=stage,k=k))+'\n')
        results.append(L.fit(ob,synthetic,guard,emit,steps=1));states.append(L.digest(L.state(ob)))
    assert results[0]==results[1]==results[2] and states[0]==states[1]==states[2]
    # Realworkerloader cancelled beforefirstnative; corruptpayload mustreject.
    fixture=paths[0];aa=RN.Base.C.E.N.S.arrays(fixture['path']);RN.inspect(p,aa,fixture);bad=copy.deepcopy(aa);bad['actions'][0,0]=L.np.float32(.123456)
    try:RN.inspect(p,bad,fixture)
    except AssertionError:pass
    else:raise AssertionError('Corrupt payload accepted')
    folder=C.OUT/'worker_preflight';folder.mkdir();wp=dict(p,out=str(folder),native_stop_epoch=time.time()+90,max_physics=1000);ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);a,b=ctx.Pipe();child=ctx.Process(target=RN.worker,args=(b,0,wp,counts));child.start();b.close()
    try:
        assert a.poll(40);ready=a.recv();assert ready['state']=='READY' and os.sched_getaffinity(child.pid)=={8};a.send(dict(model=p['initial_model']['path'],job=p['panels']['old403']['jobs'][0],seed=None,query=False,cancel_probe=True));assert a.poll(20);reply=a.recv();assert reply['state']=='CANCEL_PASS' and sum(counts)==0;a.send(None);child.join(10);assert child.exitcode==0
    finally:
        if child.is_alive():child.terminate();child.join(5)
        a.close()
    test=C.OUT/'helper_preflight';test.mkdir();(C.DOC/'helper_preflight').mkdir();C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(test/'status.json',dict(child_pid=None));cmd=['systemd-run','--user','--unit=stage-t723-helper-test','--collect','--wait','--pipe','--property=Type=exec','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight'];vv=subprocess.run(cmd,capture_output=True,text=True);assert vv.returncode==0,vv.stderr
    buffer=io.BytesIO();L.torch.save(data,buffer);assert len(buffer.getvalue())<512*2**20;blob=gzip.compress(buffer.getvalue(),mtime=0);assert len(blob)<512*2**20;(C.OUT/'DATA.pt.gz').write_bytes(blob)
    p.update(fit_data_sha256=C.sha(C.OUT/'DATA.pt.gz'),fit_data_hash=L.digest(data),replay_manifest=manifest,raw_old_feature_data=dict(path=str(datafile),sha256=C.sha(datafile)),MC_model=mc)
    for key in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(key,None)
    C.save(C.OUT/'prepared.json',p);C.save(C.DOC/'DATA_MANIFEST.json',dict(old_trajectories=403,old_decisions=81956,MC_trajectories=288,MC_suffix_decisions=sum(r['decisions'] for r in manifest),all_MC_outcomes_used=True,rows=manifest,data_hash=p['fit_data_hash'],data_sha256=p['fit_data_sha256'],raw_old_feature_data=p['raw_old_feature_data']))
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',zero_native=True,discarded_Actor_Adam_each=1,live_shadow_independent_state_exact=True,full_data_and_models_SHA=True,common_body=True,MC_owncarry_recomputed=True,old403_audited_features_reused=True,real_worker_cancel=True,real_helper=True,corrupt_payload_red=True,full_data_bytes=len(blob),elapsed_seconds=time.time()-start))
    print('T723_PREPARATION_PASS',len(data['x']),flush=True)
if __name__=='__main__':
    try:main()
    except BaseException:C.save(C.DOC/('PREPARATION_RECOVERY_FAILURE.json' if (C.DOC/'PREPARATION_FAILURE.json').exists() else 'PREPARATION_FAILURE.json'),dict(error=traceback.format_exc(),raw_preserved=True,no_retry=True));raise
