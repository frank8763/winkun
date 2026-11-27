"""Zero-fit preflight for the one behavior-signature projection intervention."""
from pathlib import Path
import importlib.util,sys,json,gzip,time,copy,os,subprocess,traceback,shutil
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('t746_prepare_controller',HERE/'run.py');C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
import acquisition_native as RN
import projection as Projection
A,torch,np=C.A,C.A.torch,C.A.np

def cases(folder):return [json.loads(x) for x in gzip.decompress((Path(folder)/'cases.jsonl.gz').read_bytes()).decode().splitlines() if not json.loads(x).get('exact')]

def main():
    start=time.time();deadline=start+540;C.old_stopped();C.unit_stopped(C.UNIT);assert not C.OUT.exists();C.OUT.mkdir()
    RN.Base.G._real_affinity(0,{15});torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    import mujoco
    def forbidden(*a,**kw):raise AssertionError('Zero-fit preparation forbids gradients/optimizer/native')
    mujoco.mj_step=forbidden;torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;torch.optim.Adam.step=forbidden
    C.save(C.DOC/'SYNTHETIC_PROJECTION_CONTRACT.json',Projection.synthetic_contract())
    p=C.read(C.ROOT/'stage/runs/t743_coupled_support/protocol.json');p.update(C.read(p['_study_data']['path']))
    for key in ['inputs','input_stats','_input_manifest','_study_data','schedule']:p.pop(key,None)
    p['panels']={k:v for k,v in p['panels'].items() if k in ['old410','exposed174','prospective24']}
    layout=C.read(C.ROOT/'stage/runs/t744_frozen_layout_transfer/protocol.json');layout.update(C.read(layout['_study_data']['path']))
    p['panels']['layout72']=copy.deepcopy(layout['panels']['layout72']);p['layout_rules']=layout['layout_rules']
    p.update(id='T746_BEHAVIOR_SIGNATURE_PROJECTION',new_learning_window_authorized=False,
        absolute_learning_stop=0,absolute_native_stop=deadline,absolute_all_stop=deadline,
        max_bytes=448*2**20,child_bytes=256*2**20,admission_bytes=int(9.95*2**30),margin_bytes=128*2**20,
        proposed_admission_not_yet_authorized=True,new_science_seconds=9000,new_audit_seconds=3000)
    p['support_reference']=C.read(C.ROOT/'stage/runs/t743_coupled_support/fit/summary.json')['model']
    assert C.read(C.ROOT/'stage/runs/t743_coupled_support/fit/audit.json')['state']=='PASS'
    files=set();refs={}
    def source(path):files.add(str(Path(path)));return Path(path)
    def guard():assert time.time()<deadline;C.C.resources()
    for panel,rel in [('old410','t743_coupled_support/candidate_old410'),('exposed174','t743_coupled_support/candidate_new174'),('prospective24','t743_coupled_support/candidate_other24'),('layout72','t744_frozen_layout_transfer/candidate_layout72')]:
        folder=C.ROOT/'stage/runs'/rel;s=C.read(source(folder/'summary.json'));a=C.read(source(folder/'audit.json'))
        assert s['state']=='COMPLETE' and a['state']=='PASS' and s['model']==p['support_reference']
        source(folder/'cases.jsonl.gz');rr=cases(folder);assert len(rr)==len(p['panels'][panel]['jobs'])
        assert {r['job_id'] for r in rr}=={j['id'] for j in p['panels'][panel]['jobs']}
        for row in rr:
            guard();assert C.sha(source(row['path']))==row['sha256']
        refs[panel]=dict(rows=rr,summary=s)
        p['panels'][panel]['baseline_rows']=rr
    e=C.read(source(C.ROOT/'stage/docs/day_20261127/t743/VERIFIED_RESULTS_CORRECTION.json'))
    source(C.ROOT/'stage/docs/day_20261127/t744/PAIRED_RESULTS.json');source(C.ROOT/'stage/docs/day_20261127/t745/FINAL_DIAGNOSIS.json')
    model=p['support_reference'];assert C.sha(source(model['path']))==model['sha256'];q=A.frozen(p,model['path']);assert q.phash()==model['policy_hash'];del q
    # Check all published feature/group lengths without reading or fitting new projection.
    manifest=C.read(source(C.ROOT/'stage/runs/t699_matched_value/DATA_MANIFEST.json'))
    assert manifest['old_decisions']==81956 and manifest['new_decisions']==1737
    assert [row['old'] for row in manifest['records']]==[True]*403+[False]*7
    management=0
    for panel in ['exposed174','layout72']:
        row=refs[panel]['rows'][0];a=RN.Base.C.E.N.S.arrays(row['path'])
        if 'recovery_first' not in a:a=dict(a,recovery_first=np.asarray(0,np.int64),source_prefix_actions=np.zeros_like(a['actions']))
        fixture=dict(row,array_hashes={k:A.digest(v) for k,v in a.items()});RN.inspect(p,a,fixture)
        bad=dict(a);bad['rewards']=a['rewards'].copy();bad['rewards'][0]+=.001
        try:RN.inspect(p,bad,fixture)
        except AssertionError:pass
        else:raise AssertionError('Corrupt payload accepted')
        folder=C.OUT/('worker_preflight_'+panel);folder.mkdir();wp=dict(p,panel=panel,out=str(folder),native_stop_epoch=deadline,max_physics=1000)
        ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);left,right=ctx.Pipe();child=ctx.Process(target=RN.worker,args=(right,0,wp,counts));child.start();right.close();management+=3
        try:
            assert left.poll(30);assert left.recv()['state']=='READY' and os.sched_getaffinity(child.pid)=={8}
            left.send(dict(model=model['path'],job=p['panels'][panel]['jobs'][0],seed=None,query=False,cancel_probe=True))
            assert left.poll(30);assert left.recv()['state']=='CANCEL_PASS' and sum(counts)==0
            left.send(None);child.join(10);assert child.exitcode==0
        finally:
            if child.is_alive():child.terminate();child.join(5)
            left.close()
    test=C.OUT/'helper_preflight';test.mkdir();(C.DOC/'helper_preflight').mkdir()
    C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(test/'status.json',dict(child_pid=None))
    args=['systemd-run','--user','--unit=stage-t746-helper-test','--collect','--wait','--pipe','--property=CPUAffinity=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight']
    completed=subprocess.run(args,capture_output=True,text=True,timeout=15);assert completed.returncode==0,completed.stderr
    def bound(j):
        raw=1368*((j['case']['step_cap']+99)//100)+4488
        return raw+raw//4096+raw//16384+65536
    p['job_file_bounds']={j['id']:bound(j) for v in p['panels'].values() for j in v['jobs']}
    raw=sum(bound(j) for v in p['panels'].values() for j in v['jobs']+v['exact_jobs']);structural=raw+48*2**20
    assert structural<p['max_bytes'];outside=C.outside_bytes();assert outside+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    schedule=C.schedule(p);physics=sum(x['max_physics'] for x in schedule);commands=sum(x['max_commands'] for x in schedule)+management
    assert physics==26910437 and commands==782
    budget=dict(state='PROPOSED_NEW_CAP_NOT_YET_AUTHORIZED',own_bytes=p['max_bytes'],raw_upper=raw,structural_upper=structural,outside_bytes=outside,
        proposed_admission=p['admission_bytes'],hard_bytes=10*2**30,margin_bytes=p['margin_bytes'],science_seconds=9000,audit_seconds=3000,
        physics=physics,commands=commands,formal_closed_form_Actor_each=2,Adam=0,Value=0,RL=0,
        prepare_reserved_seconds=900,worst_seconds=900+sum(x['main_seconds']+x['audit_seconds']+60 for x in schedule)+180)
    C.save(C.DOC/'REFERENCE_EVIDENCE.json',dict(references=refs,earlier_compact_replay_summary=e['arms'],input_files=sorted(files)))
    C.save(C.DOC/'BUDGET_PROPOSAL.json',budget);C.save(C.OUT/'prepared.json',p)
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',synthetic_projection_repeat_degenerate_and_translation=True,complete_reference_panels=True,
        ordinary_and_changed_scene_worker_loader=True,full_payload_positive=True,corruption_rejected=True,helper_cgroup=True,
        real_projection_fit='NOT_EXECUTED_PENDING_AUTHORIZATION',management_commands=management,new_Actor=0,new_Value=0,new_optimizer=0,new_native=0,elapsed_seconds=time.time()-start))
    print('T746_ZERO_FIT_PREFLIGHT_PASS',json.dumps(budget),flush=True)
if __name__=='__main__':
    try:main()
    except BaseException:C.save(C.DOC/'PREPARATION_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True,new_native=0,new_optimizer=0));raise
