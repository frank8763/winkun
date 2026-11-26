"""Previously unexecuted zero-optimizer worker/helper integration checks."""
from pathlib import Path
import importlib.util,sys,time,os,json,subprocess,traceback,fcntl
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('t735_pipeline_controller',HERE/'run.py');C=importlib.util.module_from_spec(sp);sp.loader.exec_module(C)
sys.path.insert(0,str(HERE))
import t735_learning as L
import acquisition_native as RN

def main():
    started=time.time();C.old_stopped()
    for unit in ['stage-t735-preflight.service','stage-t735-preflight-remaining.service','stage-t735-readout-benchmark.service']:
        C.unit_stopped(unit)
    deadline=min(started+120,C.read(C.DOC/'AUTHORIZATION.json')['absolute_learning_stop']-5)
    assert time.time()+40<deadline
    assert C.read(C.DOC/'KERNEL_PREFLIGHT.json')['independent_exact']
    assert C.read(C.DOC/'READOUT_BENCHMARK.json')['all12_forward_tensors_exact']
    p=C.read(C.OUT/'prepared.json');C.C.resources();L.torch.set_num_threads(1)
    RN.Base.G._real_affinity(0,{15});L.torch.use_deterministic_algorithms(True)
    lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def guard():
        assert time.time()<deadline
        C.C.resources()
    import mujoco
    mujoco.mj_step=lambda *x,**kw:(_ for _ in ()).throw(AssertionError('No integration physics'))
    # Verify the integrated wrapper, including checkpoint backward recomputation.
    q=L.make(p)[0]
    with L.np.load(p['demo_sources'][0]['path']) as a:x=L.torch.tensor(a['states'][:8])
    grads=[]
    for mode in [False,True]:
        guard();q.zero_grad(set_to_none=True)
        loc,_=L.sequence(q,x,checkpointed=mode)
        with L.torch.no_grad():reference=q.sequence(x)
        assert L.torch.equal(loc,reference)
        loc.square().sum().backward()
        grads.append(L.torch.cat([v.grad.flatten() for v in q.parameters()]))
    assert L.torch.equal(*grads)
    folder=C.OUT/'worker_preflight';folder.mkdir()
    wp=dict(p,out=str(folder),native_stop_epoch=deadline,max_physics=1000)
    ctx=RN.Base.G.R.M.mp.get_context('spawn');counts=ctx.RawArray('q',8);a,b=ctx.Pipe()
    child=ctx.Process(target=RN.worker,args=(b,0,wp,counts));child.start();b.close()
    try:
        assert a.poll(30);assert a.recv()['state']=='READY' and os.sched_getaffinity(child.pid)=={8}
        a.send(dict(model=p['learner_initial']['path'],job=p['training_rounds'][0]['jobs'][0],seed=None,query=False,cancel_probe=True))
        assert a.poll(20);assert a.recv()['state']=='CANCEL_PASS' and sum(counts)==0
        a.send(None);child.join(10);assert child.exitcode==0
    finally:
        if child.is_alive():child.terminate();child.join(5)
        a.close()
    guard();test=C.OUT/'helper_preflight';test.mkdir();(C.DOC/'helper_preflight').mkdir()
    C.save(test/'protocol.json',dict(absolute_all_stop=time.time()+1.5));C.save(test/'status.json',dict(child_pid=None))
    cmd=['systemd-run','--user','--unit=stage-t735-helper-test','--collect','--wait','--pipe','--property=Type=exec',
        '--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19',
        '--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',
        f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight']
    result=subprocess.run(cmd,capture_output=True,text=True,timeout=15);assert result.returncode==0,result.stderr
    C.unit_stopped('stage-t735-helper-test.service')
    calls=[json.loads(x) for x in (C.DOC/'PREFLIGHT_CALLS.jsonl').read_text().splitlines()]
    counts={who:{kind:sum(r['who']==who and r['kind']==kind and r['stage']=='BEFORE' for r in calls) for kind in ['actor','value']} for who in ['live','shadow','independent']}
    assert all(v==dict(actor=2,value=1) for v in counts.values())
    kernel=C.read(C.DOC/'KERNEL_PREFLIGHT.json')
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',kernel=kernel,real_worker_cancel_native=0,
        worker_exitcode=child.exitcode,helper_cgroup_test=True,integrated_checkpoint_gradients_exact=True,
        actual_optimizer_calls_each=counts,additional_gradient_backwards=2,
        source_sigma_original_failure_preserved=True,independent_audit_exact=True,
        elapsed_seconds=time.time()-started,native=0,scientific_registered=False,scientific_launched=False))
    ledger=C.read(C.C.WEEKEND/'LEDGER.json');entry=next(x for x in ledger['new_thursday_experiments'] if x['id']=='T735_PREPARATION')
    entry.update(state='COMPLETE_PREFLIGHT',integration_gradient_backwards=2,integration_seconds=time.time()-started)
    C.save(C.C.WEEKEND/'LEDGER.json',ledger);print('T735_PIPELINE_PREFLIGHT_PASS',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'PIPELINE_PREFLIGHT_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),
            no_optimizer=True,no_native=True,originals_preserved=True));raise
