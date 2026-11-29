"""One bounded new-mechanism preparation. Does not reopen T762."""
import copy
import json
import math
import os
import subprocess
import sys
import time
import t764_common as C

def plan():
    C.guard(True, True)
    auth = C.read(C.DOC / 'AUTHORIZATION.json')
    old = C.read(C.ROOT / 'stage/experiments/t761_shared_native_transfer/protocol.json')
    jobs = []
    prototype = old['jobs'][0]
    for panel, offsets in [('train', [.053]), ('test', [-.11, .11])]:
        for sector in [0, 2, 4, 6]:
            angle = sector*math.pi/4
            goal = [6.8*math.cos(angle+math.pi/2), 6.8*math.sin(angle+math.pi/2)]
            for offset in offsets:
                job = copy.deepcopy(prototype)
                for k in ['heldout_contract', 'panel']:
                    job.pop(k, None)
                start = [6.8*math.cos(angle)-offset*math.sin(angle),
                         6.8*math.sin(angle)+offset*math.cos(angle)]
                yaw = math.atan2(goal[1]-start[1], goal[0]-start[0])
                job.update(id=f'T764_{panel}_sector{sector}_offset{offset}',
                           source_reset_id=f'T764_{panel}_sector{sector}_offset{offset}',
                           fullfield_start_pose=[*start, yaw], fullfield_goal_xy=goal,
                           start_sector=sector, layout_id='nominal', mode='deterministic')
                job['case']['step_cap'] = 64112
                job['case']['distance_m'] = math.dist(start, goal)
                jobs.append(dict(panel=panel, job=job))
    p = dict(id=auth['id'], base_model=old['models']['normal'],
             absolute_learning_stop=auth['absolute_learning_stop'],
             absolute_native_stop=auth['absolute_native_stop'],
             absolute_all_stop=auth['absolute_all_stop'], max_physics=2100000,
             max_commands=40, max_bytes=auth['reserved']['max_bytes'], gamma_native=old['gamma_native'],
             noise_rho=math.exp(-.2),noise_correlation_seconds=1.,
             rounds=8, epochs=4, raw_sigma=[.15,.15],
             training_jobs=[j['job'] for j in jobs if j['panel']=='train'],
             test_jobs=[j['job'] for j in jobs if j['panel']=='test'],
             round_job_indices=[[0,1],[2,3]]*4,
             round_seeds=[[2026112876300+2*k,2026112876301+2*k] for k in range(8)],
             selection='final fixed eighth-round checkpoint only',
             objective='original native discounted reward and completed Monte Carlo returns; no occupancy bonus',
             endpoint='safe native GOAL; contact,boundary,timeout,losses reported separately',
             transfer_scope='Previously exposed T763 eight-case development panel, no independent heldout/generalization claim',
             promotion='strictly more safe test GOALs than zero-head normal, no increased contacts and no lost baseline safe test; no automatic deployment',
             storage={'record_max':400000,'record_count':25,'checkpoints':1771000,
                      'one_worker_failure':860000,'two_native_workspaces':65536,
                      'metadata_logs_fixture':262144},
             native_full_history_scope='compact decision observations/raw commands/locations/rewards/poses/end flags plus per-hold integration digests; full payload compared only for the two actual exact repeats; no claim of full physical-array archival',
             input_template=str(C.ROOT/'stage/experiments/t761_shared_native_transfer/protocol.json'))
    assert sum(p['storage'][k] for k in ['checkpoints','one_worker_failure','two_native_workspaces','metadata_logs_fixture'])+p['storage']['record_count']*p['storage']['record_max'] < p['max_bytes']
    C.save(C.HERE/'prepared.json', p)
    C.save(C.DOC/'PLAN.json', p)
    return p

def fixture():
    started=time.time();C.guard(True,True)
    assert C.read(C.DOC/'SAVED_FEATURE_DIAGNOSIS.json')['state']=='PASS'
    p=C.runtime(C.read(C.HERE/'prepared.json'))
    import t764_actor as A
    import t764_native as N
    import multiprocessing as mp
    torch,np,digest=A.torch,A.np,A.digest
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    objects=[A.make(p) for _ in range(3)]
    # Synthetic likelihood/optimizer contract, not navigation or recovery evidence.
    gen=torch.Generator().manual_seed(2026112876399)
    f=torch.randn((9,184),generator=gen,dtype=torch.float64)*.1
    b=torch.zeros((9,2),dtype=torch.float64)
    raw=torch.tensor([[.9, -.8],[1.2,.2],[-1.3,.1],[.1,.4],[.3,-.2],[.1,.1],[-.3,.6],[.4,-.2],[.9,-.4]],dtype=torch.float64)
    ret=torch.linspace(-.8,.9,9,dtype=torch.float64)
    pack=dict(f=f,base=b,raw=raw,old=A.logp(b,raw),ret=ret,adv=ret)
    traces=[]
    for role,obj in zip(['live','shadow','independent'],objects):
        def event(stage,round_index,epoch):
            C.guard(True)
            with (C.OUT/'fit_calls.jsonl').open('a') as file:
                file.write(json.dumps(dict(role=role,phase='preparation',stage=stage,round=round_index,epoch_index=epoch,time=time.time()))+'\n')
        traces.append(A.update(obj,[pack],event,-1,epochs=2))
    assert traces[0]==traces[1]==traces[2]
    assert digest(A.state(objects[0]))==digest(A.state(objects[1]))==digest(A.state(objects[2]))
    fixture_model=A.export(objects[0],p,C.OUT/'fixture_joint.pt.gz',2)
    C.save(C.OUT/'fixture_fit_receipt.json',dict(traces=traces[0],model=fixture_model,
        actual_roles=['live','shadow','independent'],Actor_each=2,Value_each=2))
    fresh=A.make(p)
    model=A.export(fresh,p,C.OUT/'initial.pt.gz',0)
    q=A.frozen(p,model['path']);q.sample=True;q.rng=A.CorrelatedGenerator(np.random.default_rng(763))
    h=None;states=np.zeros((5,120),np.float32);aa=[];ll=[];rr=[]
    with torch.no_grad():
        for x in states:
            command,loc,h,_=q.step(torch.tensor(x[None]),h)
            aa.append(command[0].numpy());ll.append(loc[0].numpy());rr.append(q.tape[-1]['raw_actions'])
    arrays={'states':states,'actions':np.array(aa),'locations':np.array(ll),'raw_actions':np.array(rr)}
    A.features(q,arrays)
    assert np.array_equal(np.clip(arrays['raw_actions'],-1,1).astype(np.float32),arrays['actions'])
    expected=A.correlated_draws(763,len(states))
    assert np.array_equal(arrays['raw_actions'],arrays['locations']+.15*expected)
    tensor_loc=torch.tensor(arrays['locations']);tensor_raw=torch.tensor(arrays['raw_actions'])
    conditional=A.logp(tensor_loc,tensor_raw).numpy()
    assert np.max(np.abs(conditional-np.asarray([z['logp'] for z in q.tape])))<1e-12
    # Independent NumPy conditional-density arithmetic and a finite-difference
    # test exercise the previous-mean contribution, not only current means.
    error=arrays['raw_actions']-arrays['locations'];innov=error.copy()
    innov[1:]-=A.RHO*error[:-1]
    scale=np.full((len(innov),1),.15*math.sqrt(1-A.RHO**2));scale[0]=.15
    analytic=(-.5*(innov/scale)**2-np.log(scale)-.5*math.log(2*math.pi)).sum(-1)
    assert np.max(np.abs(analytic-conditional))<1e-12
    probe=tensor_loc.clone().requires_grad_(True)
    derivative=torch.autograd.grad(A.logp(probe,tensor_raw).sum(),probe)[0][0,0].item()
    eps=1e-6;plus=tensor_loc.clone();minus=tensor_loc.clone();plus[0,0]+=eps;minus[0,0]-=eps
    numeric=((A.logp(plus,tensor_raw).sum()-A.logp(minus,tensor_raw).sum())/(2*eps)).item()
    assert abs(derivative-numeric)<1e-6

    ctx=mp.get_context('spawn');counts=ctx.RawArray('q',2);abort=ctx.Event();a,bpipe=ctx.Pipe()
    wp=dict(p,worker_folder='worker_preflight',native_stop_epoch=C.read(C.DOC/'AUTHORIZATION.json')['preparation_stop'])
    child=ctx.Process(target=N.worker,args=(bpipe,wp,counts,abort));child.start();bpipe.close()
    try:
        assert a.poll(120);ready=a.recv();assert ready['state']=='READY',ready
        a.send(dict(job=p['training_jobs'][0],seed=None,model=model['path'],cancel_probe=True))
        assert a.poll(60);result=a.recv();assert result['state']=='CANCEL_PASS',result
        assert sum(counts)==0
    finally:
        try:a.send(None)
        except (BrokenPipeError,EOFError):pass
        child.join(15)
        if child.is_alive():child.terminate();child.join(5)
        a.close()
    assert not child.is_alive() and child.exitcode==0
    workspace=C.used(C.OUT/'worker_preflight')
    assert workspace<=32768,('Native workspace bound',workspace)
    C.guard(True,True)
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',epoch=time.time(),seconds=time.time()-started,
        conditional_AR_likelihood_and_cross_time_gradient=True,synthetic_Actor_each=2,synthetic_Value_each=2,actual_native=0,actual_worker_cancellation=True,
        actor_recurrent_feature_and_raw_clip_contract=True,live_shadow_independent_exact=True,
        native_workspace_bytes=workspace,worker_pid=child.pid,worker_exited=True,initial=model))

if __name__=='__main__':
    if sys.argv[1]=='plan':plan()
    elif sys.argv[1]=='fixture':
        try:fixture()
        except BaseException:
            import traceback
            C.save(C.DOC/'PREPARATION_ERROR.json',dict(state='PREPARATION_FAILED',error=traceback.format_exc(),epoch=time.time(),no_native_launch=True))
            raise
