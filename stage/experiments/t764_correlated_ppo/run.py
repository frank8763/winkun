"""One offline bounded PPO study, then independent optimizer and evidence replay."""
import fcntl
import io
import json
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import time
import traceback
import t764_common as C

def event(role):
    def write(stage, round_index, epoch):
        C.guard()
        with (C.OUT/'fit_calls.jsonl').open('a') as file:
            file.write(json.dumps(dict(role=role,phase='formal',stage=stage,round=round_index,
                                      epoch_index=epoch,time=time.time()))+'\n')
    return write

def safe(row):
    return bool(row['success'] and not row['collision'] and not row['boundary'])

def learn():
    import t764_actor as A
    import t764_native as N
    torch,np,digest=A.torch,A.np,A.digest
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    os.sched_setaffinity(0,{15})
    p=C.runtime(C.read(C.HERE/'protocol.json'))
    C.guard(full=True)
    lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ctx=mp.get_context('spawn');counts=ctx.RawArray('q',2);abort=ctx.Event();pipe,b=ctx.Pipe()
    child=ctx.Process(target=N.worker,args=(b,p,counts,abort));child.start();b.close()
    C.save(C.OUT/'worker_identity.json',dict(pid=child.pid,epoch=time.time()))
    rows=[];rounds=[];error=None;live=shadow=None;started=time.time()
    def receive(timeout=300):
        begin=time.time()
        while not pipe.poll(.1):
            C.guard()
            assert child.is_alive() and time.time()-begin<timeout,'Worker exit/stall'
        value=pipe.recv()
        if isinstance(value,dict) and value.get('state')=='FAILED':
            raise RuntimeError(value['error'])
        return value
    def request(job, model, seed=None, exact_of=None):
        C.guard()
        assert len(rows)<25 and sum(counts)+64112<=p['max_physics']
        pipe.send(dict(job=job,model=model['path'],seed=seed))
        arrays,row=receive()
        row.update(model_ref=model,exact_of=exact_of)
        path=C.OUT/f'episode_{len(rows):03d}.npz'
        b=io.BytesIO();np.savez(b,**arrays)
        if b.tell()>p['storage']['record_max']:
            assert b.tell()<=430000
            with (C.OUT/'parent_failure_record.npz').open('xb') as file:file.write(b.getvalue())
            raise AssertionError(('Structural record bound',b.tell()))
        with path.open('xb') as file:file.write(b.getvalue())
        row.update(path=str(path),sha256=C.sha(path),record_bytes=b.tell())
        rows.append(row);C.save(C.OUT/'rows.json',rows)
        if exact_of is not None:
            before=rows[exact_of]
            with np.load(before['path'],allow_pickle=False) as z:
                assert set(z.files)==set(arrays)
                assert all(z[k].dtype==arrays[k].dtype and z[k].shape==arrays[k].shape and
                           z[k].tobytes()==arrays[k].tobytes() for k in arrays)
            assert row['full_payload_digest']==before['full_payload_digest']
        C.save(C.OUT/'progress.json',dict(state='ACTIVE',episodes=len(rows),rounds=len(rounds),
            physics=int(sum(counts)),Actor_each=sum(x['Actor_each'] for x in rounds),epoch=time.time()))
        return arrays,row
    try:
        assert receive(120)['state']=='READY'
        initial=C.read(C.DOC/'PREFLIGHT.json')['initial']
        baseline=C.read(C.ROOT/'stage/runs/t763_native_ppo_acquisition/rows.json')[:8]
        previous=C.read(C.ROOT/'stage/runs/t763_native_ppo_acquisition/rows.json')[25:33]
        for job,row in zip(p['test_jobs'],baseline):
            assert job['fullfield_start_pose']==row['task']['fullfield_start_pose']
            assert job['fullfield_goal_xy']==row['task']['fullfield_goal_xy']
        live=A.make(p);shadow=A.make(p);current=initial
        for k,indices in enumerate(p['round_job_indices']):
            C.guard(full=True)
            assert digest(A.state(live))==digest(A.state(shadow))
            values=[request(p['training_jobs'][i],current,seed)
                    for i,seed in zip(indices,p['round_seeds'][k])]
            packs=[A.pack(live,a) for a,_ in values]
            if not any(float(x['adv'].abs().max())>1e-12 for x in packs):
                raise AssertionError('NO_SIGNAL; no repeat/parameter rescue')
            first=A.update(live,packs,event('live'),k)
            second=A.update(shadow,packs,event('shadow'),k)
            assert first==second and digest(A.state(live))==digest(A.state(shadow))
            before=current
            current=A.export(live,p,C.OUT/f'model_{k+1:02d}.pt.gz',4*(k+1))
            rounds.append(dict(round=k,before=before,after=current,
                rows=[len(rows)-2,len(rows)-1],trace=first,Actor_each=4,Value_each=4))
            C.save(C.OUT/'rounds.json',rounds)
        candidate=[]
        for job in p['test_jobs']:
            _,row=request(job,current);candidate.append(len(rows)-1)
        request(p['test_jobs'][0],current,exact_of=candidate[0])
        old=baseline;new=[rows[i] for i in candidate]
        gained=[b['job_id'] for a,b in zip(old,new) if not safe(a) and safe(b)]
        lost=[a['job_id'] for a,b in zip(old,new) if safe(a) and not safe(b)]
        paired=dict(normal_safe=sum(map(safe,old)),candidate_safe=sum(map(safe,new)),
            normal_collision=sum(x['collision'] for x in old),candidate_collision=sum(x['collision'] for x in new),
            normal_boundary=sum(x['boundary'] for x in old),candidate_boundary=sum(x['boundary'] for x in new),
            normal_timeout=sum(x['timeout'] for x in old),candidate_timeout=sum(x['timeout'] for x in new),
            gain=gained,lost=lost,normal_rows='T763 prior baseline rows0..7, reused verified receipt',candidate_rows=candidate,
            T763_previous_safe=sum(map(safe,previous)),T763_previous_collision=sum(x['collision'] for x in previous),
            gain_vs_T763=[b['job_id'] for a,b in zip(previous,new) if not safe(a) and safe(b)],
            lost_vs_T763=[a['job_id'] for a,b in zip(previous,new) if safe(a) and not safe(b)],
            development_progress_gate=bool(sum(map(safe,new))>=3 and sum(x['collision'] for x in new)<=4 and
                not any(safe(a) and not safe(b) for a,b in zip(previous,new))),
            exposed_development_panel=True,new_heldout_measured=False,
            local_gate=bool(len(gained)>len(lost) and not lost and sum(x['collision'] for x in new)<=sum(x['collision'] for x in old)),
            old403_measured=False,broad_map_generalization_measured=False,automatic_promotion=False)
        C.save(C.DOC/'PAIRED_RESULTS.json',paired)
    except BaseException:
        error=traceback.format_exc();abort.set()
        C.save(C.OUT/'failure.json',dict(error=error,epoch=time.time(),no_restart=True))
        # Preserve actual noncommitted optimizer states; exact states may share a file.
        saved={x['after']['joint_hash']:x['after'] for x in rounds}
        failed={}
        for role,obj in [('live',live),('shadow',shadow)]:
            if obj is None:continue
            h=digest(A.state(obj))
            if h not in saved:saved[h]=A.export(obj,p,C.OUT/f'failed_{role}.pt.gz',sum(x['Actor_each'] for x in rounds))
            failed[role]=saved[h]
        C.save(C.OUT/'ACTUAL_FAILURE_STATES.json',failed)
    finally:
        try:pipe.send(None)
        except (BrokenPipeError,EOFError,OSError):pass
        child.join(15)
        if child.is_alive():child.terminate();child.join(5)
        if child.is_alive():child.kill();child.join(3)
        pipe.close()
        C.save(C.OUT/'summary.json',dict(state='FAILED' if error else 'COMPLETE',pid=os.getpid(),
            worker_pid=child.pid,worker_exited=not child.is_alive(),error=error,physics=int(sum(counts)),
            commands=len(rows)+4,completed_records=len(rows),completed_rounds=len(rounds),
            Actor_each=sum(x['Actor_each'] for x in rounds),Value_each=sum(x['Value_each'] for x in rounds),
            seconds=time.time()-started))
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    assert error is None,error

def audit():
    import t764_actor as A
    import t764_native as N
    torch,np,digest=A.torch,A.np,A.digest
    os.sched_setaffinity(0,{15});torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    p=C.runtime(C.read(C.HERE/'protocol.json'));C.guard(full=True)
    sm=C.read(C.OUT/'summary.json')
    assert sm['state']=='COMPLETE' and sm['worker_exited']
    # Compare process identity rather than killing or trusting historical PID constants.
    for pid in [sm['pid'],sm['worker_pid']]:
        proc=C.Path('/proc',str(pid))
        if proc.exists():assert 'stage-t764.service' not in (proc/'cgroup').read_text()
    rows=C.read(C.OUT/'rows.json');rounds=C.read(C.OUT/'rounds.json')
    assert len(rows)==25 and len(rounds)==8
    for row in rows:
        C.guard()
        assert C.sha(row['path'])==row['sha256'] and C.sha(row['model_ref']['path'])==row['model_ref']['sha256']
        with np.load(row['path'],allow_pickle=False) as z:a={k:z[k] for k in z.files}
        N.inspect(p,a,row,row['model_ref']['path'])
    obj=A.make(p)
    for item in rounds:
        assert obj[0].phash()==item['before']['policy_hash']
        packs=[]
        for i in item['rows']:
            with np.load(rows[i]['path'],allow_pickle=False) as z:a={k:z[k] for k in z.files}
            packs.append(A.pack(obj,a))
        trace=A.update(obj,packs,event('independent'),item['round'])
        assert trace==item['trace'] and digest(A.state(obj))==item['after']['joint_hash']
        assert digest(A.state(obj))==A.checkpoint(item['after']['path'])['joint_hash']
    assert sm['physics']==sum(x['physics'] for x in rows)<=2100000
    assert sm['Actor_each']==sm['Value_each']==32
    C.guard(full=True)
    C.save(C.DOC/'AUDIT.json',dict(state='PASS',epoch=time.time(),records=25,
        compact_raw_sha_and_likelihood_rewards_verified=True,actual_exact_repeats=1,
        formal_Actor_each=32,formal_Value_each=32,preparation_Actor_each=2,preparation_Value_each=2,
        all_three_roles_optimizer_gradient_state_exact=True,new_native=0,
        no_full_native_physical_arrays_claim=True))

def helper():
    os.sched_setaffinity(0,{15})
    while not (C.OUT/'HELPER_STOP').exists():
        status=C.read(C.OUT/'status.json') if (C.OUT/'status.json').exists() else {}
        clear=True
        try:C.resources()
        except AssertionError as error:
            if not isinstance(error.args[0],tuple) or not str(error.args[0][0]).startswith('Phase physical CPU overlap'):raise
            clear=False
        pid=status.get('child_pid')
        if pid:
            try:
                proc=C.Path('/proc',str(pid))
                assert '/stage-t764.service' in (proc/'cgroup').read_text()
                assert (proc/'stat').read_text().split()[21]==status['start_ticks']
                assert os.getpgid(pid)==pid
                os.killpg(pid,signal.SIGCONT if clear else signal.SIGSTOP)
            except (FileNotFoundError,ProcessLookupError):pass
        time.sleep(.5)

def driver():
    os.sched_setaffinity(0,{15});C.guard(full=True)
    assert not (C.OUT/'DRIVER_STARTED.json').exists()
    C.save(C.OUT/'DRIVER_STARTED.json',dict(pid=os.getpid(),epoch=time.time()))
    h=subprocess.Popen(['/usr/bin/python3',str(C.HERE/'run.py'),'helper'])
    entries=[];error=None
    try:
        for mode,seconds in [('learn',6000),('audit',1500)]:
            C.guard(full=True);started=time.time()
            log=(C.OUT/(mode+'.log')).open('xb')
            child=subprocess.Popen([str(C.ROOT/'run_stage.sh'),str(C.HERE/'run.py'),mode],
                stdout=log,stderr=log,start_new_session=True)
            ticks=C.Path('/proc',str(child.pid),'stat').read_text().split()[21]
            C.save(C.OUT/'status.json',dict(state='ACTIVE',mode=mode,child_pid=child.pid,
                start_ticks=ticks,action_stop=started+seconds,epoch=started))
            try:
                child.wait(timeout=seconds)
                assert child.returncode==0,(mode,child.returncode)
            finally:
                if child.poll() is None:
                    for sig in [signal.SIGCONT,signal.SIGTERM]:
                        try:os.killpg(child.pid,sig)
                        except ProcessLookupError:pass
                    try:child.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                log.close()
                entries.append(dict(mode=mode,pid=child.pid,returncode=child.returncode,seconds=time.time()-started))
                C.save(C.OUT/'execution_ledger.json',dict(children=entries,preparation_upper_once=1800,
                    science_seconds_upper=1800+sum(x['seconds'] for x in entries if x['mode']=='learn'),
                    audit_seconds=sum(x['seconds'] for x in entries if x['mode']=='audit')))
        assert C.read(C.DOC/'AUDIT.json')['state']=='PASS'
    except BaseException:
        error=traceback.format_exc();C.save(C.DOC/'DRIVER_FAILURE.json',dict(error=error,epoch=time.time(),no_restart=True))
    finally:
        (C.OUT/'HELPER_STOP').write_text('stop\n');h.wait(timeout=15)
        C.save(C.OUT/'SEALED.json',dict(state='FAILED' if error else 'COMPLETE',epoch=time.time(),
            driver_pid=os.getpid(),scientific_pids=[x['pid'] for x in entries],helper_pid=h.pid,
            helper_stopped=h.poll() is not None,error=error))
    assert error is None,error

if __name__=='__main__':
    {'learn':learn,'audit':audit,'helper':helper,'driver':driver}[sys.argv[1]]()
