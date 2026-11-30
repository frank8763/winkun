"""Fixed24 exposed-development native pilot; no fit and no adaptive successor."""
import argparse, fcntl, io, json, multiprocessing as mp, os, subprocess, time, traceback
from pathlib import Path
import t769_common as C
import t769_native as N


def runtime(mode):
    a=C.read(C.DOC/'AUTHORIZATION.json')
    p=C.read(C.ROOT/'stage/runs/t703_projected_local/protocol.json')
    for k in ['_input_manifest','inputs','input_stats']:p.pop(k,None)
    p.update(a);p['out']=str(C.OUT)
    p['native_stop_epoch']=a['preparation_stop'] if mode=='preflight' else a['absolute_native_stop']
    p['worker_group']='workers_preflight' if mode=='preflight' else 'workers_main'
    return p


class Pool:
    def __init__(self,p,mode):
        self.p,self.mode=p,mode;self.workers=[];self.pipes=[];self.commands=0
        ctx=mp.get_context('spawn');self.counts=ctx.RawArray('q',3);self.abort=ctx.Event()
        try:
            for i in range(2):
                parent,child=ctx.Pipe();proc=ctx.Process(target=N.worker,args=(child,i,p,self.counts,self.abort));proc.start();child.close()
                self.workers.append(proc);self.pipes.append(parent);self.commands+=1
            ready=[self.receive(i) for i in range(2)]
            assert all(x['state']=='READY' for x in ready)
            identity=[dict(pid=x.pid,startticks=Path('/proc',str(x.pid),'stat').read_text().split()[21],cpu=sorted(os.sched_getaffinity(x.pid))) for x in self.workers]
            assert [x['cpu'] for x in identity]==[[8],[9]]
            C.save(C.OUT/(mode+'_worker_identity.json'),dict(parent=os.getpid(),workers=identity,ready=ready))
        except BaseException:self.close();raise
    def receive(self,i):
        while not self.pipes[i].poll(.2):
            C.guard(self.mode)
            assert self.workers[i].is_alive(),('Worker exited',i,self.workers[i].exitcode)
        value=self.pipes[i].recv()
        if isinstance(value,dict) and value.get('state')=='FAILED':raise RuntimeError(value)
        return value
    def request(self,requests):
        assert 1<=len(requests)<=2
        assert sum(self.counts)+sum(r['job']['case']['step_cap'] for r in requests)<=self.p['max_physics']
        for i,r in enumerate(requests):self.pipes[i].send(r);self.commands+=1
        return [self.receive(i) for i in range(len(requests))]
    def close(self):
        for pipe in self.pipes:
            try:pipe.send(None);self.commands+=1
            except (OSError,EOFError,BrokenPipeError):pass
        for proc in self.workers:
            proc.join(5)
            if proc.is_alive():self.abort.set();proc.terminate();proc.join(5)
            if proc.is_alive():proc.kill();proc.join()
        for pipe in self.pipes:pipe.close()


def safe(row):
    job=row.get('job',row.get('request',{}).get('job',{}))
    boundary=row.get('boundary',row.get('field_boundary',False))
    return bool(row['complete'] and row['success'] and not row['collision'] and
                ('fullfield_start_pose' not in job or not boundary))


def preflight():
    started=time.monotonic();p=runtime('preflight');C.guard('preflight',full=True)
    N.torch.set_num_threads(1);os.sched_setaffinity(0,{15})
    # Real loaders, same frozen tensors/body and exact input normalization.
    for model in [p['candidate'],p['reference']]:
        assert C.sha(model['path'])==model['sha256']
        q=N.A.frozen(p,model['path']);assert q.phash()==model['policy_hash']
    # Worst-case record geometry is structural, not inferred from observed files.
    fixture={k:N.np.zeros((642,120) if k=='states' else (642,32) if k=='hold_sha256' else (642,3) if k=='poses' else (642,3) if k=='end_flags' else (642,2) if k in ['actions','raw_actions','locations'] else (642,),dtype=N.np.float32 if k in ['states','actions'] else N.np.uint8 if k=='hold_sha256' else N.np.bool_ if k=='end_flags' else N.np.int64 if k=='native_counts' else N.np.float64) for k in N.FIELDS}
    b=io.BytesIO();N.np.savez(b,**fixture);assert b.tell()+16384<p['record_bytes']
    pool=Pool(p,'preflight')
    try:
        result=pool.request([dict(job=p['anchors'][0],model=p['reference'],cancel_probe=True),dict(job=p['anchors'][1],model=p['candidate'],cancel_probe=True)])
        assert all(x['state']=='CANCEL_PASS' and x['physics']==0 for x in result) and sum(pool.counts)==0
    finally:pool.close()
    assert all(not proc.is_alive() and proc.exitcode==0 for proc in pool.workers)
    C.guard('preflight',full=True)
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',seconds=time.monotonic()-started,actual_native_cancellation=2,native=0,backward=0,optimizer=0,real_model_loaders_exact=True,synthetic_compact_record_upper_with_extra_bytes=b.tell()+16384,all_workers_exited=True,commands=pool.commands))


def main():
    started=time.monotonic();p=runtime('main');C.guard('main',full=True)
    assert C.read(C.DOC/'PREFLIGHT.json')['state']=='PASS'
    assert not (C.OUT/'MAIN_STARTED.json').exists()
    C.save(C.OUT/'MAIN_STARTED.json',dict(pid=os.getpid(),epoch=time.time()))
    lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pool=None;records=[];error=None
    try:
        pool=Pool(p,'main')
        def requests(jobs,model,role,references=None):
            for offset in range(0,len(jobs),2):
                C.guard('main');batch=jobs[offset:offset+2]
                rr=[dict(job=j,model=model,baseline_reference=p['baseline_rows'][j['id']] if role=='anchor' else None) for j in batch]
                values=pool.request(rr)
                for data,row in values:
                    contract=p['initial_contracts'][row['job_id']]
                    assert row['initial_packet_sha256']==contract['packet_hash'] and row['initial_native_sha256']==contract['native_hash'] and row['scene_sha256']==contract['scene']
                    b=io.BytesIO();N.np.savez(b,**data);blob=b.getvalue();assert len(blob)<=p['record_bytes']
                    path=C.OUT/f'record_{len(records):03d}_{role}.npz'
                    with path.open('xb') as f:f.write(blob)
                    row.update(role=role,path=str(path),sha256=C.sha(path),bytes=len(blob))
                    if role=='exact':
                        prior=references[row['job_id']];assert row['array_digest']==prior['array_digest'] and row['full_payload_digest']==prior['full_payload_digest']
                        row['exact_reference_path']=prior['path'];row['full_RAM_payload_exact']=True
                    records.append(row)
                    with (C.OUT/'records.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                    print(json.dumps(dict(completed=len(records),role=role,job=row['job_id'],safe=safe(row),collision=row['collision'],physics=sum(pool.counts))),flush=True)
        requests(p['anchors'],p['reference'],'anchor')
        assert all(row.get('baseline_full_payload_exact') for row in records)
        requests(p['jobs'],p['candidate'],'candidate')
        by={r['job_id']:r for r in records if r['role']=='candidate'}
        requests([p['jobs'][0]],p['candidate'],'exact',by)
        assert len(records)==27
        ids={k for k,v in by.items() if safe(v)};old={k for k,v in p['baseline_rows'].items() if safe(v)}
        collisions=[k for k,v in by.items() if v['collision']];oldcoll=[k for k,v in p['baseline_rows'].items() if v['collision']]
        summary=dict(state='COMPLETE',candidate_safe=len(ids),reference_safe=len(old),candidate_collisions=len(collisions),reference_collisions=len(oldcoll),
                     safe_delta=len(ids)-len(old),gained=sorted(ids-old),lost=sorted(old-ids),candidate_safe_ids=sorted(ids),
                     candidate_collision_ids=collisions,reference_collision_ids=oldcoll,progress_gate=len(ids)>len(old) and len(collisions)<=len(oldcoll),
                     panel_exposed_development=True,physics=sum(pool.counts),records=len(records),new_optimizer=0,new_gradient=0,
                     old403_source7_eligibility='Reused same-checkpoint T768 finite owncarry exact gate, not fresh native403',elapsed_seconds=time.monotonic()-started)
    except BaseException:
        error=traceback.format_exc();summary=dict(state='FAILED_NO_RETRY',error=error,completed_records=len(records),physics=sum(pool.counts) if pool else 0,elapsed_seconds=time.monotonic()-started)
    finally:
        if pool:pool.close()
        summary['main_commands_including_worker_start_stop']=pool.commands if pool else 0
        summary['all_workers_exited']=pool is None or all(not x.is_alive() for x in pool.workers)
        C.save(C.OUT/'summary.json',summary);fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    C.guard('main',full=True)
    if error:raise RuntimeError(error)


def audit():
    start=time.monotonic();p=runtime('audit');C.guard('audit',full=True)
    C.exited([p['units']['main']]);s=C.read(C.OUT/'summary.json')
    assert s['state']=='COMPLETE' and s['all_workers_exited']
    identity=C.read(C.OUT/'main_worker_identity.json');assert all(not Path('/proc',str(x['pid'])).exists() for x in identity['workers'])
    rows=[json.loads(x) for x in (C.OUT/'records.jsonl').read_text().splitlines()]
    assert len(rows)==27 and sum(r['physics'] for r in rows)==s['physics']<=p['max_physics']
    for row in rows:
        C.guard('audit');assert C.sha(row['path'])==row['sha256']
        with N.np.load(row['path'],allow_pickle=False) as saved:data={k:saved[k] for k in saved.files}
        N.inspect(p,data,row)
        if row['role']=='anchor':assert row['baseline_full_payload_exact']
        if row['role']=='exact':
            prior=next(r for r in rows if r['path']==row['exact_reference_path'])
            assert row['array_digest']==prior['array_digest'] and row['full_payload_digest']==prior['full_payload_digest'] and row['full_RAM_payload_exact']
    by={r['job_id']:r for r in rows if r['role']=='candidate'};assert set(by)=={j['id'] for j in p['jobs']}
    ids={k for k,v in by.items() if safe(v)};old={k for k,v in p['baseline_rows'].items() if safe(v)}
    assert sorted(ids-old)==s['gained'] and sorted(old-ids)==s['lost'] and len(ids)==s['candidate_safe']
    assert sum(r['collision'] for r in by.values())==s['candidate_collisions']
    assert s['progress_gate']==(len(ids)>len(old) and s['candidate_collisions']<=s['reference_collisions'])
    assert s['main_commands_including_worker_start_stop']+C.read(C.DOC/'PREFLIGHT.json')['commands']<=p['max_commands']
    C.guard('audit',full=True)
    C.save(C.DOC/'AUDIT.json',dict(state='PASS',records=27,physics=s['physics'],saved_causal_records_replayed=True,two_baseline_full_payload_anchors_exact=True,one_candidate_full_RAM_payload_exact=True,complete_physical_arrays_archived=False,independent_results_recomputed=True,native=0,gradient=0,optimizer=0,seconds=time.monotonic()-start))


if __name__=='__main__':
    os.sched_setaffinity(0,{15});N.torch.set_num_threads(1);N.torch.use_deterministic_algorithms(True)
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['preflight','main','audit']);arg=parser.parse_args()
    try:{'preflight':preflight,'main':main,'audit':audit}[arg.mode]()
    except BaseException:
        path=C.DOC/(arg.mode+'_FAILURE.json')
        if not path.exists():C.save(path,dict(state='FAILED_NO_RETRY',epoch=time.time(),error=traceback.format_exc()))
        raise
