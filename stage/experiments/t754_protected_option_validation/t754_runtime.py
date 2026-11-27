"""Seven real workers, bounded prospective records, and independent replay."""
from pathlib import Path
import copy, fcntl, gzip, hashlib, importlib.util, json, multiprocessing as mp, os, sys, time, traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t754_native_collector_controller',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE))
import t754_native as N
import t754_codec as K
A,np,torch,digest=N.A,N.np,N.torch,N.digest


def typed_descriptors(a):return {k:K.describe(v) for k,v in a.items()}
def compare(a,b):
    assert list(a)==list(b)
    for k in a:assert K.same(a[k],b[k]),('Fresh/exact typed difference',k)
def job_hash(job):return hashlib.sha256(json.dumps(job,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def encode_row(row,p):
    canonical=next(j for j in p['jobs'] if j['id']==row['job_id'])
    assert row['request']['job']==canonical
    wire=copy.deepcopy(row);wire['request'].pop('job')
    wire['request']['_job_reference']=dict(id=canonical['id'],sha256=job_hash(canonical))
    return wire
def decode_row(wire,p):
    row=copy.deepcopy(wire);ref=row['request'].pop('_job_reference')
    canonical=next(j for j in p['jobs'] if j['id']==ref['id'])
    assert ref['sha256']==job_hash(canonical) and row['job_id']==ref['id']
    row['request']['job']=copy.deepcopy(canonical);return row
def rows(folder):
    p=C.protocol()
    return [decode_row(json.loads(x),p) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
def safe(r):return bool(r['complete'] and r['success'] and not r['collision'] and ('fullfield_start_pose' not in r['request']['job'] or not r['field_boundary']))


class Pool:
    def __init__(self,p,counts,guard):
        self.p,self.counts,self.guard=p,counts,guard;self.children=[];self.pipes=[];self.sent=0
        ctx=mp.get_context('spawn');self.abort=ctx.Event()
        try:
            for index in range(7):
                a,b=ctx.Pipe();child=ctx.Process(target=N.worker,args=(b,index,p,counts,self.abort));child.start();b.close()
                self.children.append(child);self.pipes.append(a)
            C.save(Path(p['out'])/'worker_generations.json',[dict(parent=os.getpid(),workers=[v.pid for v in self.children],epoch=time.time())])
            replies=[self.receive(i) for i in range(7)]
            assert all(isinstance(v,dict) and v.get('state')=='READY' for v in replies),replies
            assert [sorted(os.sched_getaffinity(v.pid)) for v in self.children]==[[c] for c in range(8,15)]
        except BaseException:self.close();raise

    def receive(self,index):
        start=time.time()
        while not self.pipes[index].poll(.05):
            self.guard()
            assert self.children[index].is_alive() and time.time()-start<300,'Native worker exited/stalled'
        return self.pipes[index].recv()

    def request(self,items):
        assert 1<=len(items)<=7 and not self.abort.is_set()
        sent=[]
        for index,request in enumerate(items):
            if self.abort.is_set():break
            self.pipes[index].send(request);self.sent+=1;sent.append((index,request))
        result=[];error=None
        # Drain the complete dispatched batch before raising, so every in-flight
        # worker preserves its actual completed record or distinct failure file.
        for index,request in sent:
            try:value=self.receive(index)
            except BaseException:
                self.abort.set();error=dict(state='FAILED',error=traceback.format_exc())
                # Read-only draining after abort; workers independently preserve
                # their actual prefix before returning failure/closing pipes.
                if self.pipes[index].poll(5):
                    try:value=self.pipes[index].recv()
                    except (EOFError,OSError):continue
                else:continue
            if isinstance(value,dict) and value.get('state')=='FAILED':
                error=value;self.abort.set()
            else:result.append((request,value))
        if len(sent)!=len(items):error=error or dict(state='FAILED',error='Batch dispatch stopped by administrative failure')
        return result,error

    def close(self):
        for i,pipe in enumerate(self.pipes):
            try:
                if self.children[i].is_alive():pipe.send(None)
            except (BrokenPipeError,EOFError,OSError):pass
        for child in self.children:
            child.join(8)
            if child.is_alive():child.terminate();child.join(5)
            if child.is_alive():child.kill();child.join(3)
        for pipe in self.pipes:pipe.close()
        assert all(not v.is_alive() for v in self.children)


def setup(arm):
    p=dict(C.protocol());child=C.read(C.OUT/arm/'protocol.json')
    assert child['root_protocol_sha256']==C.sha(C.OUT/'protocol.json');p.update(child)
    N.Base.G._real_affinity(0,{15});torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    return p


def load_fresh(row):
    assert C.sha(row['path'])==row['sha256']
    reference=row['record_reference']
    a,_=K.decode(Path(row['path']).read_bytes(),reference)
    return a


def preserve_parent_batch(folder,values,p):
    """Preserve every returned in-flight value before raising a recorder error."""
    records=[]
    for request,(a,row) in values:
        index=int(row['cpu'])-8;assert 0<=index<7
        target=Path(folder)/f'failure_worker_{index}.npz'
        assert not target.exists(),'Two failures for the same in-flight worker'
        b=__import__('io').BytesIO();np.savez(b,**a)
        assert b.tell()<=p['failure_file_bytes']
        target.write_bytes(b.getvalue())
        records.append(dict(request=request,native_result=row,full_available_arrays=str(target),sha256=C.sha(target)))
    C.save(Path(folder)/'parent_batch_failure_records.json',dict(state='ADMINISTRATIVE_FAILURE',records=records))


def evaluate(arm):
    p=setup(arm);C.verify(p,True);folder=Path(p['out']);model=p['models'][arm]
    N.E.L.install_stop_handlers()
    assert C.sha(model['path'])==model['sha256'] and A.frozen(p,model['path']).phash()==model['policy_hash']
    (folder/'episodes').mkdir();lock=(C.ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ctx=mp.get_context('spawn');counts=ctx.RawArray('q',8);pool=None;rr=[];error=None;started=time.time();last=[0.]
    def guard():
        N.E.L.check_stop()
        assert time.time()<p['absolute_native_stop']-5 and sum(counts)<=p['per_arm_physics']
        if time.time()-last[0]>.5:C.verify(p);last[0]=time.time()
    def batch(jobs,exact=False):
        by={r['job_id']:r for r in rr if not r.get('exact')}
        for off in range(0,len(jobs),7):
            guard();chunk=jobs[off:off+7]
            assert sum(counts)+sum(j['case']['step_cap'] for j in chunk)<=p['per_arm_physics']
            requests=[dict(job=j,model=model['path'],seed=None,query=False,record_key=f'{len(rr)+i:04d}_{"exact" if exact else "fresh"}') for i,j in enumerate(chunk)]
            values,failure=pool.request(requests)
            try:
                for request,(a,r) in values:
                    j=request['job'];r.update(job_id=j['id'],request=request,seed=None,role='exact' if exact else 'fresh',
                        loaded_model_sha256=model['sha256'],field_boundary=bool((np.abs(a['poses'][:,:2])>7).any()),exact=exact,
                        full=not exact)
                    assert r['policy_hash']==model['policy_hash'] and r['actual_unforced']
                    path=folder/'episodes'/(request['record_key']+('.npz' if exact else '.record'))
                    if exact:
                        previous=by[j['id']];reference=load_fresh(previous)
                        compare(a,reference)
                        with path.open('xb') as f:np.savez(f,**{k:a[k] for k in ['actions','native_counts','end_flags']})
                        assert path.stat().st_size<=p['compact_bytes']
                        r.update(reference_path=previous['path'],record_reference=None)
                        receipt=dict(path=str(path),job_id=j['id'],reference_path=previous['path'],model_sha256=model['sha256'],
                            typed_arrays=typed_descriptors(a),all_values_compared_bitwise=True,integration_sha256=r['integration_sha256'],
                            native_witness_hash=digest(a['hold_sha256']),array_digest=r['array_digest'])
                        with (folder/'exact_receipts.jsonl').open('a') as f:f.write(json.dumps(receipt,separators=(',',':'))+'\n')
                    else:
                        ref=j['t754_record_reference'] if j['t754_no_baseline_gate'] else None
                        if ref:
                            b=K.load_npz(ref['path'])
                            for key in p['shared_reference_fields']:assert K.same(a[key],b[key]),('Administrative shared-field mismatch',key)
                            assert not a['gate_mode'].any()
                        limit=p['record_bounds'][j['id']]
                        rec=K.write(path,a,ref,limit);r['record_reference']=ref
                        assert rec['all_actual_values_compared_before_reference'] and rec['all_decoded_bytes_compared']
                    r.update(path=str(path),sha256=C.sha(path))
                    # Full inspection is independently repeated after native exit.
                    assert set(a)==set(r['array_hashes']) and digest(a)==r['array_digest']
                    rr.append(r)
                    wire=encode_row(r,p);assert decode_row(wire,p)==r
                    blob=(json.dumps(wire,separators=(',',':'))+'\n').encode();assert len(blob)<=p['metadata_row_upper']
                    with gzip.open(folder/'cases.jsonl.gz','ab') as f:f.write(blob)
            except BaseException:
                pool.abort.set()
                preserve_parent_batch(folder,values,p)
                raise
            C.save(folder/'progress.json',dict(state='ACTIVE',completed_fresh=sum(not r['exact'] for r in rr),completed_exact=sum(r['exact'] for r in rr),
                physics=sum(counts),commands=7+pool.sent,epoch=time.time()))
            if failure:raise RuntimeError(failure['error'])
    try:
        wp=dict(p,native_stop_epoch=p['absolute_native_stop'],max_physics=p['per_arm_physics'])
        pool=Pool(wp,counts,guard);batch(p['jobs']);batch(p['exact_jobs'],True)
    except BaseException:
        if pool:pool.abort.set()
        error=traceback.format_exc();C.save(folder/'failure.json',dict(error=error,raw_preserved=True,no_restart=True))
    finally:
        if pool:pool.close()
        fresh=[r for r in rr if not r['exact']]
        C.save(folder/'summary.json',dict(state='FAILED' if error else 'COMPLETE',pid=os.getpid(),error=error,model=model,
            physics=sum(counts),commands=14+(pool.sent if pool else 0),success_ids=[r['job_id'] for r in fresh if safe(r)],
            success=sum(safe(r) for r in fresh),fresh=len(fresh),exact=sum(r['exact'] for r in rr),elapsed_seconds=time.time()-started))
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    assert error is None,error


def audit(arm):
    p=setup(arm);C.verify(p,True);folder=Path(p['out']);summary=C.read(folder/'summary.json')
    assert summary['state']=='COMPLETE' and not Path('/proc',str(summary['pid'])).exists()
    for group in C.read(folder/'worker_generations.json'):
        assert all(not Path('/proc',str(i)).exists() for i in [group['parent'],*group['workers']])
    rr=rows(folder);fresh=[r for r in rr if not r['exact']];by={r['path']:r for r in fresh}
    receipts={r['path']:r for r in map(json.loads,(folder/'exact_receipts.jsonl').read_text().splitlines())}
    assert len(rr)==453 and len(fresh)==428 and len(receipts)==25
    assert [r['job_id'] for r in fresh]==[j['id'] for j in p['jobs']]
    assert [r['job_id'] for r in rr if r['exact']]==[j['id'] for j in p['exact_jobs']]
    for r in rr:
        C.verify(p);assert C.sha(r['path'])==r['sha256']
        assert C.sha(r['request']['model'])==r['loaded_model_sha256']==p['models'][arm]['sha256']
        if r['exact']:
            previous=by[r['reference_path']];a=load_fresh(previous);receipt=receipts[r['path']]
            assert receipt['all_values_compared_bitwise'] and receipt['typed_arrays']==typed_descriptors(a)
            assert receipt['model_sha256']==r['loaded_model_sha256'] and receipt['array_digest']==r['array_digest']==previous['array_digest']
            assert receipt['integration_sha256']==r['integration_sha256']==previous['integration_sha256']
            assert receipt['native_witness_hash']==digest(a['hold_sha256'])
            compact=K.load_npz(r['path']);assert set(compact)=={'actions','native_counts','end_flags'}
            for key,v in compact.items():assert K.same(v,a[key])
            assert r['array_hashes']==previous['array_hashes']
        else:a=load_fresh(r)
        N.inspect(p,a,r)
    assert sum(r['physics'] for r in rr)==summary['physics']<=p['per_arm_physics']
    assert summary['commands']==p['per_arm_commands']==467
    assert [r['job_id'] for r in fresh if safe(r)]==summary['success_ids']
    C.verify(p,True);C.save(folder/'audit.json',dict(state='PASS',fresh=428,exact=25,new_native=0,new_learning=0,
        full_owncarry_gate_raw_clip_reward_geometry_rebuilt=True,all_reference_or_literal_typed_values_reconstructed=True,
        every_exact_actual_native_and_typed_receipt_verified=True,old403_fresh_executed=True))
