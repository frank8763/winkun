"""Four frozen correction branches and four exact repetitions."""
import argparse
import fcntl
import importlib.util
import io
import json
import os
import time
import traceback
from pathlib import Path

import t771_common as C
import t771_native as N

spec=importlib.util.spec_from_file_location('t771_pool_interface',C.ROOT/'stage/experiments/t769_overlap_support_native/run.py')
pool_interface=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool_interface)
pool_interface.C=C
pool_interface.N=N
np,torch,digest=N.np,N.torch,N.digest


def runtime(mode):
    p=C.read(C.ROOT/'stage/runs/t703_projected_local/protocol.json')
    for key in ['_input_manifest','inputs','input_stats']:
        p.pop(key,None)
    p.update(C.read(C.DOC/'AUTHORIZATION.json'))
    p['out']=str(C.OUT)
    p['native_stop_epoch']=min(float(os.environ['T771_ACTION_STOP']),p['absolute_all_stop'])
    p['worker_group']='workers_'+mode
    return p


def preflight(p):
    start=time.monotonic()
    base=np.array([0.9,0.97],np.float32)
    x=np.zeros(120,np.float32)
    assert N.FRONT.sum()==8
    assert np.allclose(N.adjust(x,base,'positive',1)[3],[0.75,1.0],atol=1e-7)
    assert np.allclose(N.adjust(x,base,'negative',1)[3],[0.75,0.82],atol=1e-7)
    assert np.array_equal(N.adjust(x,base,'positive',0)[3],base)
    assert np.array_equal(N.adjust(x,base,'base',1)[3],base)
    template=C.ROOT/'stage/runs/t769_overlap_support_native/record_005_candidate.npz'
    with np.load(template,allow_pickle=False) as f:
        largest={k:f[k] for k in f.files}
    largest.update(native_xy=np.empty((64112,2),np.float64),
                   base_command=np.empty((642,2),np.float32),front_min=np.empty(642,np.float32),
                   residual=np.empty((642,2),np.float64),clipped=np.empty((642,2),bool),
                   fork_witness=np.empty(8192,np.uint8),partial_witness=np.empty(8192,np.uint8))
    nbytes=len(N.encode(largest))
    assert nbytes<=p['record_bytes']
    pool=pool_interface.Pool(p,'preflight')
    try:
        requests=[dict(job=p['job'],number=i,branch='positive',cancel_probe=True) for i in range(2)]
        assert all(x==dict(state='CANCEL_PASS',physics=0) for x in pool.request(requests))
        assert sum(pool.counts)==0
    finally:
        pool.close()
    assert all(proc.exitcode==0 for proc in pool.workers) and pool.commands==6
    C.save(C.DOC/'PREFLIGHT.json',dict(state='PASS',seconds=time.monotonic()-start,
           native=0,cancellations=2,synthetic_bound_bytes=nbytes,record_bytes=p['record_bytes'],
           model_and_initial_reset_verified=True,commands=pool.commands))


def main(p):
    assert C.read(C.DOC/'PREFLIGHT.json')['state']=='PASS'
    C.save(C.OUT/'MAIN_STARTED.json',dict(pid=os.getpid(),epoch=time.time()))
    pool=None
    rows=[]
    start=time.monotonic()
    try:
        pool=pool_interface.Pool(p,'main')
        for offset in range(0,8,2):
            C.guard('main')
            requests=[dict(job=p['job'],number=i,branch=p['branches'][i]) for i in range(offset,offset+2)]
            for row in pool.request(requests):
                rows.append(row)
                C.save(C.OUT/f'attempt_{row["number"]:02d}.json',row)
                print(json.dumps(row),flush=True)
    finally:
        if pool:
            pool.close()
        C.save(C.OUT/'summary.json',dict(state='COMPLETE' if len(rows)==8 else 'INCOMPLETE',
               completed=len(rows),physics=sum(pool.counts) if pool else 0,
               commands=pool.commands if pool else 0,seconds=time.monotonic()-start))
    assert len(rows)==8 and pool.commands+6<=p['max_commands']


def audit(p):
    start=time.monotonic()
    records=[]
    checker=N.N.A.frozen(p,p['candidate']['path'])
    assert checker.phash()==p['candidate']['policy_hash']
    checker.sample=False
    checker.rng=None
    for number,branch in enumerate(p['branches']):
        C.guard('audit')
        row=C.read(C.OUT/f'attempt_{number:02d}.json')
        assert row['complete'] and row['branch']==branch and row['number']==number and row['policy_hash']==p['candidate']['policy_hash']
        path=C.OUT/f'attempt_{number:02d}.npz'
        assert C.sha(path)==row['sha256'] and path.stat().st_size<=p['record_bytes']
        with np.load(path,allow_pickle=False) as f:
            a={k:f[k] for k in f.files}
        assert digest(a)==row['array_digest']
        with np.load(io.BytesIO(a['fork_witness'].tobytes()),allow_pickle=False) as f:
            fork={k:f[k] for k in f.files}
        assert digest(fork)==row['joint_digest'] and int(fork['steps'])==100
        assert np.array_equal(fork['states'],a['states'][1])
        assert np.array_equal(fork['previous'],a['actions'][0])
        checker.reset_noise()
        h=None
        with torch.no_grad():
            for i,x in enumerate(a['states']):
                if i%128==0:
                    C.guard('audit')
                if i==1:
                    assert np.array_equal(h.numpy(),fork['hidden'])
                base,mu,h,_=checker.step(torch.tensor(x[None]),h)
                base=base[0].numpy().astype(np.float32)
                assert np.array_equal(base.view(np.uint32),a['base_command'][i].view(np.uint32))
                assert np.array_equal(mu[0].numpy(),a['raw_actions'][i])
                # Derive the observation coefficient and branches independently.
                near=np.min(x[20:28])
                k=0.15*(1.0-float(near)) if i>0 and branch!='base' else 0.
                steer={'negative':-1,'positive':1}.get(branch,0)
                residual=np.array([-k,steer*k])
                total=np.add(base,residual)
                assert near==a['front_min'][i] and np.array_equal(residual,a['residual'][i])
                assert np.array_equal(np.abs(total)>1,a['clipped'][i])
                expected=np.clip(total,-1.,1.).astype(np.float32) if k else base
                assert np.array_equal(expected.view(np.uint32),a['actions'][i].view(np.uint32))
                if i:
                    assert np.array_equal(x[117:119],a['actions'][i-1])
        flags=a['end_flags']
        assert not flags[:-1].any() and flags[-1].tolist()==[row['collision'],row['success'],row['timeout']]
        xy=a['native_xy']
        assert len(xy)==int(a['native_counts'].sum())==row['physics']<=64112
        assert a['states'].shape[1:]==(120,) and np.isfinite(xy).all()
        assert np.array_equal(xy[np.cumsum(a['native_counts'])-1],np.vstack([a['poses'][1:,:2],a['final_next_pose'][:2]]))
        assert bool((np.abs(xy)>7).any())==row['boundary']
        assert digest(a['states'][0])==p['initial']['packet_hash']
        assert digest(a['initial_native_integration'])==p['initial']['native_hash']
        assert a['scene_sha256'].tobytes().hex()==p['initial']['scene']
        records.append(row)
    assert len({row['joint_digest'] for row in records})==1
    for first,second in zip(records[:4],records[4:]):
        for key in ('array_digest','full_payload_digest','branch','physics','collision','success','boundary','timeout'):
            assert first[key]==second[key], key
    assert records[0]['collision'] and records[0]['full_payload_digest']==p['baseline']['full_payload_digest']
    assert sum(r['physics'] for r in records)==C.read(C.OUT/'summary.json')['physics']<=p['max_physics']
    winners=[r['branch'] for r in records[:4] if r['success'] and not r['collision'] and not r['boundary'] and not r['timeout']]
    C.save(C.DOC/'AUDIT.json',dict(state='PASS',scientific_gate='PASS' if winners else 'FAIL',
           qualified_branches=winners,records=records,physics=sum(r['physics'] for r in records),
           native_audit=0,exact_pairs=4,independent_forward_count=sum(r['forward_count'] for r in records),
           seconds=time.monotonic()-start))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['preflight','main','audit'])
    mode=parser.parse_args().mode
    os.sched_setaffinity(0,{15})
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        C.guard(mode,full=True)
        with (C.ROOT/'stage/runs/.stage_writer.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            {'preflight':preflight,'main':main,'audit':audit}[mode](runtime(mode))
    except BaseException:
        C.save(C.DOC/(mode.upper()+'_FAILURE.json'),dict(state='FAILED',error=traceback.format_exc(),epoch=time.time()))
        raise
