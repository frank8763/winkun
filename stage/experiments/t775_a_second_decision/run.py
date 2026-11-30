"""Qualify a single A intervention, run fixed controls, and independently audit."""
import argparse
import fcntl
import importlib.util
import io
import os
import traceback

import t775_common as C
import t775_model as M
import t775_native as N

np,torch,digest=M.np,M.torch,M.digest
spec=importlib.util.spec_from_file_location('t775_pool',C.ROOT/'stage/experiments/t769_overlap_support_native/run.py')
P=importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
P.C,P.N=C,N


def pool(p,mode):
    return P.Pool(dict(p,out=str(C.OUT),worker_group='workers_'+mode,
             native_stop_epoch=float(os.environ['T775_ACTION_STOP'])),mode)


def request(p,number,arm,probe=False):
    return dict(job=p['job'],initial=p['baseline_A']['initial'],number=number,arm=arm,cancel_probe=probe)


def preflight(p):
    largest=M.read_npz(C.ROOT/'stage/runs/t769_overlap_support_native/record_005_candidate.npz')
    largest.update(native_xy=np.empty((64112,2),np.float64),base_command=np.empty((642,2),np.float32),
         gate=np.empty(642,np.float64),residual=np.empty((642,2),np.float64),
         fork_witness=np.empty(8192,np.uint8),partial_witness=np.empty(8192,np.uint8))
    size=len(N.Existing.encode(largest))
    assert size<=p['record_bytes']
    gate_path=C.OUT/'gate.json'
    if gate_path.exists():
        assert C.sha(gate_path)==C.read(C.DOC/'REGISTERED.json')['engineering_recovery_gate_sha']
        gate=C.read(gate_path)
    else:
        gate=M.qualify(p)
        C.save(gate_path,gate)
    active=pool(p,'preflight')
    try:
        rows=active.request([request(p,-1,a,probe=True) for a in ('drive','turn')])
        assert all(r['state']=='CANCEL_PASS' and r['physics']==0 for r in rows)
        assert not sum(active.counts)
    finally:
        active.close()
    assert active.commands==6 and all(w.exitcode==0 for w in active.workers)
    C.save(C.OUT/'preflight.json',dict(state='PASS',native=0,commands=active.commands,
        gate_sha=C.sha(C.OUT/'gate.json'),synthetic_record_bound_bytes=size))
    print(gate,flush=True)


def main(p):
    pre=C.read(C.OUT/'preflight.json')
    assert pre['state']=='PASS' and C.sha(C.OUT/'gate.json')==pre['gate_sha']
    active=pool(p,'main')
    rows=[]
    try:
        for arms in (('base','drive'),('turn','turn')):
            for row in active.request([request(p,len(rows)+i,arm) for i,arm in enumerate(arms)]):
                rows.append(row)
                C.save(C.OUT/f'attempt_{row["number"]:02d}.json',row)
                print(row['arm'],row['success'],row['collision'],row['boundary'],row['physics'],flush=True)
    finally:
        active.close()
        C.save(C.OUT/'main.json',dict(state='COMPLETE' if len(rows)==4 else 'INCOMPLETE',
               records=rows,physics=sum(active.counts),commands=active.commands))
    assert len(rows)==4 and active.commands==8 and all(w.exitcode==0 for w in active.workers)
    assert sum(row['physics'] for row in rows)==sum(active.counts)<=p['max_physics']


def inspect(p,row,q,delta,spec):
    C.guard()
    assert C.sha(row['path'])==row['sha256'] and row['complete']
    data=M.read_npz(row['path'])
    assert digest(data)==row['array_digest']
    initial=row['initial']
    assert digest(data['states'][0])==initial['packet_hash']
    assert digest(data['initial_native_integration'])==initial['native_hash']
    assert data['scene_sha256'].tobytes().hex()==initial['scene']
    assert np.array_equal(data['poses'][0],initial['pose'])
    assert np.array_equal(data['task_goal_xy'],p['job']['fullfield_goal_xy'])
    flags=data['end_flags']
    assert not flags[:-1].any() and flags[-1].tolist()==[row[k] for k in ('collision','success','timeout')]
    counts=data['native_counts']
    xy=data['native_xy']
    assert (counts>0).all() and (counts<=100).all()
    assert len(xy)==int(counts.sum())==row['physics']<=64112
    assert np.isfinite(xy).all() and bool((np.abs(xy)>7).any())==row['boundary']
    assert np.array_equal(xy[np.cumsum(counts)-1],np.vstack([data['poses'][1:,:2],data['final_next_pose'][:2]]))
    features,bases=M.trace(q,data,data['base_command'],C.guard)
    added=M.Intervention(q,delta,spec,row['arm'])
    changed=[]
    for i,base in enumerate(bases):
        actual,gate,adjustment=added.command(base,features[i:i+1])
        assert M.same_command(actual,data['actions'][i])
        assert gate==data['gate'][i] and np.array_equal(adjustment,data['residual'][i])
        if adjustment.any():
            changed.append(i+1)
    assert changed==([] if row['arm']=='base' else [2])
    old=M.read_npz(p['baseline_A']['path'])
    assert np.array_equal(old['states'][:2],data['states'][:2])
    assert np.array_equal(old['hold_sha256'][:1],data['hold_sha256'][:1])
    assert M.same_command(data['actions'][1],spec['expected_step_two'][row['arm']])
    with np.load(io.BytesIO(data['fork_witness'].tobytes()),allow_pickle=False) as blob:
        fork=dict(blob)
    assert digest(fork)==row['fork_digest']
    assert np.array_equal(fork['states'],data['states'][1])
    assert np.array_equal(fork['previous'],data['actions'][0]) and int(fork['steps'])==100
    assert np.array_equal(fork['hidden'].reshape(-1),features[0,:64].numpy())
    if row['arm']=='base':
        assert row['collision'] and row['full_payload_digest']==p['baseline_A']['full_payload_digest']
        for k in ('states','actions','hold_sha256','native_counts','native_xy','end_flags'):
            assert np.array_equal(old[k],data[k]),k
    return len(features)


def audit(p):
    m=C.read(C.OUT/'main.json')
    assert m['state']=='COMPLETE'
    rows=m['records']
    assert [r['arm'] for r in rows]==['base','drive','turn','turn']
    spec=M.qualify(p)
    assert spec==C.read(C.OUT/'gate.json')
    q,delta=M.base_actor(p),M.Parent.locked_delta(p)
    decisions=sum(inspect(p,row,q,delta,spec) for row in rows)
    assert len({r['fork_digest'] for r in rows})==1
    established=('full_payload_digest','array_digest','sha256','physics','success','collision','boundary','timeout')
    assert all(rows[2][key]==rows[3][key] for key in established)
    assert sum(r['physics'] for r in rows)==m['physics']
    C.save(C.OUT/'audit.json',dict(state='PASS',zero_old_gate_and_float32_exact=True,protected_rows=spec['protected_rows'],
               replay_decisions=decisions,common_fork=True,turn_exact=True,physics_added=0))


def entry():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('preflight','main','audit'))
    mode=parser.parse_args().mode
    os.sched_setaffinity(0,{15})
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert not torch.cuda.is_initialized()
    try:
        C.guard()
        C.resources_and_space()
        C.verify_inputs()
        with (C.ROOT/'stage/runs/.stage_writer.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with torch.no_grad():
                dict(preflight=preflight,main=main,audit=audit)[mode](C.protocol())
            C.guard()
            C.resources_and_space()
    except BaseException:
        C.save(C.OUT/f'{mode}_failure.json',dict(error=traceback.format_exc()))
        raise


if __name__=='__main__':
    entry()
