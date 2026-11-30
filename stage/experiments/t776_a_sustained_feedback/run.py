"""Qualify a single A intervention, run fixed controls, and independently audit."""
import argparse
import fcntl
import importlib.util
import io
import multiprocessing as mp
import time
import os
import traceback

import t776_common as C
import t776_model as M
import t776_native as N

np,torch,digest=M.np,M.torch,M.digest
spec=importlib.util.spec_from_file_location('t776_pool',C.ROOT/'stage/experiments/t769_overlap_support_native/run.py')
P=importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
P.C,P.N=C,N


def pool(p,mode):
    return P.Pool(dict(p,out=str(C.OUT),worker_group='workers_'+mode,
             native_stop_epoch=float(os.environ['T776_ACTION_STOP'])),mode)


def request(p,number,arm,probe=False):
    return dict(job=p['job'],initial=p['baseline_A']['initial'],number=number,arm=arm,cancel_probe=probe)


def preflight(p):
    largest=M.read_npz(C.ROOT/'stage/runs/t769_overlap_support_native/record_005_candidate.npz')
    largest.update(native_xy=np.empty((64112,2),np.float64),base_command=np.empty((642,2),np.float32),
         gate=np.empty(642,np.float64),residual=np.empty((642,2),np.float64),
         fork_witness=np.empty(8192,np.uint8),partial_witness=np.empty(8192,np.uint8))
    size=len(N.Existing.encode(largest))
    assert size<=p['record_bytes']
    gate=M.qualify(p)
    C.save(C.OUT/'gate.json',gate)
    active=pool(p,'preflight')
    try:
        rows=active.request([request(p,-1,a,probe=True) for a in ('fixed','feedback')])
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
    release=mp.get_context('spawn').Event()
    active=pool(dict(p,prefix_release=release),'main')
    queues=((request(p,0,'short'),request(p,2,'feedback')),
            (request(p,1,'fixed'),request(p,3,'feedback')))
    rows=[]
    try:
        assert sum(r['job']['case']['step_cap'] for group in queues for r in group)==p['max_physics']
        for pipe,group in zip(active.pipes,queues,strict=True):
            pipe.send(group)
            active.commands+=len(group)
        prefixes=[active.receive(i) for i,group in enumerate(queues) for _ in group]
        prefixes.sort(key=lambda r:r['number'])
        assert [r['number'] for r in prefixes]==list(range(4))
        assert [r['arm'] for r in prefixes]==['short','fixed','feedback','feedback']
        assert all(r['state']=='PREFIX_PASS' and r['physics']==200 for r in prefixes)
        assert sum(active.counts)==800
        assert len({r['fork_digest'] for r in prefixes})==len({r['hold_digest'] for r in prefixes})==1
        C.save(C.OUT/'prefix_release.json',dict(state='PASS',verified_before_suffix=True,
               epoch=time.time(),total_prefix_physics=800,prefixes=prefixes,reference=p['short_reference']['sha256']))
        print('Four identical 200-step prefixes verified, releasing suffixes.',flush=True)
        release.set()
        pending={0:2,1:2}
        while pending:
            for i in list(pending):
                if active.pipes[i].poll(.1):
                    row=active.receive(i)
                    rows.append(row)
                    C.save(C.OUT/f'attempt_{row["number"]:02d}.json',row)
                    print(row['arm'],row['success'],row['collision'],row['boundary'],row['physics'],flush=True)
                    pending[i]-=1
                    if not pending[i]:
                        del pending[i]
                else:
                    C.guard()
                    assert active.workers[i].is_alive()
    finally:
        if len(rows)!=4:
            active.abort.set()
        active.close()
        rows.sort(key=lambda r:r['number'])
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
    added=M.Continuation(q,delta,spec,row['arm'])
    changed,feedback_difference=[],[]
    for i,base in enumerate(bases):
        x=data['states'][i]
        feature=features[i:i+1]
        actual,gate,adjustment=added.command(base,feature,x)
        assert M.same_command(actual,data['actions'][i])
        assert gate==data['gate'][i] and np.array_equal(adjustment,data['residual'][i])
        parent,_,_=added.start.parent.command(base,feature)
        if not M.same_command(actual,parent):
            changed.append(i+1)
        if row['arm']=='feedback' and i>=2:
            fixed,_=M.P.effect(parent,1.,spec['amplitude'],'turn')
            if not M.same_command(actual,fixed):
                feedback_difference.append(i+1)
    assert changed and changed[0]==2
    if row['arm']=='short':
        assert changed==[2]
    old=M.read_npz(p['short_reference']['path'])
    assert np.array_equal(old['states'][:3],data['states'][:3])
    assert np.array_equal(old['actions'][:2],data['actions'][:2])
    assert np.array_equal(old['hold_sha256'][:2],data['hold_sha256'][:2])
    assert np.array_equal(old['native_xy'][:200],data['native_xy'][:200])
    with np.load(io.BytesIO(data['fork_witness'].tobytes()),allow_pickle=False) as blob:
        fork=dict(blob)
    assert digest(fork)==row['fork_digest']
    assert np.array_equal(fork['states'],data['states'][2])
    assert np.array_equal(fork['previous'],data['actions'][1]) and int(fork['steps'])==200
    assert np.array_equal(fork['hidden'].reshape(-1),features[1,:64].numpy())
    if row['arm']=='short':
        assert row['collision'] and row['full_payload_digest']==p['short_reference']['full_payload_digest']
        for k in ('states','actions','hold_sha256','native_counts','native_xy','end_flags'):
            assert np.array_equal(old[k],data[k]),k
    return dict(decisions=len(features),later_effective_changes=len(changed)-1,
                same_state_feedback_vs_fixed_changes=len(feedback_difference),
                first_feedback_difference=feedback_difference[0] if feedback_difference else None)


def audit(p):
    m=C.read(C.OUT/'main.json')
    prefix=C.read(C.OUT/'prefix_release.json')
    assert m['state']=='COMPLETE' and prefix['verified_before_suffix']
    rows=m['records']
    assert [r['arm'] for r in rows]==['short','fixed','feedback','feedback']
    spec=M.qualify(p)
    assert spec==C.read(C.OUT/'gate.json')
    q,delta=M.base_actor(p),M.Parent.locked_delta(p)
    reports=[inspect(p,row,q,delta,spec) for row in rows]
    assert len({r['fork_digest'] for r in rows+prefix['prefixes']})==1
    established=('full_payload_digest','array_digest','sha256','physics','success','collision','boundary','timeout')
    assert all(rows[2][key]==rows[3][key] for key in established)
    assert sum(r['physics'] for r in rows)==m['physics']
    usable=all(r['later_effective_changes']>0 for r in reports[1:])
    feedback_contrast=all(r['same_state_feedback_vs_fixed_changes']>0 for r in reports[2:])
    C.save(C.OUT/'audit.json',dict(state='PASS',zero_old_gate_and_float32_exact=True,protected_rows=spec['protected_rows'],
               replay_decisions=sum(r['decisions'] for r in reports),common_prefix_physics=200,feedback_exact=True,
               usable_continuation=usable,feedback_contrast=feedback_contrast,per_record=reports,physics_added=0))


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
