"""Qualify one fit, run one reference and two cold student runs, audit independently."""
import argparse
import fcntl
import importlib.util
import io
import os
import traceback

import t777_common as C
import t777_model as M
import t777_native as N

np,torch,digest=M.np,M.torch,M.digest
spec=importlib.util.spec_from_file_location('t777_pool',C.ROOT/'stage/experiments/t769_overlap_support_native/run.py')
P=importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
P.C,P.N=C,N


def pool(p,mode):
    return P.Pool(dict(p,out=str(C.OUT),worker_group='workers_'+mode,
             native_stop_epoch=float(os.environ['T777_ACTION_STOP'])),mode)


def request(p,number,arm,**extra):
    return dict(job=p['job'],initial=p['fixed_reference']['initial'],number=number,arm=arm,**extra)


def preflight(p):
    largest=M.read_npz(C.ROOT/'stage/runs/t769_overlap_support_native/record_005_candidate.npz')
    largest.update(native_xy=np.empty((64112,2),np.float64),base_command=np.empty((642,2),np.float32),
         gate=np.empty(642,np.float64),residual=np.empty((642,2),np.float64),
         fork_witness=np.empty(8192,np.uint8),partial_witness=np.empty(8192,np.uint8))
    size=len(N.Existing.encode(largest))
    assert size<=p['record_bytes']
    active=pool(p,'preflight')
    try:
        rows=active.request([request(p,-1,a,cancel_probe=True) for a in ('teacher','student')])
        assert all(r['state']=='CANCEL_PASS' and r['physics']==0 for r in rows)
        assert not sum(active.counts)
    finally:
        active.close()
    assert active.commands==6 and all(w.exitcode==0 for w in active.workers)
    C.save(C.OUT/'preflight.json',dict(state='PASS',native=0,commands=6,synthetic_record_bound_bytes=size))


def qualify(p,mode):
    q,delta=M.base_actor(p),M.locked_delta(p)
    learned,fit,kept,bases,old=M.construct(p,q,delta)
    if learned is None:
        return dict(state='SUPPORT_CONFLICT',fit=fit),None
    blob=N.Existing.encode(learned)
    assert len(blob)<=65536
    path=C.OUT/'candidate.npz'
    if mode=='main':
        with path.open('xb') as file:
            file.write(blob)
    else:
        assert blob==path.read_bytes()
    student=M.Student(q,delta,M.read_npz(path))
    protected,collision=M.collision_report(p,q,student,kept,bases,old)
    state=('RETENTION_FAILED' if not protected['passed'] else
           'ADMITTED' if collision['effective_changes'] else 'IDENTICAL_COLLISION_COMMANDS')
    return dict(state=state,fit=fit,retention=protected,collision_history=collision,
                candidate_sha=C.sha(path)),student


def main(p):
    assert C.read(C.OUT/'preflight.json')['state']=='PASS'
    report,_=qualify(p,'main')
    C.save(C.OUT/'offline.json',report)
    print(report,flush=True)
    if report['state']!='ADMITTED':
        C.save(C.OUT/'main.json',dict(state=report['state'],records=[],physics=0,commands=0))
        return
    active=pool(p,'main')
    rows=[]
    try:
        for arms in (('teacher','student'),('student',)):
            requests=[request(p,len(rows)+i,arm,candidate_sha=report['candidate_sha']) for i,arm in enumerate(arms)]
            for row in active.request(requests):
                rows.append(row)
                C.save(C.OUT/f'attempt_{row["number"]:02d}.json',row)
                print(row['arm'],row['success'],row['collision'],row['timeout'],row['boundary'],row['physics'],flush=True)
    finally:
        active.close()
        C.save(C.OUT/'main.json',dict(state='COMPLETE' if len(rows)==3 else 'INCOMPLETE',
               records=rows,physics=sum(active.counts),commands=active.commands))
    assert len(rows)==3 and active.commands==7 and all(w.exitcode==0 for w in active.workers)
    assert sum(row['physics'] for row in rows)==sum(active.counts)<=p['max_physics']


def inspect(p,row,student,q,delta,offline):
    C.guard()
    assert C.sha(row['path'])==row['sha256'] and row['complete']
    data=M.read_npz(row['path'])
    assert digest(data)==row['array_digest']
    initial=p['fixed_reference']['initial']
    assert row['initial']==initial and digest(data['states'][0])==initial['packet_hash']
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
    features,bases=M.replay(q,data)
    teacher_mode=row['arm']=='teacher'
    control=M.Fixed.Continuation(q,delta,C.read(p['parent_gate']['path']),'fixed') if teacher_mode else student
    changed=[]
    for i,(b,f,x) in enumerate(zip(bases,features,data['states'],strict=True)):
        actual,gate,adjustment=control.command(b,f[None],x) if teacher_mode else control.command(b,f[None])
        assert M.same_command(actual,data['actions'][i])
        assert gate==data['gate'][i] and np.array_equal(adjustment,data['residual'][i])
        parent,_,_=student.parent.command(b,f[None])
        if (actual!=parent).any():
            changed.append(i+1)
    with np.load(io.BytesIO(data['fork_witness'].tobytes()),allow_pickle=False) as blob:
        fork=dict(blob)
    steps=200 if teacher_mode else 100
    i=steps//100
    assert int(fork['steps'])==steps and digest(fork)==row['fork_digest']
    assert np.array_equal(fork['states'],data['states'][i])
    assert np.array_equal(fork['previous'],data['actions'][i-1])
    assert np.array_equal(fork['hidden'].reshape(-1),features[i-1,:64].numpy())
    old=M.read_npz(p['fixed_reference']['path'])
    if teacher_mode:
        assert row['success'] and not any(row[k] for k in ('collision','boundary','timeout'))
        assert row['full_payload_digest']==p['fixed_reference']['full_payload_digest']
        assert digest(data)==p['fixed_reference']['array_digest']
        return dict(decisions=len(features),exact_teacher=True)
    assert np.array_equal(old['native_xy'][:100],data['native_xy'][:100])
    assert np.array_equal(old['hold_sha256'][:1],data['hold_sha256'][:1])
    assert np.array_equal(old['states'][:2],data['states'][:2])
    baseline=M.read_npz(p['baseline_A']['path'])
    first=offline['collision_history']['first_change']['decision']-1
    assert np.array_equal(baseline['states'][:first+1],data['states'][:first+1])
    assert np.array_equal(baseline['hold_sha256'][:first],data['hold_sha256'][:first])
    assert M.same_command(data['actions'][first],offline['collision_history']['first_change']['student'])
    limit=min(len(old["states"]),len(features))
    differences=np.flatnonzero((old['states'][:limit]!=data['states'][:limit]).any(-1))
    departure=int(differences[0]+1) if len(differences) else None
    learned=student.residual.centers
    noncenter=sum(int(not torch.eq(learned,M.A.project(features[j-1:j],q.projection)).all(-1).any()) for j in changed)
    return dict(decisions=len(features),first_effective_change=changed[0] if changed else None,
                later_effective_changes=sum(j>2 for j in changed),noncenter_effective_changes=noncenter,
                departure_from_teacher_observations=departure,
                gate_positive_after_departure=int((data['gate'][departure-1:]>0).sum()) if departure else None)


def audit(p):
    original=C.read(C.OUT/'offline.json')
    rebuilt,student=qualify(p,'audit')
    assert rebuilt==original
    main=C.read(C.OUT/'main.json')
    if original['state']!='ADMITTED':
        assert main['physics']==0 and not main['records']
        C.save(C.OUT/'audit.json',dict(state='PASS',independent_fit_and_gate_equal=True,outcome=original['state'],physics_added=0))
        return
    rows=main['records']
    assert main['state']=='COMPLETE' and [r['arm'] for r in rows]==['teacher','student','student']
    q,delta=student.q,M.locked_delta(p)
    reports=[inspect(p,row,student,q,delta,original) for row in rows]
    exact=all(rows[1][key]==rows[2][key] for key in ('full_payload_digest','array_digest','sha256','physics','success','collision','boundary','timeout'))
    assert sum(r['physics'] for r in rows)==main['physics']
    safe=lambda r:r['success'] and not any(r[k] for k in ('collision','boundary','timeout'))
    passed=exact and all(safe(r) for r in rows[1:]) and all(r['later_effective_changes'] for r in reports[1:])
    C.save(C.OUT/'audit.json',dict(state='PASS',outcome='GOAL' if passed else 'STUDENT_GATE_FAILED',
              independent_fit_and_gate_equal=True,teacher_exact=True,student_exact=exact,
              reports=reports,physics_added=0))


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
