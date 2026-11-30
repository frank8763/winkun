"""Qualify the reference on current-policy histories, with independent tape replay."""
import fcntl
import io
from pathlib import Path
import os
import sys
import time
import traceback

import numpy as np
import qualification as P

sys.path.insert(0,str(P.HERE.parent/'t786_ppo_retention_baseline'))
sys.path.insert(0,str(P.HERE.parent/'t788_retention_windows'))
import t786_contract as C
import t786_native as Native
from run_windows import load, same


def prepare_contract(inputs, old, learner):
    tasks = {}
    baseline = {}
    for row in inputs['tasks']:
        name = row['id']
        a = load(row['reference']['source_path'])
        assert not a['ownership'].any() and not a['stochastic'].any()
        assert a['end_flags'][-1].tolist() == [0,1,0] and not a['end_flags'][:-1].any()
        job = dict(row['job'])
        initial = dict(scene_sha256=bytes(a['scene_sha256']).hex(),
                       integration_sha256=C.hash_bytes(a['initial_native_integration'].tobytes()),
                       initial120_sha256=C.hash_bytes(a['states'][0].tobytes()),
                       goal_xy=a['task_goal_xy'].tolist())
        assert job.get('initial_contract',initial) == initial
        job['initial_contract'] = initial
        tasks[name] = dict(job=job)
        positions = np.maximum(np.abs(a['poses'][:,:2]).max(1),np.abs(a['next_poses'][:,:2]).max(1))
        archived = dict(task=np.array(name),seed=np.int64(-1),policy=np.array(old.phash()),
                        states=a['states'],raw=a['raw_actions'],location=a['locations'],actions=a['actions'],
                        flags=a['end_flags'],counts=a['native_counts'],poses=a['poses'],
                        initial=a['initial_native_integration'],final=a['final_native_integration'],
                        goal=a['task_goal_xy'],scene=np.array(initial['scene_sha256']),
                        max_abs_xy=positions,hold_sha256=a['hold_sha256'])
        assert learner.verify(old,archived,name,None,dict(tasks=tasks))['safe']
        baseline[name] = archived
    return dict(tasks=tasks),baseline


def cut_point(current, reference):
    n = min(len(current['poses']),len(reference['poses']))
    tc = np.r_[0,np.cumsum(current['counts'],dtype=np.int64)][:n]
    tr = np.r_[0,np.cumsum(reference['counts'],dtype=np.int64)][:n]
    assert np.array_equal(tc,tr)
    gap = np.linalg.norm(current['poses'][:n,:2]-reference['poses'][:n,:2],axis=1)
    candidates = np.flatnonzero(gap>=.01)
    return int(candidates[0]) if candidates.size else None


def emit_record(path, record):
    buf = io.BytesIO()
    np.savez(buf,**record)
    assert buf.tell()<=P.SLOT
    with path.open('xb') as f:
        f.write(buf.getbuffer())


def collect(name, arm, weights, old, cutoff, parent, end):
    from t786_learner import set_adapters
    w = Native.worker
    current = w['actor']
    set_adapters(current,weights)
    current.sample = old.sample = False
    current.rng = old.rng = None
    old.reset_noise()
    native_step = current.step
    job = w['contract']['tasks'][name]['job']
    w['module'].ACTIVE = dict(w['original'])
    w['module'].ACTIVE['circle_shift_x_m'] = job.get('circle_shift_x_m',w['original']['circle_shift_x_m'])
    tape = {key:[] for key in ('old_action','old_carry','current_action','current_carry','ownership')}
    session = h_old = None
    steps = 0

    def guard(physical=False):
        if time.time()>=end:
            raise TimeoutError('T789 main deadline')

    def charge():
        nonlocal steps
        steps += 1
        assert steps<=23334

    def act(x,h):
        nonlocal h_old
        proposed, loc, h_now, extra = native_step(x,h)
        reference, _, h_old, _ = old.step(x,h_old)
        i = len(session.rows)
        take = cutoff is not None and i>=cutoff
        if cutoff is not None and i==cutoff:
            P.save(P.OUT/f'{name}_{arm}_gate.json',dict(decision=i,physics=session.steps,
                   prefix_bitwise=True, same_live_history_action_diff=not same(proposed,reference),
                   current=proposed[0].numpy().tolist(),old=reference[0].numpy().tolist()))
        for key,value in (
            ('old_action',reference[0].numpy()),('old_carry',h_old[0,0].numpy()),
            ('current_action',proposed[0].numpy()),('current_carry',h_now[0,0].numpy()),
            ('ownership',take),
        ):
            tape[key].append(value)
        return (reference if take else proposed),loc,h_now,extra

    current.step = act
    try:
        session = w['owner'].Session(job,w['native'],w['create'],w['wrapper'],guard,charge,current)
        while not session.done():
            i = len(session.rows)
            if cutoff is not None and i<=cutoff:
                assert session.steps==int(parent['counts'][:i].sum())
                assert same(session.packet(),parent['states'][i])
                if i:
                    assert same(session.previous,parent['actions'][i-1])
                    assert same(session.digests[-1],parent['hold_sha256'][i-1])
            _,hd = session.step(owner=int(cutoff is not None and i>=cutoff))
            if cutoff is not None and i<cutoff:
                assert same(hd,parent['hold_sha256'][i])
        a = session.arrays()
        assert session.result()['complete'] and steps==session.steps==int(a['native_counts'].sum())
        compact = dict(states=a['states'],actions=a['actions'],flags=a['end_flags'],
                       counts=a['native_counts'],poses=a['poses'],last_pose=a['next_poses'][-1],
                       goal=session.goal,scene=np.array(session.scene),initial=session.initial,
                       final=a['final_native_integration'],hold_sha256=np.asarray(session.digests),
                       **{key:np.asarray(value) for key,value in tape.items()})
        emit_record(P.OUT/f'{name}_{arm}.npz',compact)
    except BaseException:
        if session is not None:
            np.savez(P.OUT/f'{name}_{arm}_partial.npz',steps=np.int64(steps),packet=session.packet(),
                     states=np.asarray([r[0] for r in session.rows]),actions=np.asarray([r[1] for r in session.rows]),
                     integration=w['owner'].E.N.K.R.integration(session.env))
        raise
    finally:
        current.step = native_step
        if session is not None:
            session.close()
    return compact


def check(name, arm, a, cutoff, parent, job, current, old, t):
    n = len(a['states'])
    spec = job['initial_contract']
    assert a['states'].shape==(n,120) and a['states'].dtype==np.float32 and 0<n<=234
    assert C.hash_bytes(a['states'][0].tobytes())==spec['initial120_sha256']
    assert C.hash_bytes(a['initial'].tobytes())==spec['integration_sha256']
    assert a['scene'].item()==spec['scene_sha256'] and np.array_equal(a['goal'],spec['goal_xy'])
    assert a['hold_sha256'].shape==(n,32) and a['final'].shape==a['initial'].shape
    assert np.isfinite(a['final']).all() and np.isfinite(a['last_pose']).all()
    assert same(a['states'][1:,117:119],a['actions'][:-1])
    assert a['counts'].min()>0 and a['counts'].max()<=100 and int(a['counts'].sum())<=23334
    assert not a['flags'][:-1].any() and a['flags'][-1].sum()==1
    if cutoff is not None:
        assert n>cutoff and same(a['states'][cutoff],parent['states'][cutoff])
        for key in ('states','actions','flags','counts','poses','hold_sha256','current_carry','old_carry'):
            assert same(a[key][:cutoff],parent[key][:cutoff]),(name,arm,key)
        gate = P.read(P.OUT/f'{name}_{arm}_gate.json')
        ca,oa = a['current_action'][cutoff],a['old_action'][cutoff]
        assert gate==dict(decision=cutoff,physics=int(a['counts'][:cutoff].sum()),prefix_bitwise=True,
                          same_live_history_action_diff=not same(ca,oa),current=ca.tolist(),old=oa.tolist())
    current.reset_noise()
    old.reset_noise()
    h_now = h_old = None
    with t.no_grad():
        for i,x in enumerate(a['states']):
            obs = t.from_numpy(x[None])
            now,_,h_now,_ = current.step(obs,h_now)
            before,_,h_old,_ = old.step(obs,h_old)
            take = cutoff is not None and i>=cutoff
            assert same(a['current_action'][i],now[0].numpy()) and same(a['old_action'][i],before[0].numpy())
            assert same(a['current_carry'][i],h_now[0,0].numpy()) and same(a['old_carry'][i],h_old[0,0].numpy())
            assert bool(a['ownership'][i])==take
            assert same(a['actions'][i],(before if take else now)[0].numpy())
    collision,goal,timeout = map(bool,a['flags'][-1])
    # At takeover both policies see the exact same prefix; a later along-branch action
    # difference alone does not prove that the first handoff action separated.
    changed = 0 if cutoff is None else sum(not same(a['current_action'][i],a['old_action'][i]) for i in range(cutoff,n))
    path = P.OUT/f'{name}_{arm}.npz'
    return dict(id=name,arm=arm,cutoff=cutoff,changed=changed,goal=goal,collision=collision,timeout=timeout,
                safe=goal and not collision and not timeout, physics=int(a['counts'].sum()),
                remaining_m=float(np.linalg.norm(a['last_pose'][:2]-a['goal'])),sha256=P.sha(path.read_bytes()))


def run(mode,end):
    import t786_learner as L
    inputs = P.load_locked()
    old, current = L.make_actor(), L.make_actor()
    old.sample = current.sample = False
    checkpoint = L.torch.load(P.ROOT/inputs['checkpoint']['path'],map_location='cpu',weights_only=False)
    assert checkpoint['base']==inputs['base_actor']['sha256']
    weights = checkpoint['adapters']
    L.set_adapters(current,weights)
    assert checkpoint['policy_hash']==current.phash()
    contract, archived = prepare_contract(inputs,old,L)
    worst = io.BytesIO()
    np.savez(worst,states=np.zeros((234,120),'f4'),commands=np.zeros((234,6),'f4'),
             carries=np.zeros((234,128),'f8'),witness=np.zeros((234,32),'u1'),
             flags=np.zeros((234,5),'u1'),poses=np.zeros((234,3),'f8'),
             integration=np.zeros((2,203),'f8'),allowance=np.zeros(16384,'u1'))
    assert worst.tell()<=P.SLOT
    C.DOC = C.OUT = P.OUT
    C.requests = lambda:[(name,None) for name in P.TASKS]
    main = mode=='main'
    launched = False
    rows = []
    first = None
    replay = None
    try:
        if main:
            P.save(P.OUT/'INPUT_CONTRACT.json',contract)
            Native.start(0,end)
            launched = True
            assert [Native.collect(i,weights,True) for i in range(2)]==['ZERO_STEP_PASS']*2
            assert time.time()<end-150
            P.save(P.OUT/'PREFLIGHT.json',dict(state='PASS',native_reset_checks=2,physics=0,
                   cap_per_episode=23334,record_bound=worst.tell(),checkpoint=inputs['checkpoint']))
        else:
            assert P.read(P.OUT/'PREFLIGHT.json')['state']=='PASS'
            assert P.read(P.OUT/'INPUT_CONTRACT.json')==contract
        for name in P.TASKS:
            job = contract['tasks'][name]['job']
            left = collect(name,'current',weights,old,None,None,end) if main else load(P.OUT/f'{name}_current.npz')
            current_result = check(name,'current',left,None,None,job,current,old,L.torch)
            cutoff = cut_point(left,archived[name])
            reference_result = None
            if cutoff is not None:
                right = (collect(name,'takeover',weights,old,cutoff,left,end) if main
                         else load(P.OUT/f'{name}_takeover.npz'))
                reference_result = check(name,'takeover',right,cutoff,left,job,current,old,L.torch)
                if first is None and reference_result['changed'] and reference_result['safe'] and not current_result['safe']:
                    first = (name,cutoff,left,right)
            else:
                assert not (P.OUT/f'{name}_takeover.npz').exists()
            rows.append(dict(id=name,current=current_result,takeover=reference_result))
        if first is not None:
            name,cutoff,left,right = first
            rr = (collect(name,'exact',weights,old,cutoff,left,end) if main else load(P.OUT/f'{name}_exact.npz'))
            replay = check(name,'exact',rr,cutoff,left,contract['tasks'][name]['job'],current,old,L.torch)
            replay['exact'] = rr.keys()==right.keys() and all(same(rr[k],right[k]) for k in right)
        else:
            assert not list(P.OUT.glob('*_exact.npz'))
    finally:
        if launched:
            assert Native.close()==os.getpid()
    episodes = [arm for row in rows for arm in (row['current'],row['takeover']) if arm is not None]
    if replay:
        episodes.append(replay)
    physics = sum(r['physics'] for r in episodes)
    assert len(episodes)<=5 and physics<=116670 and len(list(P.OUT.glob('*.npz')))==len(episodes)
    result = dict(rows=rows,replay=replay,confirmed=replay['id'] if replay and replay['exact'] else None,
                  native=len(episodes),physics=physics,commands=4+len(episodes),optimizer=0,
                  audit_native=0,heldout_used_for_diagnosis=False)
    if not main:
        assert P.read(P.OUT/'main.json')==result
    P.save(P.OUT/(mode+'.json'),result)


def entry():
    mode = sys.argv[1]
    assert __debug__ and mode in ('main','audit')
    assert P.UNITS[mode] in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    a = P.read(P.DOC/'AUTHORIZATION.json')
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    assert a['units']==P.UNITS and a['optimizer']==0 and time.time()<end<=a['absolute_end']
    assert a['user_source']==P.APPROVAL and P.UNITS[mode] in P.read(P.NIGHT/'REGISTERED_UNITS.json')['units']
    with (P.RUNS/'.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='main':
            P.OUT.mkdir()
        P.save(P.OUT/(mode+'_start.json'),dict(pid=os.getpid(),epoch=time.time(),end=end))
        try:
            run(mode,end)
        except BaseException:
            (P.OUT/(mode+'_failure.txt')).write_text(traceback.format_exc())
            raise


if __name__=='__main__':
    entry()
