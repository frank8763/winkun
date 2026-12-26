"""Summarise the locked five-way challenge after the last service exits."""
import fcntl
import numpy as np
from collections import Counter
import t905_panel as t
from t905_panel import base, fixed, eq, read, write, NAMES, ENVS, guard, Path

OUT=fixed.RUNS/'t905_report'
ARMS=eq.ARMS

def tally(table):
    counts={}
    pairs={}
    for arm in ARMS:
        counts[arm]={}
        pairs[arm]={}
        for env in ENVS:
            ref=[v[arm]['outcome'] for v in table[env]]
            cand=[v['initial']['outcome'] for v in table[env]]
            assert len(ref)==len(cand)==8
            assert set(ref)<={'arrival','collision','timeout','boundary'}
            counts[arm][env]={k:ref.count(k) for k in ('arrival','collision','timeout','boundary')}
            pairs[arm][env]=dict(gain=[i for i,(a,b) in enumerate(zip(cand,ref)) if a=='arrival' and b!='arrival'],
                                 loss=[i for i,(a,b) in enumerate(zip(cand,ref)) if b=='arrival' and a!='arrival'],
                                 collisions_delta=cand.count('collision')-ref.count('collision'),
                                 boundary=ref.count('boundary')+cand.count('boundary'))
        p=list(pairs[arm].values())
        pairs[arm]['noninferior_on_tasks']=all(not x['loss'] and x['collisions_delta']<=0 and not x['boundary'] for x in p)
        pairs[arm]['strict']=pairs[arm]['noninferior_on_tasks'] and any(x['gain'] for x in p)
    return dict(counts=counts,pairs=pairs)

def same(left,right):
    a,b=[fixed.ROOT/x['trace'] for x in (left,right)]
    with np.load(a) as x,np.load(b) as y:
        identical=set(x.files)==set(y.files) and all(x[k].dtype==y[k].dtype and x[k].shape==y[k].shape and x[k].tobytes()==y[k].tobytes() for k in x.files)
    return identical and fixed.sha(a.with_name('physics.f64'))==fixed.sha(b.with_name('physics.f64'))

def main():
    t.setup()
    guard()
    assert not OUT.exists()
    table={e:[{} for i in range(8)] for e in ENVS}
    steps=0
    files=[Path(__file__).resolve(),t.PROTOCOL,t.DESIGN,t.PRE/'LOCAL_READBACK.json',eq.SOURCE]
    base.window.small.checked_members(eq.SOURCE.parent/'LOCAL_READBACK.json')
    for idx,n in enumerate(NAMES):
        guard()
        a=t.check(n)
        run=base.BASE/n
        files.append(run/'LOCAL_READBACK.json')
        t.budget(steps,len(t.jobs(idx))*t.CAP)
        for i,r in enumerate(a['rows']):
            x=table[r['environment']][idx//2]
            assert r['arm'] not in x
            trace=run/f'roll_{i}/ep_00/trace.npz'
            with np.load(trace) as z:
                assert len(z['actions'])==len(z['states']) and z['counts'].sum()==r['steps']
                ray=z['states'][0,:48].astype(float).clip(0,1)*6.
                rad=np.hypot(.43,.395000001)
                span=np.maximum(0,np.lib.stride_tricks.sliding_window_view(ray,3).min(1)[7:39]-rad)
                c=float(np.clip((span[16:].mean()-span[:16].mean())/rad,-1,1))
                x[r['arm']]=dict(r,trace=base.pin(trace),first=z['actions'][0].tolist(),initial_space_difference=c)
            steps+=r['steps']
    assert steps<=t.BALANCE
    f=tally(read(eq.SOURCE)['table'])
    rev=tally(table)
    both={}
    for arm in ARMS:
        p=[x['pairs'][arm] for x in (f,rev)]
        both[arm]=all(x['noninferior_on_tasks'] for x in p) and any(x['strict'] for x in p)
    for env in ENVS:
        for row in table[env]:
            guard()
            for a in ARMS:row[a]['same_as_initial']=same(row[a],row['initial'])
    result=dict(state='CHECKED',measured=80,missing=0,steps=steps,invalid_prior=753894,total=753894+steps,
                remaining=t.BALANCE-steps,forward=f,reverse=rev,joint_advantage=both,table=table,remote_readback=False)
    OUT.mkdir()
    write(OUT/'CHECKED_RESULTS.json',result)
    t.receipt(files+[OUT/'CHECKED_RESULTS.json'],OUT/'LOCAL_READBACK.json')
    print(steps,rev['counts'],both,flush=True)

if __name__=='__main__':
    with (fixed.RUNS/'.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
