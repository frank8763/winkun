"""T969. Read-only post-audit accounting and pre-specified ranking conflicts. No model fitting."""
import numpy as np
import fcntl,os,collections,math,sys,json
from pathlib import Path
import t952_trial as q
D=q.base.DOC;R=q.fixed.RUNS;raw=R/'t969_scale';out=R/'t969_report'
read=q.read;write=q.write
names=['brake_minus','brake_plus','drive_minus','drive_plus']

def partition(y,m,s,lower,group,feasible,threshold=.05):
    safe=y>=threshold
    valid=group&feasible
    raw=(safe&(m>=threshold)).any(1)
    keep=(safe&(lower>=threshold)).any(1)
    assert (s>0).all() and (lower<=m).all() and np.all(~keep|raw)
    # No scan or fitted cutoff. Count pairwise conflicts against all unsafe branches.
    z=(m-threshold)/s
    unsafe=z[~safe]
    floor=np.where(safe,z,-np.inf).max(1)
    collision=(floor[:,None]<=unsafe[None,:]).any(1) if unsafe.size else np.zeros(len(m),bool)
    tight=np.any(np.abs(floor[:,None]-unsafe[None,:])<1.e-12,axis=1) if unsafe.size else np.zeros(len(m),bool)
    cap=valid&raw&~collision
    n=lambda x:int((x&valid).sum())
    rec=dict(feasible=int(valid.sum()),raw_lost=n(~raw),added_rejection=n(raw&~keep),retained=n(keep),
         conflict=n(collision),union_rejected=n(~raw|collision),bound=int(cap.sum()),near_tie=n(tight))
    assert rec['raw_lost']+rec['added_rejection']+rec['retained']==rec['feasible']
    assert rec['union_rejected']+rec['bound']==rec['feasible']
    if not ((lower>=threshold)&~safe).any(): assert rec['retained']<=rec['bound']
    return rec

def checked():
    assert q.fixed.base.service.startticks(892276)!='36243610'
    assert q.fixed.sha(D/'T969_SCALE_AUTHORIZATION.json')=='286ca74430357a8783cdc9f7680c65a60378ce651fd7bfc94acd8acc43e07ab8'
    auth=read(D/'T969_SCALE_AUTHORIZATION.json');q.leases.verify_inputs(auth)
    q.t.check_receipt(raw/'LOCAL_READBACK.json')
    assert not list(raw.rglob('FAIL*'))
    starts=[read(p) for p in raw.rglob('START.json')]
    assert len(starts)==23 and all(q.fixed.base.service.startticks(r['pid'])!=r['ticks'] for r in starts)
    assert all(r['auth']==q.fixed.sha(D/'T969_SCALE_AUTHORIZATION.json') for r in starts)
    assert read(raw/'zero/RESULT.json')==read(raw/'verify/RESULT.json')
    rows=read(raw/'measure/RESULT.json');assert len(rows)==1024
    au=read(raw/'audit/RESULT.json');score=read(raw/'score/RESULT.json')
    assert au['state']=='AUDIT_PASS' and au['quality'] and q.fixed.sha(raw/'score/RESULT.json')==au['score_sha']
    pr=read(raw/'review/RESULT.json')
    assert pr==read(raw/'predict/RESULT.json') and pr['passed']==all(pr['gate'].values())
    assert sum(r['steps'] for r in rows)==au['physics'] and au['missing']==0
    assert sum(r['decisions'] for r in rows)==au['decisions']
    assert len({(r['arm'],r['key']) for r in rows})==1024
    ledger=collections.Counter(r['outcome'] for r in rows)
    assert ledger['collision']+ledger['timeout']==1024
    counts=dict(trajectories=1024,contacts=ledger['collision'],censored=ledger['timeout'],stopped=sum(r['stopped_hit'] for r in rows),
        full_clear=sum(r['outcome']=='timeout' and r['min_gap']>=.05 for r in rows),post_clear=sum(r['clear'] for r in au['arms'].values()),
        steps=au['physics'],decisions=au['decisions'],checked_frames=au['geometry_rechecked'],missing=0,boundary=0,arrived=0)
    slots=[read(raw/f'measure/slot{i}/END.json') for i in range(16)]
    state=dict(starts=len(starts),workers=16,sampling=read(raw/'measure/SAMPLING.json'),wait_s=sum(w['wait'] for w in slots),
        worker_seconds=[w['seconds'] for w in slots],seconds={role:read(raw/role/'END.json')['seconds'] for role in auth['roles'] if role!='close'},
        gpu=read(raw/'predict/GPU.json'),receipt_count=len(read(raw/'LOCAL_READBACK.json')['members']))
    keys=pr['keys'][192:];assert all(auth['cards'][k]['split']=='test' for k in keys)
    roots=score['data']['roots'];labels=score['analysis']['labels']
    truth=np.array(pr['truth'][192:]);hits=np.array(pr['contacts'][192:])
    groups=np.array([labels[k]['category'] for k in keys])
    layouts=np.array([roots[k]['layout'] for k in keys]);safe=truth>=.05;can=safe.any(1)
    mu=np.array(pr['details']['raw']['pred']);scales=np.array(pr['scales'])
    gap=pr['calibration']['fixed_cut_m'];quant=pr['calibration']['adaptive_q']
    methods=dict(fixed=(np.ones_like(mu),gap),adaptive=(scales,quant))
    tests={};cases=[];accepted={}
    for mode,(s,coef) in methods.items():
        lower=np.array(pr['details'][mode]['pred'])
        assert np.array_equal(lower,mu-coef*s)
        rows_by_group={}
        for tag in ['all','drive','brake','both','neither','flank','cross_front','cross_back']:
            mask=np.ones(64,bool) if tag=='all' else (layouts==tag)|(groups==tag)
            val=partition(truth,mu,s,lower,mask,can)
            stats=pr['groups'][mode][tag]
            assert (val['retained'],val['feasible'])==(stats['retained'],stats['feasible'])
            rows_by_group[tag]=val
        accepted[mode]=safe&(lower>=.05)
        err=(~safe)&(lower>=.05)
        assert err.sum()==pr['metrics'][mode]['miss']
        tests[mode]=dict(strata=rows_by_group,misses=[dict(key=keys[i],arm=names[j],hit=bool(hits[i,j]),
           measured_cm=truth[i,j]*100,lower_cm=lower[i,j]*100) for i,j in zip(*np.nonzero(err))])
    for i,k in enumerate(keys):
        arms=[roots[k]['arms'][name] for name in names]
        yy=[0. if a['hit'] else max(0.,min(.25,min(a['gap']))) for a in arms]
        assert yy==truth[i].tolist()
        cases.append(dict(key=k,layout=str(layouts[i]),demand=str(groups[i]),prefix_cm=100*min(a['pre_gap'] for a in arms),
            measured_cm=(100*truth[i]).tolist(),raw_cm=(100*mu[i]).tolist(),margin_cm=(100*scales[i]*quant).tolist(),
            kept={k:bool(v[i].any()) for k,v in accepted.items()}))
    a=accepted['fixed'].any(1);b=accepted['adaptive'].any(1)
    change=dict(gained=[keys[i] for i in np.flatnonzero(b&~a)],lost=[keys[i] for i in np.flatnonzero(a&~b)],
        common=int((a&b).sum()),lost_both=int((can&~a&~b).sum()))
    assert len(change['gained'])-len(change['lost'])==pr['metrics']['adaptive']['retained']-pr['metrics']['fixed']['retained']
    return dict(counts=counts,run=state,tests=tests,change=change,cases=cases,
        passed=pr['passed'],gate=pr['gate'],denom=pr['denom'],metrics=pr['metrics'],groups=pr['groups'],
        interval=pr['interval'],fixed_cm=gap*100,q=quant,arms=au['arms'],sample=au['groups'])
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);q.cal.resource()
        info=checked();out.mkdir();write(out/'CHECK.json',info)
        print(info['counts'],info['run'],info['metrics'],info['gate'],info['change'],info['interval'])
        for name,block in info['tests'].items():print(name,block)

