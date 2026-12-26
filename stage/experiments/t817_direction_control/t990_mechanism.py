"""No fitting, reranking or simulator. Decompose timing and common-mode errors."""
from pathlib import Path
import math,fcntl
import numpy as np
import t990_readback as src
from t990_readback import OUT,REPORT,guard,fixed,t,read,write,R,D,E,plan
ROOT=R/'t990_evidence'
FOLD=R/'t991_memory'

def dist(seq):
    a=np.asarray(seq,dtype=float)
    return dict(min=float(a.min()),median=float(np.median(a)),max=float(a.max()),n=int(a.size))

def collect():
    t.check_receipt(REPORT/'LOCAL_READBACK.json')
    a,score,_=src.prior()
    info=read(REPORT/'DETAIL.json')
    measured=a['analysis']['support']
    assert info['eligible']==measured['eligible']
    data=score['rows']
    records={(r['key'],r['arm']):r for r in data}
    cards=read(src.AUTH)['cards']
    packet=[];samples=[]
    for j in range(96):
        guard()
        k=f'L{j:02d}'
        c=records[k,'center']
        with np.load(fixed.ROOT/c['source']/'trace.npz',allow_pickle=False) as z:
            packet.append(z['states'][:6].astype(float))
        if (k,'drive_a') not in records:
            samples.append(dict(key=k,missing=True))
            continue
        v,w=[records[k,'drive_'+name] for name in 'ab']
        delta=v['cost']-w['cost']
        branches=[v,w]
        assert [v['cost'],w['cost']]==a['analysis']['table'][j]['drive']['cost']
        minside=lambda r:int(np.argmin(r['gap'][:2]))
        samples.append(dict(key=k,missing=False,family=j//2,period='fast' if j%2 else 'slow',
                delta=delta,active=v['prefix_min']>=.05 and abs(delta)>=.01,sign=measured['signs'][j],
                prefix=v['prefix_min'],center=c['clear'],safe=[r['clear'] for r in branches],
                center_min_mm=min(c['gap'])*1000,branch_min_mm=[r['future_min']*1000 for r in branches],
                center_side=minside(c),both_in_band=[max(r['gap'][:2])<.10 for r in branches],
                side=[minside(r) for r in branches],cost=[r['cost'] for r in branches],
                reached=[r['goal'] for r in branches],contact=[r['contact'] for r in branches],
                actions=[r['action'] for r in branches],crossings=cards[k]['crossings']))
    def table(q):
        rows=[s for s in q if not s['missing']]
        return dict(n=len(q),observed=len(rows),valid=sum(r['prefix']>=.05 for r in rows),
            active=sum(r['active'] for r in rows),small_better=sum(r['sign']==-1 for r in rows),
            large_better=sum(r['sign']==1 for r in rows),both_zero=sum(r['cost']==[0.,0.] for r in rows),
            both_one=sum(r['cost']==[1.,1.] for r in rows),both_bands=sum(sum(r['both_in_band']) for r in rows),
            switches=sum(sum(r['safe'])==1 for r in rows),
            rescue=sum(not r['center'] and any(r['safe']) for r in rows),
            lost=sum(r['center'] and not all(r['safe']) for r in rows),
            center_safe=sum(r['center'] for r in rows),front_nearest=sum(r['center_side']==0 for r in rows),
            branch_safe=[sum(r['safe'][b] for r in rows) for b in range(2)],
            crossings=[dist([r['crossings'][j] for r in rows]) for j in range(2)] if rows else None)
    groups={name:table(q) for name,q in [('all',samples),('slow',samples[::2]),('fast',samples[1::2])]}
    assert groups['all']['switches']==info['safety_flips'] and groups['all']['active']==info['active']
    p=[]
    for i in range(48):
        u,v=samples[2*i:2*i+2]
        if u['missing'] or v['missing']:continue
        x,y=packet[2*i:2*i+2]
        d=np.abs(x-y)
        f=info['families'][i]
        assert f['current_mae']==d[-1,:48].mean() and f['history_max']==d[1:5,:48].max()
        p.append(dict(family=i,mae_m=f['current_mae']*6,peak_m=d[-1,:48].max()*6,
            history_peak_m=f['history_max']*6,body=d[-1,48:57].max(),previous=d[-1,117:119].max(),
            command=np.abs(np.array(u['actions'])-np.array(v['actions'])).max(),
            signed=[u['delta'],v['delta']],active=[u['active'],v['active']],switch=[sum(r['safe'])==1 for r in [u,v]]))
    counts=[sum(sum(r['active'])==j for r in p) for j in range(3)]
    assert counts[2]==info['both_active']
    return dict(samples=samples,groups=groups,paired=p,activity=counts,available=len(p),observations={
        k:dist([r[k] for r in p]) for k in ('mae_m','peak_m','history_peak_m','body','previous','command')},
        reverse=info['reverse_ids'],informative=measured['informative'],eligible=info['eligible'],
        source=fixed.sha(OUT/'score/RESULT.json'),actor_updates=0,extra_physics=0,extra_fit=0)

def decomposition(data):
    import t991_memory as m
    t.check_receipt(FOLD/'LOCAL_READBACK.json')
    audit=read(FOLD/'audit/RESULT.json');v=read(FOLD/'estimate/RESULT.json')
    assert audit['state']=='AUDIT_PASS' and audit['sha']==fixed.sha(FOLD/'estimate/RESULT.json')
    assert audit['passed']==all(audit['gate'].values()) and audit['coverage']['reverse_families']==data['reverse']
    assert v['arms']==list(m.ARMS) and v['actor_updates']==audit['actor_updates']==0
    assert [q[0] for q in v['order']]==[s['key'] for s in data['samples']]
    y=np.array([q['signed'] for q in data['paired']]);active=np.array([q['active'] for q in data['paired']])
    flips=np.array([q['switch'] for q in data['paired']])
    assert np.all(active[flips]) or np.all(np.abs(y[flips])>0.)
    def parts(val):return val.mean(1),np.diff(val,axis=1)[:,0]/2
    baseline,temporal=parts(y)
    out={}
    rev=data['reverse']
    rms=lambda z:float(np.sqrt(np.mean(np.square(z))))
    for name,flat in zip(v['arms'],v['prediction'],strict=True):
        pred=np.array(flat).reshape(48,2)
        avg,change=parts(pred)
        e=pred-y
        observed=v['metrics'][name]
        both=[j for j in rev if all(pred[j]*y[j]>0) and min(abs(pred[j]))>1e-12]
        assert both==observed['reverse']['families']
        mean_sq=float(np.mean((avg-baseline)**2))
        time_sq=float(np.mean((change-temporal)**2))
        assert abs(mean_sq+time_sq-observed['rmse']**2)<1e-13
        assert abs(math.fsum(float(x)**2 for x in e.ravel())/96-time_sq-mean_sq)<1e-13
        hits=(pred*y>0)&(abs(pred)>1.e-12)
        assert int(hits[active].sum())==observed['direction']['correct']
        out[name]=dict(mse_common=mean_sq,mse_timing=time_sq,rms_pred_timing=rms(change),
            timing_hits_on_reverse=int(np.sum((change[rev]*temporal[rev]>0)&(abs(change[rev])>1e-12))),
            reverse_same_sign=int(np.sum(np.prod(pred[rev],1)>0)),double_correct=len(both),
            changed_hits=int(hits[flips].sum()),changed_n=int(flips.sum()),
            larger=int((pred>1.e-12).sum()),smaller=int((pred< -1.e-12).sum()),
            delta_range=[float(pred.min()),float(pred.max())])
    return dict(actual_common_rms=rms(baseline),actual_timing_rms=rms(temporal),metrics=out,
                source=audit['sha'],no_new_fit=True)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not ROOT.exists() and not src.s.cal.resource()['overlap']
        x=collect()
        if x['eligible']:x['decomposition']=decomposition(x)
        ROOT.mkdir();write(ROOT/'MECHANISM.json',x)
        print({k:v for k,v in x.items() if k not in ('samples','paired')})
