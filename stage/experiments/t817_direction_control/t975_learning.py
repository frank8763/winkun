"""One frozen split predictor. Two matched calibration rules. No optimizer or action selector."""
import math
import numpy as np
from t952_trial import base, fixed, read, write
from t969_analysis import ARMS, LOC as OLD, query_gpu, split_metrics, stats
from t970_analysis import LOC
from t971_learning import features
from t973_learning import motion, dataset

CONFIG=dict(frozen='T974/split',fits=0,updates=0,rank=32,cut=.05,bootstrap=10000,seed=975)
CUT=.05


def thresholds(y,m):
    assert y.shape==m.shape==(64,4) and np.isfinite(y).all() and np.isfinite(m).all()
    err=np.maximum(0.,(m-y).reshape(32,8).max(1))
    unsafe=np.where(y<CUT,m,-np.inf).reshape(32,8).max(1)
    return dict(numeric=float(err.max()),event=None if not np.isfinite(unsafe.max()) else float(unsafe.max()),
                pair_error=err.tolist(),pair_unsafe=[float(v) if np.isfinite(v) else None for v in unsafe])


def classify(m,cal):
    raw=m>=CUT
    event=raw.copy() if cal['event'] is None else raw & (m>cal['event'])
    numeric=m>=CUT+cal['numeric']
    assert np.all(~numeric|event) and np.all(~event|raw)
    return dict(raw=raw,numeric=numeric,event=event)


def independent(y,m):
    err=[];danger=[]
    for k in range(0,64,2):
        rows=[(float(y[i,j]),float(m[i,j])) for i in [k,k+1] for j in range(4)]
        err.append(max([0.]+[p-v for v,p in rows]))
        danger.append(max((p for v,p in rows if v<.05),default=None))
    return dict(numeric=max(err),event=max((a for a in danger if a is not None),default=None),
                pair_error=err,pair_unsafe=danger)


def synthetic():
    y=np.full((64,4),.06);m=y.copy();m[0,0]=.10
    c=thresholds(y,m)
    assert c==independent(y,m) and c['event'] is None
    assert classify(m,c)['event'].all() and classify(m,c)['numeric'].sum()==1
    y[-1]=[.04,.03,.02,0.];m[-1]=[.07,.071,.10,.02]
    c=thresholds(y,m);z=classify(m,c)
    assert c==independent(y,m) and c['event']==.10 and not z['event'].any()
    m[-1]=.04;c=thresholds(y,m)
    assert c==independent(y,m) and np.array_equal(classify(m,c)['event'],m>=CUT)
    m[0,1]=.05;m[0,2]=np.nextafter(.05,0.)
    assert classify(m,c)['event'][0].tolist()==[True,True,False,True]
    return dict(ties_rejected=True,empty_pair=True,all_fail=True,raw_equivalence=True)


def support(cold,guard):
    old=fixed.RUNS/'t974_segment'
    cards=read(base.DOC/'T974_SEGMENT_AUTHORIZATION.json')['cards']
    prefixes=[]
    for i in range(128):
        guard()
        key=f'P{i//2:03d}'+'ab'[i%2]
        assert cards[key]['split']=='fit'
        j=768+i if cold else i
        s,n=OLD[j];ep=old/'measure'/f'slot{s}'/str(n)
        a=read(ep/'DONE.json')
        assert a['key']==key and a['arm']==ARMS[j//256]
        assert fixed.sha(ep/'trace.npz')==a['hashes']['trace.npz']
        with np.load(ep/'trace.npz',allow_pickle=False) as f:prefixes.append(f['states'][:3].copy())
    saved=read(old/'review/RESULT.json')
    return np.stack(prefixes),saved['base_scale'],saved['motion_scale'],saved['models']['split']['heads']


def predict(h0,h,sc,vc,heads,cold,guard):
    both=np.concatenate([h0,h])
    x=np.stack([features(v,True) for v in both])
    vel=np.stack([motion(v,True) for v in both])
    assert sc>0 and vc>0 and x.shape==(256,177) and vel.shape==(256,96)
    xp=np.hstack([x/np.sqrt(sc),vel/np.sqrt(vc)])
    k=np.exp(-((xp[128:,None]-xp[None,:128])**2).sum(2))
    if cold:
        other=np.array([[math.exp(-math.dist(u,v)**2) for v in xp[:128]] for u in xp[128:]])
        np.testing.assert_allclose(k,other,rtol=0,atol=1e-12)
    pred=np.full((128,4,2),np.nan);check=pred.copy()
    for row in heads:
        guard()
        i,j=row['arm'],row['segment'];idx=row['rows'];w=row['alpha']
        assert len(idx)==len(w)==(80 if j else 128) and idx==sorted(set(idx)) and min(idx)>=0 and max(idx)<128
        pred[:,i,j]=k[:,idx]@np.array(w)+row['mean']
        if cold:
            check[:,i,j]=[math.fsum([row['mean']]+[float(a)*b for a,b in zip(r[idx],w)]) for r in other]
    assert len(heads)==8 and np.isfinite(pred).all()
    if cold:np.testing.assert_allclose(pred,check,atol=1.e-10,rtol=0)
    return xp,pred,check


def verify_gpu(xp,heads,pred,idx,counts,guard):
    meta=query_gpu()
    if not meta['enabled']:return meta
    import torch
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.15,0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    def dev(a):return torch.as_tensor(np.asarray(a),device='cuda')
    z=dev(xp)
    k=torch.exp(-torch.cdist(z[128:],z[:128],compute_mode='donot_use_mm_for_euclid_dist').square())
    err=0.
    for h in heads:
        guard()
        v=k[:,dev(h['rows'])]@dev(h['alpha'])+h['mean']
        err=max(err,float(np.max(abs(v.cpu().numpy()-pred[:,h['arm'],h['segment']]))))
    assert err<=1e-10 and np.array_equal(dev(counts)[dev(idx)].sum(1).cpu().numpy(),counts[idx].sum(1))
    return dict(**meta,outputs=8,max_error_m=err,device=torch.cuda.get_device_name(),
                bootstrap=len(idx),peak_bytes=torch.cuda.max_memory_allocated())


def evaluate(out,d,record,cold,guard):
    report=record['analysis']
    if not report['passed']:
        return dict(passed=False,reason='STRUCTURE_GATE',gate=report['gate'],fits=0,actor_updates=0)
    h0,sc,vc,heads=support(cold,guard)
    h,y,contacts,layouts,keys=dataset(out,record,LOC,128,d['cards'],cold,guard)
    xp,pred,check=predict(h0,h,sc,vc,heads,cold,guard)
    m=pred.min(2)
    cal=thresholds(y[:64],m[:64])
    opened=classify(m,cal)
    if cold:
        assert independent(y[:64],m[:64])==cal
        alt=check.min(2)
        alt_dec=classify(alt,independent(y[:64],alt[:64]))
        for name in opened:assert np.array_equal(alt_dec[name],opened[name])
    for name in ('numeric','event'):assert not (opened[name][:64]&(y[:64]<CUT)).any()
    rawcal=opened['raw'][:64]&(y[:64]<CUT)
    calibration=dict(**cal,unsafe=int((y[:64]<CUT).sum()),raw_miss=int(rawcal.sum()),
                     raw_pair_miss=int(rawcal.reshape(32,8).any(1).sum()))
    yt=y[64:];hit=contacts[64:];safe=yt>=CUT;ok=safe.any(1)
    opp=np.array([report['pairs'][f'P{i:03d}']['opposite'] for i in range(32,64)])
    roots=record['data']['roots']
    arms=[[roots[k]['arms'][a] for a in ARMS] for k in keys[64:]]
    parked=np.array([[a['stopped'] for a in row] for row in arms],dtype=bool)
    early=np.array([[min(a['pre_gap'],a['forced_min'])<.05 or (bool(a['hit']) and not a['continued'])
                    for a in row] for row in arms],dtype=bool)
    assert not (early&safe).any()
    den=dict(pairs=32,starts=64,feasible=int(ok.sum()),none=int((~ok).sum()),opposite=int(opp.sum()),
             safe=int(safe.sum()),unsafe=int((~safe).sum()),contacts=int(hit.sum()),parked=int(parked.sum()),
             early=int(early.sum()),late=int((~early&~safe).sum()))
    raw_stats,raw_detail=stats(yt,m[64:],hit,opp,cold)
    kept={};details={};groups={};metrics={}
    for name,masks in opened.items():
        take=masks[64:];kept[name]=(take&safe).any(1)
        # split_metrics only uses a >= 5 cm test. These indicators are NOT distances.
        groups[name]=split_metrics(yt,take.astype(float),hit,layouts[64:],cold)
        valid=groups[name]['all'];bad=take&~safe
        assert valid['retained']==int(kept[name].sum())
        if cold:
            for i,j in np.ndindex(64,4):
                v=m[64+i,j]
                ref=(v>=.05 if name=='raw' else v>=.05+cal['numeric'] if name=='numeric'
                     else v>=.05 and (cal['event'] is None or v>cal['event']))
                assert bool(ref)==bool(take[i,j])
        errors=[dict(key=keys[64+i],arm=ARMS[j],truth_m=float(yt[i,j]),score_m=float(m[64+i,j]),
                     contact=bool(hit[i,j]),parked=bool(parked[i,j]),segment='early' if early[i,j] else 'late')
                for i,j in np.argwhere(bad)]
        metrics[name]=dict(**valid,pair_miss=int(bad.reshape(32,8).any(1).sum()),
                           parked_miss=int((take&parked).sum()),early_miss=int((bad&early).sum()),
                           late_miss=int((bad&~early).sum()),safe_rejected=int((~take&safe).sum()))
        details[name]=dict(accepted=take.tolist(),retained=kept[name].tolist(),errors=errors)
    ma,mb=kept['numeric'],kept['event']
    counts=np.stack([a.reshape(32,2).sum(1) for a in (ok,ma,mb)],axis=1)
    idx=np.random.default_rng(975).integers(0,32,(10000,32))
    total=counts[idx].sum(1);total=total[total[:,0]>0]
    ci=np.quantile((total[:,2]-total[:,1])/total[:,0],[.025,.975]).tolist()
    if not cold:write(out/'predict/GPU.json',verify_gpu(xp,heads,pred,idx,counts,guard))
    else:
        gpu=read(out/'predict/GPU.json')
        if gpu['enabled']:assert gpu['outputs']==8 and gpu['bootstrap']==10000
    a=metrics['numeric'];b=metrics['event'];g=groups['event']
    gate=dict(control_zero=a['miss']==0,zero_miss=b['miss']==0,zero_contact=b['contact_miss']==0,
              zero_parked=b['parked_miss']==0,no_false_release=b['false_release']==0,
              retention=5*b['retained']>=4*den['feasible'],gain=b['retained']>a['retained'],
              **{s:4*g[s]['retained']>=3*g[s]['feasible'] for s in ('brake','drive')})
    raw=m[64:];hi=float(raw[~safe].max());possible=((raw>hi)&(raw>=CUT)&safe).any(1)
    diff=opened['raw'][64:]&~opened['event'][64:]
    return dict(passed=all(gate.values()),gate=gate,denom=den,metrics=metrics,groups=groups,
        details=details,calibration=calibration,raw_rmse_cm=raw_stats['rmse_cm'],pair_correct=raw_stats['pair_correct'],
        pair_correct_mask=raw_detail['pair_correct'],segments=pred.tolist(),truth=y.tolist(),contacts=contacts.tolist(),
        equivalent_to_raw=not bool(diff.any()),blocked_unsafe=int((diff&~safe).sum()),blocked_safe=int((diff&safe).sum()),
        lost_vs_raw=int((kept['raw']&~mb).sum()),ceiling=dict(max_unsafe=hi,upper=int(possible.sum())),
        added=np.array(keys[64:])[mb&~ma].tolist(),lost=np.array(keys[64:])[ma&~mb].tolist(),
        counts=counts.tolist(),gain_ci=ci,valid=len(total),keys=keys,actor_updates=0,fits=0,updates=0)

