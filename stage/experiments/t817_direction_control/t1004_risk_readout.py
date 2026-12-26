"""Bounded residual readout over frozen T998 states. No neural weight updates."""
import math

import numpy as np

import t1002_probe as memory
from t996_trace import unpack
from t999_head import vector,scalar

N=192
ROUNDS=12
DELTA=.05
LAM=.1
CLIP_FEATURE=3.
CLIP_RESIDUAL=.10
EPS=1.e-12
TOL=1.e-8
MODES=('state','history')
NAMES=('state','history','bounded','zero')
SIDES=('front','rear')
SEED=2026121605


def scaled(h,train_ix,cold):
    x=h[train_ix]
    if cold:
        mean=np.array([math.fsum(col)/len(x) for col in x.T])
        scale=np.array([math.sqrt(math.fsum(float(d)**2 for d in col)/len(x)) for col in (x-mean).T])
    else:
        mean=np.mean(x,axis=0)
        scale=np.sqrt(np.mean((x-mean)**2,axis=0))
    scale=np.maximum(scale,1.e-6)
    z=(h-mean)/scale
    return np.clip(z,-CLIP_FEATURE,CLIP_FEATURE),mean,scale,np.max(abs(z),axis=1)


def fit(x,y,cold,guard):
    assert x.shape==(len(y),24) and len(y)>=24
    b=np.zeros(x.shape[1],dtype=np.float64)
    alpha=LAM*len(x)
    if cold:
        import torch as T
        x,y,b=map(T.from_numpy,(x,y,b))
        ridge=math.sqrt(alpha)*T.eye(x.shape[1],dtype=x.dtype)
        target_padding=T.zeros(x.shape[1],dtype=x.dtype)
        for _ in range(ROUNDS):
            guard()
            weight=(1.+((x@b-y)/DELTA).square()).rsqrt()
            scale=weight.sqrt()
            augmented=T.cat((x*scale[:,None],ridge),dim=0)
            target=T.cat((y*scale,target_padding))
            b=T.linalg.lstsq(augmented,target,driver='gels').solution
        return b.numpy()
    penalty=alpha*np.eye(x.shape[1])
    for _ in range(ROUNDS):
        guard()
        weight=1./np.hypot(1.,(x@b-y)/DELTA)
        b=np.linalg.solve(x.T@(x*weight[:,None])+penalty,x.T@(weight*y))
    return b


def predictions(train,test,archive,earlier,cold,guard):
    import torch as T
    T.set_num_threads(1)
    T.use_deterministic_algorithms(True)
    old,old_cmd=memory.arrays(train)
    new,new_cmd=memory.arrays(test)
    label=memory.physical(train,cold)
    meta=memory.physical(test,cold)
    idx=np.arange(N)
    by={side:{name:np.full(N,np.nan) for name in NAMES} for side in SIDES}
    caps={side:{name:np.full(N,np.nan) for name in ('features','residual','limit')} for side in SIDES}
    baseline=np.full(N,np.nan)
    earlier_weights={(row['side'],row['fold']):row for row in earlier
                     if row['task']=='risk' and row['name']=='history_h'}
    assert len(earlier_weights)==12
    weights=[]
    for fold,g in enumerate(archive['folds']):
        guard()
        tr=np.flatnonzero(idx//4%6!=fold)
        te=np.flatnonzero(idx//4%6==fold)
        assert g['fold']==fold and g['train']==tr.tolist() and g['test']==te.tolist()
        for mode in MODES:
            m=archive['models'].index(mode)
            p=unpack(archive['final'][fold*len(archive['models'])+m])
            def outputs(x,u):
                return (scalar(p,x,u,mode,'cpu') if cold else vector(p,x,u,mode))[0]
            fixed_new=outputs(new[te],new_cmd[te])
            fixed_old=outputs(old,old_cmd)
            np.testing.assert_allclose(fixed_old[te],np.asarray(archive['endpoints'][m])[te],atol=1.e-10,rtol=0.)
            for side in SIDES:
                by[side][mode][te]=fixed_new[:,0]-fixed_new[:,1]
                by[side]['zero'][te]=0.
            if mode=='history':
                old_h=memory.memory(p,old,cold)[0]
                new_h=memory.memory(p,new[te],cold)[0]
                old_error=label['delta']-(fixed_old[:,0]-fixed_old[:,1])
        for person,side in enumerate(SIDES):
            pp=tr[(label['side'][tr]==person)&label['valid'][tr]]
            left,right=label['left'][pp],label['right'][pp]
            fit_ix=np.unique(np.r_[left,right])
            assert (fit_ix//4%6!=fold).all() and len(pp)>=12
            assert len(fit_ix)==2*len(pp)
            prior=earlier_weights[(person,fold)]
            assert prior['train']==pp.tolist()
            prior_coef=np.asarray(prior['coef'],dtype=np.float64)
            assert prior_coef.shape==(24,) and np.isfinite(prior_coef).all()
            tt=te[meta['side'][te]==person]
            a_ix=np.searchsorted(te,meta['left'][tt])
            b_ix=np.searchsorted(te,meta['right'][tt])
            assert np.array_equal(te[a_ix],meta['left'][tt]) and np.array_equal(te[b_ix],meta['right'][tt])
            diff=new_h[b_ix]-new_h[a_ix]
            if cold:
                baseline[tt]=[math.fsum(row*prior_coef) for row in diff]
            else:
                baseline[tt]=diff@prior_coef
            a,mean,sd,_=scaled(old_h,fit_ix,cold)
            left_h,right_h=a[left],a[right]
            design=np.concatenate((left_h,right_h,(right_h-left_h)/2))
            target=np.concatenate((old_error[left],old_error[right],(old_error[right]-old_error[left])/2))
            coef=fit(design,target,cold,guard)
            z=(new_h-mean)/sd
            delta=np.clip(z,-CLIP_FEATURE,CLIP_FEATURE)@coef
            raw=by[side]['history'][te]+np.clip(delta,-CLIP_RESIDUAL,CLIP_RESIDUAL)
            by[side]['bounded'][te]=np.clip(raw,-1.,1.)
            caps[side]['features'][te]=np.max(abs(z),axis=1)
            caps[side]['residual'][te]=delta
            caps[side]['limit'][te]=raw
            weights.append(dict(fold=fold,side=side,edges=pp.tolist(),inputs=fit_ix.tolist(),
                                mean=mean.tolist(),scale=sd.tolist(),coefficients=coef.tolist()))
    assert len(weights)==12
    assert all(np.isfinite(a).all() for mapping in (by,caps) for row in mapping.values() for a in row.values())
    assert np.isfinite(baseline).all()
    return by,caps,weights,meta,baseline


def detail(ids,meta,outputs,draws,cold):
    if not len(ids):
        return {}
    family=(ids//4)
    groups=sorted(set(family.tolist()))
    left,right=meta['left'][ids],meta['right'][ids]
    target=meta['risk'][ids]
    obs=meta['delta']
    all_entries={}
    errors={}
    hits={}
    for name,out in outputs.items():
        pred=(out[right]-out[left])/2
        good=(abs(out)>EPS)&(out*obs>0.)
        full=ids[good[left]&good[right]].tolist()
        if cold:
            full=[int(i) for i,u,v in zip(ids,left,right,strict=True)
                  if abs(out[u])>EPS and abs(out[v])>EPS and out[u]*obs[u]>0. and out[v]*obs[v]>0.]
        err=abs(pred-target)
        errors[name]=err
        hits[name]=set(full)
        summed=math.fsum(v*v for v in err)
        sse={str(f):math.fsum(v*v for v in err[family==f]) for f in groups}
        largest_sse=max(sse.values())
        highest=min(g for g in groups if largest_sse-sse[str(g)]<=EPS*max(largest_sse,EPS))
        max_error=float(err.max())
        worst_id=int(ids[err>=max_error-EPS].min())
        ymed=float(np.median(abs(target)))
        yrms=float(np.sqrt(np.mean(target**2)))
        all_entries[name]=dict(n=len(ids),layouts=len(groups),correct=int(np.sum((abs(pred)>EPS)&(pred*target>0.))),
                       both=len(full),both_ids=full,mae=float(np.mean(err)),rmse=float(np.sqrt(np.mean(err**2))),
                       reference_rms=yrms,amplitude_rms_ratio=float(np.sqrt(np.mean(pred**2))/yrms) if yrms>EPS else None,
                       amplitude_median_ratio=float(np.median(abs(pred))/ymed) if ymed>EPS else None,
                       median_error=float(np.median(err)),p95_error=float(np.percentile(err,95)),max_error=max_error,
                       max_error_id=worst_id,max_sse_layout=highest,
                       max_sse_share=largest_sse/summed if summed>0. else 0.,
                       error_by_layout=sse)
    diff=errors['bounded']-errors['history']
    if cold:
        counts=np.array([sum(int(x==g) for x in family) for g in range(48)])
        sums=np.array([math.fsum(float(y) for x,y in zip(family,diff,strict=True) if x==g) for g in range(48)])
    else:
        counts=np.bincount(family,minlength=48)
        sums=np.bincount(family,weights=diff,minlength=48)
    count=counts[draws].sum(1)
    valid=count>0
    improvement=sums[draws[valid]].sum(1)/count[valid]
    leave={str(g):math.fsum(diff[family!=g])/int(np.count_nonzero(family!=g))
           for g in groups if np.any(family!=g)}
    same=hits['history']&hits['bounded']
    return dict(arms=all_entries,ci=np.percentile(improvement,[2.5,97.5]).tolist(),bootstrap_n=int(valid.sum()),
                leave_one_layout=leave,kept=sorted(same),lost=sorted(hits['history']-same),
                gained=sorted(hits['bounded']-same),ids=ids.tolist())


def decision(reverse,same):
    if not reverse or not same:
        return dict(sufficient=False)
    r,b=reverse['arms']['bounded'],reverse['arms']['history']
    sr,sb=same['arms']['bounded'],same['arms']['history']
    amp=r['amplitude_rms_ratio'];amp_ref=b['amplitude_rms_ratio']
    med=r['amplitude_median_ratio'];med_ref=b['amplitude_median_ratio']
    checks=dict(sufficient=min(r['layouts'],sr['layouts'])>=8 and min(r['n'],sr['n'])>=12,
        reverse_direction=4*r['correct']>=3*r['n'],reverse_both=r['both']>b['both'],
        rms_amplitude=amp is not None and .5<=amp<=1.5 and abs(1.-amp)<=abs(1.-amp_ref),
        median_amplitude=med is not None and .35<=med<=1.65 and abs(1.-med)<=abs(1.-med_ref),
        rmse=r['rmse']<=b['rmse'],reverse_ci=reverse['ci'][1]<0.,
        concentration=r['max_sse_share']<=.25,
        layout_sensitivity=bool(reverse['leave_one_layout']) and max(reverse['leave_one_layout'].values())<0.,
        same_both=sr['both']>=sb['both'],same_retention=10*len(same['kept'])>=9*sb['both'],
        same_error=sr['mae']<=sb['mae'])
    return checks


def prior_metrics(ids, meta, baseline, native, draws, cold):
    if not len(ids):
        return {}
    target=meta['risk']
    signed=(native[meta['right']]-native[meta['left']])/2
    result=memory.metrics(ids,target,{'old_probe':baseline,'frozen_history':signed,'zero':np.zeros(N)},draws,cold)
    err=abs(baseline[ids]-target[ids])
    result['old_probe'].update(median_error=float(np.median(err)),max_error=float(np.max(err)),
                               p95_error=float(np.percentile(err,95)))
    return result


def run(train,test,model,earlier,cold,guard):
    by,caps,weights,meta,baseline=predictions(train,test,model,earlier,cold,guard)
    a={}
    rng=np.random.default_rng(SEED)
    draws=rng.integers(0,48,size=(2000,48))
    for person,side in enumerate(SIDES):
        guard()
        ids=np.flatnonzero(meta['side']==person)
        active=ids[meta['valid'][ids]]
        reverse=np.intersect1d(meta['reverse'],active)
        same=np.intersect1d(meta['same'],active)
        inactive={}
        for i in np.setdiff1d(ids,active):
            p,q=[test[j] for j in (meta['left'][i],meta['right'][i])]
            inactive[str(i)]=dict(prefix=bool(min(p['prefix'],q['prefix'])<.05),
                                  weak=bool(min(abs(meta['delta'][meta['left'][i]]),abs(meta['delta'][meta['right'][i]]))<.01))
            assert any(inactive[str(i)].values())
        arms=by[side]
        rev=detail(reverse,meta,arms,draws,cold)
        sam=detail(same,meta,arms,draws,cold)
        gate=decision(rev,sam)
        low=[i for i,x in enumerate(test) if x['safe']==[True,False]]
        low_summary={str(center):dict(ids=[i for i in low if test[i]['center']==center],
             **{k:[i for i in low if test[i]['center']==center and v[i]<-EPS] for k,v in arms.items()})
             for center in (True,False)}
        cap=caps[side]
        reference={name:prior_metrics(rows,meta,baseline,arms['history'],draws,cold)
                   for name,rows in (('all',active),('reverse',reverse),('same',same))}
        a[side]=dict(reverse=rev,same=sam,checks=gate,passed=all(gate.values()),ineligible=inactive,
            low=low_summary,raw_n=len(ids),active_n=len(active),old_probe=reference,
            clipped_features=int(np.sum(cap['features']>CLIP_FEATURE+EPS)),
            clipped_residual=int(np.sum(abs(cap['residual'])>CLIP_RESIDUAL+EPS)),
            clipped_limit=int(np.sum(abs(cap['limit'])>1.+EPS)))
        assert len(ids)==96 and len(active)==len(reverse)+len(same)
    return dict(summary=a,values={s:{k:a.tolist() for k,a in v.items()} for s,v in by.items()},
          old_probe=baseline.tolist(),
          preclip={s:{k:a.tolist() for k,a in v.items()} for s,v in caps.items()},
          weights=weights,labels={k:meta[k].tolist() for k in ('delta','risk','left','right','reverse','same')},
          solves=len(weights)*ROUNDS,actor_updates=0,optimizer_steps=0,physical=0,missing=0)


def compare(a,b):
    def walk(x,y):
        if isinstance(x,float):
            diff=abs(x-y)
            assert diff<=TOL,(x,y,diff)
            return diff
        if isinstance(x,list):
            assert len(x)==len(y)
            return max((walk(v,w) for v,w in zip(x,y,strict=True)),default=0.)
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            return max((walk(v,y[k]) for k,v in x.items()),default=0.)
        assert x==y,(x,y)
        return 0.
    for side in SIDES:
        for name in NAMES:
            u,v=[np.asarray(p['values'][side][name]) for p in (a,b)]
            assert np.array_equal(np.where(abs(u)>EPS,np.sign(u),0),np.where(abs(v)>EPS,np.sign(v),0))
    u,v=[np.asarray(p['old_probe']) for p in (a,b)]
    assert np.array_equal(np.where(abs(u)>EPS,np.sign(u),0),np.where(abs(v)>EPS,np.sign(v),0))
    return walk(a,b)
