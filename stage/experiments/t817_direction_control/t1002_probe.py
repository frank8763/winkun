"""Frozen representations, paired old-layout readouts and untouched new-layout tests."""
import math
import numpy as np
from t999_head import EDGES, vector, scalar
from t996_trace import unpack
from t986_memory import KEYS

N = 192
MODES = ('state','history')
PROBES = ('scan_now','scan_history','body_history','actor_state',
          'state_h','state_rate','state_shuffled','history_h','history_rate','history_shuffled')
SEED = 2026121602
EPS = 1.e-12
TOL = 1.e-8


def memory(params, x, cold):
    if cold:
        import torch as T
        with T.no_grad(),T.random.fork_rng(devices=[]):
            encoder,cell=T.nn.Linear(59,32).double(),T.nn.GRUCell(32,24).double()
            for t,v in zip([*encoder.parameters(),*cell.parameters()],params[:6],strict=True):
                t.copy_(T.as_tensor(v))
            x=T.from_numpy(x)
            h=None
            for i,frame in enumerate(x.unbind(1)):
                h=cell(encoder(frame).tanh(),h)
                if i==3: h_prior=h
            return h.numpy(),2.5*(h-h_prior).numpy()
    w,b,wi,wh,bi,bh=params[:6]
    z=np.tanh(x@w.T+b)
    h=np.zeros((len(x),24))
    def sigmoid(s):
        return 1./(1.+np.exp(-s))
    for i in range(6):
        ir,iz,ic=np.split(z[:,i]@wi.T+bi,3,-1)
        hr,hz,hc=np.split(h@wh.T+bh,3,-1)
        p=np.tanh(ic+sigmoid(ir+hr)*hc)
        h=p+sigmoid(iz+hz)*(h-p)
        if i==3: h_prior=h
    return h,(h-h_prior)/.4


def arrays(rows):
    raw=np.stack([r['x'] for r in rows]).astype(np.float64)
    assert raw.shape==(N,6,120)
    x=np.concatenate((1.-raw[:,:,:48],raw[:,:,48:57],raw[:,:,117:119]),-1)
    assert np.isfinite(x).all()
    return x,np.array([r['actions'] for r in rows],dtype=np.float64)


def features(pack, families, actor, params, cold, guard):
    x,commands=pack
    assert x.shape==(N,6,59)
    scrambled=x.copy()
    for family in range(48):
        ix=slice(4*family,4*family+4)
        perm=np.random.default_rng(SEED+family).permutation(5)
        scrambled[ix,:5,:48]=x[ix,perm,:48]
    assert np.array_equal(x[:,5],scrambled[:,5])
    assert np.array_equal(x[:,:,48:],scrambled[:,:,48:])
    guard()
    result=dict(scan_now=x[:,5,:48],scan_history=x[:,:,:48].reshape(N,-1),
                body_history=x[:,:,48:].reshape(N,-1),actor_state=actor)
    head={}
    for name,par in params.items():
        guard()
        h,rate=memory(par,x,cold)
        _,shuffle=memory(par,scrambled,cold)
        result.update({f'{name}_h':h,f'{name}_rate':rate,f'{name}_shuffled':shuffle})
        method=scalar if cold else vector
        args=(par,x[families],commands[families],name)
        out,terms=method(*args,'cpu') if cold else method(*args)
        risk=out[:,0]-out[:,1]
        np.testing.assert_allclose(terms.sum(axis=1),risk,atol=1.e-10,rtol=0.)
        head[name]=dict(risk=risk,interaction=terms[:,1],endpoints=out)
    assert tuple(result)==PROBES
    return result,head


def pair_indices(cold):
    if cold:
        pairs=[(4*f+a,4*f+b) for f in range(48) for a,b in EDGES]
        lhs,rhs=np.asarray(pairs).T
    else:
        lhs,rhs=(np.asarray(EDGES)[None]+4*np.arange(48)[:,None,None]).reshape(-1,2).T
    return lhs,rhs


def physical(rows,cold):
    lhs,rhs=pair_indices(cold)
    pair=np.arange(N)
    side=pair%4//2
    times=np.array([r['crossing'] for r in rows])
    timing=times[rhs,side]-times[lhs,side]
    np.testing.assert_allclose(times[rhs,1-side],times[lhs,1-side],atol=1.e-9,rtol=0.)
    assert np.isfinite(timing).all() and (timing<0.).all()
    delta=np.array([r['cost'][0]-r['cost'][1] for r in rows])
    risk=(delta[rhs]-delta[lhs])/2
    prefix=np.array([r['prefix'] for r in rows])
    valid=(prefix[lhs]>=.05)&(prefix[rhs]>=.05)&(abs(delta[lhs])>=.01)&(abs(delta[rhs])>=.01)
    active=np.flatnonzero(valid)
    return dict(timing=timing,risk=risk,valid=valid,delta=delta,side=side,left=lhs,right=rhs,
                reverse=active[delta[lhs[active]]*delta[rhs[active]]<0.],
                same=active[delta[lhs[active]]*delta[rhs[active]]>0.])


def ridge(x,y,z,cold):
    assert x.shape[0]==len(y)>0 and x.shape[1]==z.shape[1]
    if cold:
        import torch as T
        x,y,z=map(T.from_numpy,(x,y,z))
        scale=(x.square().mean(0).sqrt()).clamp_min(1.e-6)
        v=x/scale
        design=T.cat([v,math.sqrt(.1*len(y))*T.eye(v.shape[1],dtype=v.dtype)])
        label=T.cat([y,T.zeros(v.shape[1],dtype=v.dtype)])
        weight=T.linalg.lstsq(design,label,driver='gels').solution
        return ((z/scale)@weight).numpy(),(weight/scale).numpy()
    scale=np.maximum(np.sqrt((x*x).mean(0)),1.e-6)
    v=x/scale
    lam=.1*len(y)
    # Solve in the smaller space while keeping the same objective.
    if v.shape[1] > len(y):
        w=v.T@np.linalg.solve(v@v.T+lam*np.eye(len(y)),y)
    else:
        w=np.linalg.solve(v.T@v+lam*np.eye(v.shape[1]),v.T@y)
    return ((z/scale)@w),w/scale


def bootstrap(ids, v, y, draws, cold):
    delta=(v-y)**2
    family=ids//4
    if cold:
        numerator=np.array([math.fsum(delta[family==f]) for f in range(48)])
        n=np.array([int(np.count_nonzero(family==f)) for f in range(48)])
    else:
        numerator=np.bincount(family,weights=delta,minlength=48)
        n=np.bincount(family,minlength=48)
    denom=n[draws].sum(1)
    nonempty=denom>0
    assert nonempty.any()
    return numerator[draws[nonempty]].sum(1)/denom[nonempty]


def metrics(ids, y, predictions, draws, cold):
    assert len(ids)>0
    yy=y[ids]
    mse={n:bootstrap(ids,p[ids],yy,draws,cold) for n,p in predictions.items()}
    baselines=set(predictions).intersection(
        ('zero','timing_mean','scan_now','scan_history','body_history','history_shuffled','timing_sign_control',
         'frozen_history','interaction_history'))
    out={}
    for n,p in predictions.items():
        v=p[ids]
        good=int(np.sum((abs(v)>EPS)&(v*yy>0.)))
        width=math.sqrt(float(np.mean(yy**2)))
        mean_error=float(np.sqrt(np.mean((v-yy)**2)))
        bands={k:np.percentile(mse[n]-mse[k],[2.5,97.5]).tolist() for k in sorted(baselines) if k!=n}
        better=(4*good>=3*len(ids) and mean_error<=.9*width and bands.get('zero',[0,0])[1]<0.)
        out[n]=dict(n=len(ids),correct=good,ties=int(np.sum(abs(v)<=EPS)),rmse=mean_error,
            target_rms=width,amplitude=float(np.sqrt(np.mean(v**2))),mse_difference_95=bands,
            bootstrap_draws=len(mse[n]),passed=bool(better))
    return out


def run(train,test,models,state,cold,guard):
    import torch as T
    T.set_num_threads(1)
    T.use_deterministic_algorithms(True)
    z0,z1=arrays(train),arrays(test)
    a0=memory(tuple(np.asarray(state[k],dtype=np.float64) for k in KEYS),z0[0],cold)[0]
    a1=memory(tuple(np.asarray(state[k],dtype=np.float64) for k in KEYS),z1[0],cold)[0]
    d0,d1=physical(train,cold),physical(test,cold)
    names=(*PROBES,'zero')
    predictions={q:{n:np.full(N,np.nan) for n in names} for q in ('timing','risk')}
    predictions['timing']['timing_sign_control']=np.full(N,np.nan)
    predictions['timing']['timing_mean']=np.full(N,np.nan)
    for by in predictions.values():
        by['zero'][:]=0.
    endpoints={m:{k:np.full(N,np.nan) for k in ('risk','interaction')} for m in MODES}
    weights=[]
    draws=np.random.default_rng(SEED+2).integers(0,48,size=(2000,48))
    control=np.random.default_rng(SEED+1).choice([-1,1],48)
    assert set(control)=={-1,1}
    ix=np.arange(N)
    for fold,f in enumerate(models['folds']):
        guard()
        holding=np.flatnonzero(ix//4%6==fold)
        fitting=np.flatnonzero(ix//4%6!=fold)
        assert f['fold']==fold and f['test']==holding.tolist() and f['train']==fitting.tolist()
        fit_params={n:unpack(models['final'][fold*len(models['models'])+models['models'].index(n)]) for n in MODES}
        u,fit_head=features(z0,holding,a0,fit_params,cold,guard)
        v,test_head=features(z1,holding,a1,fit_params,cold,guard)
        for mode in MODES:
            j=models['models'].index(mode)
            np.testing.assert_allclose(fit_head[mode]['endpoints'],np.asarray(models['endpoints'][j])[holding],atol=1.e-10,rtol=0.)
            for k in ('risk','interaction'):
                endpoints[mode][k][holding]=test_head[mode][k]
        for side in (0,1):
            tr=fitting[d0['side'][fitting]==side]
            te=holding[d1['side'][holding]==side]
            assert len(tr)==80 and len(te)==16
            for target in predictions:
                learn=tr if target=='timing' else tr[d0['valid'][tr]]
                train_y=d0[target][learn]
                assert len(train_y)>=8
                if target=='timing':
                    predictions[target]['timing_mean'][te]=math.fsum(train_y)/len(train_y)
                controls=('timing_sign_control',) if target=='timing' else ()
                for name in (*PROBES,*controls):
                    guard()
                    key='history_rate' if name in controls else name
                    x=u[key][d0['right'][learn]]-u[key][d0['left'][learn]]
                    z=v[key][d1['right'][te]]-v[key][d1['left'][te]]
                    labels=train_y*control[learn//4] if name in controls else train_y
                    y,coeff=ridge(x,labels,z,cold)
                    assert np.isfinite(y).all() and np.isfinite(coeff).all()
                    predictions[target][name][te]=y
                    weights.append(dict(task=target,side=side,fold=fold,name=name,train=learn.tolist(),coef=coeff.tolist()))
    for mode in MODES:
        for key in ('risk','interaction'):
            name=('frozen_' if key=='risk' else 'interaction_')+mode
            e=endpoints[mode][key]
            predictions['risk'][name]=(e[d1['right']]-e[d1['left']])/2
    coverage={}
    for side,name in enumerate(('front','rear')):
        a=np.flatnonzero(d1['side']==side)
        b=a[d1['valid'][a]]
        coverage[name]=dict(timing=a.tolist(),risk=b.tolist(),reverse=np.intersect1d(b,d1['reverse']).tolist(),
                            same=np.intersect1d(b,d1['same']).tolist())
    summary={}
    for side,groups in coverage.items():
        summary[side]={task:metrics(np.array(ids),d1['timing' if task=='timing' else 'risk'],
                                    predictions['timing' if task=='timing' else 'risk'],draws,cold)
                       for task,ids in groups.items() if ids}
    full={}
    for mode in MODES:
        full[mode]={}
        for k in ('risk','interaction'):
            v=endpoints[mode][k]
            correct=(abs(v)>EPS)&(v*d1['delta']>0.)
            reverse=d1['reverse']
            same=d1['same']
            low=[i for i,r in enumerate(test) if r['safe']==[True,False]]
            full[mode][k]=dict(reverse_both=int(sum(correct[d1['left'][reverse]]&correct[d1['right'][reverse]])),
                same_both=int(sum(correct[d1['left'][same]]&correct[d1['right'][same]])),
                low_only_correct=sum(bool(v[i]<-EPS) for i in low),low_only_n=len(low),
                reverse_n=len(reverse),same_n=len(same),
                rmse=float(np.sqrt(np.mean((v-d1['delta'])**2))))
    assert len(weights)==252<=336
    return dict(summary=summary,coverage=coverage,full=full,weights=weights,solves=len(weights),
                frozen_endpoints={m:{k:z.tolist() for k,z in v.items()} for m,v in endpoints.items()},
                prediction={k:{name:v.tolist() for name,v in preds.items()} for k,preds in predictions.items()},
                truth={k:d1[k].tolist() for k in ('delta','timing','risk')},
                train_rows=N,test_rows=N,actor_updates=0,optimizer_steps=0,physical=0,missing=0)


def compare(a,b):
    def walk(x,y):
        if isinstance(x,float):
            error=abs(x-y)
            assert error<=TOL,(x,y,error)
            return error
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            return max((walk(v,y[k]) for k,v in x.items()),default=0.)
        if isinstance(x,list):
            assert len(x)==len(y)
            return max((walk(v,w) for v,w in zip(x,y,strict=True)),default=0.)
        assert x==y,(x,y)
        return 0.
    for family in ('prediction','frozen_endpoints'):
        for key,arrs in a[family].items():
            for name,v in arrs.items():
                x,y=np.array(v),np.array(b[family][key][name])
                assert np.all(np.where(abs(x)>EPS,np.sign(x),0)==np.where(abs(y)>EPS,np.sign(y),0))
    return walk(a,b)
