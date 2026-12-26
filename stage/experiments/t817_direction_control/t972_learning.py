"""Analytic finite path for unranked heads. Ranked training inherited without modification."""
import numpy as np
from t952_trial import fixed,read,write
from t969_analysis import ARMS,LOC,split_metrics,calibrate,stats
import t971_learning as original
from t971_learning import CONFIG,features,kernel,analytic,gpu_verify
RUN=fixed.RUNS/'t972_finite'
CHECKS=[]

def train(K,y,rank,guard,cold):
    if rank:return original.train(K,y,rank,guard,cold)
    guard()
    k=K[:128];safe=y>=.05;target=(y-.05)/.05;mu=target.mean(0)
    assert target.shape==(128,4) and safe.any() and not safe.all()
    m=k+CONFIG['ridge']*np.eye(len(k));b=target-mu
    fixed_point=np.linalg.solve(m,b)
    rates=np.geomspace(CONFIG['alpha0'],CONFIG['alpha1'],CONFIG['steps'])
    products=np.r_[1.,np.cumprod(1-rates)]
    path=(1-products[:,None,None])*fixed_point
    history=path[:-1];a=path[-1]
    assert np.max(abs(m@fixed_point-b))<=1.e-10
    assert np.max(abs(m@a-(1-products[-1])*b))<=1.e-10
    if cold:
        # Independently reconstruct every finite iterate using the actual update order.
        inv=np.linalg.solve(m,np.eye(len(k)));v=np.zeros_like(a);err=0.
        for i,eta in enumerate(rates):
            if i%16==0:guard()
            v-=eta*(inv@((k@v+mu-target)+CONFIG['ridge']*v))
            err=max(err,float(np.max(abs(v-path[i+1]))))
        assert err<=1.e-10
        dv=np.abs(v-fixed_point)
        p=.05*(1+(K@v+mu));canonical=.05*(1+(K@a+mu))
        np.testing.assert_allclose(p,canonical,rtol=0,atol=1.e-10)
        CHECKS.append(dict(rho=float(products[-1]),max_iteration_error=err,
            max_prediction_diff_m=float(np.max(abs(p-canonical))),
            old_mismatch=int((dv>1.e-10).sum()),old_max=float(dv.max()),
            finite_residual=float(np.max(abs(m@a-(1-products[-1])*b))),prediction=p))
    scores=K@a+mu
    assert np.isfinite(scores).all()
    losses=[];leaders=[]
    for i,coef in enumerate(history):
        if i%32==0:guard()
        z=k@coef+mu
        r,_=analytic(z,safe)
        losses.append([float(np.mean((z-target)**2)),r])
        leaders.append(int(np.where(safe,-np.inf,z).argmax()))
    final_rank,_=analytic(scores[:128],safe)
    model=dict(coef=a.tolist(),mean=mu.tolist(),rank=False,trace=losses,leaders=leaders,
        train_rank=final_rank,train_mse=float(np.mean((scores[:128]-target)**2)))
    return model,.05*(1+scores),history

def evaluate(out,d,record,cold,guard):
    CHECKS.clear()
    report=record['analysis']
    if not report['passed']:
        return dict(passed=False,reason='STRUCTURE_GATE',gate=report['gate'],fits=0,updates=0)
    roots=record['data']['roots'];keys=sorted(roots)
    assert keys==[f'P{i:03d}'+tag for i in range(128) for tag in 'ab']
    packets=[];truth=[];hits=[];layouts=[]
    for i,k in enumerate(keys):
        guard()
        sl,no=LOC[i+(768 if cold else 0)];ep=out/'measure'/f'slot{sl}'/str(no)
        r=read(ep/'DONE.json')
        assert r['key']==k and r['arm']==ARMS[3 if cold else 0] and fixed.sha(ep/'trace.npz')==r['hashes']['trace.npz']
        with np.load(ep/'trace.npz',allow_pickle=False) as f:packets.append(f['states'][:3].copy())
        ar=[roots[k]['arms'][a] for a in ARMS]
        truth.append([0. if a['hit'] else min(.25,max(0.,a['full_min'])) for a in ar])
        hits.append([bool(a['hit']) for a in ar]);layouts.append(roots[k]['layout'])
        assert [v>=.05 for v in truth[-1]]==[a['clear'] for a in ar]
        assert d['cards'][k]['split']==('fit' if i<128 else 'calibrate' if i<192 else 'test')
    y=np.array(truth);hit=np.array(hits);layouts=np.array(layouts)
    yt=y[192:];feasible=(yt>=.05).any(1)
    opp=np.array([report['pairs'][f'P{i:03d}']['opposite'] for i in range(96,128)])
    nf=int(feasible.sum());denom=dict(pairs=32,opposite=int(opp.sum()),feasible=nf,none=64-nf,
        unsafe=int((yt<.05).sum()),safe=int((yt>=.05).sum()),contacts=int(hit[192:].sum()))
    models={};cal={};metrics={};groups={};details={};batches=[];retained={}
    for view in ['ordered','minimum']:
        x=np.stack([features(v,view=='ordered') for v in packets])
        assert x.shape==(256,177 if view=='ordered' else 107)
        K,scale=kernel(x)
        if cold:
            import math
            kk=np.array([[math.dist(u,v)**2 for v in x[:128]] for u in x])
            s=np.median(kk[:128][kk[:128]>0])
            np.testing.assert_allclose(np.exp(-kk/s),K,atol=1.e-12,rtol=0)
        for rank in [False,True]:
            name=view+('_rank' if rank else '_mse')
            model,m,h=train(K,y[:128],rank,guard,cold)
            models[name]=dict(**model,scale=scale)
            batches.append((x,scale,y[:128],model,h,m))
            q,cs=calibrate(y[128:192],m[128:192],np.ones((64,4)),cold)
            if cold and not rank:
                v=CHECKS[-1].pop('prediction')
                cut,_=calibrate(y[128:192],v[128:192],np.ones((64,4)),True)
                assert abs(cut-q)<1.e-10
                assert np.array_equal(v[192:]-cut>=.05,m[192:]-q>=.05)
                assert np.array_equal(v[192:]>=.05,m[192:]>=.05)
                CHECKS[-1].update(head=name,cut_diff_m=abs(cut-q),same_decisions=True)
            controlling=[]
            for j,val in enumerate(cs):
                if q==val:
                    for i in (128+2*j,129+2*j):
                        for a in range(4):
                            if max(0.,float(m[i,a]-y[i,a]))==q:
                                controlling.append([keys[i],ARMS[a],float(y[i,a]),float(m[i,a])])
            assert controlling
            cal[name]=dict(q_m=q,scores=cs,at_cut=controlling,pred=m[:192].tolist())
            for tag,pred in [(name+'_raw',m[192:]),(name,m[192:]-q)]:
                metrics[tag],details[tag]=stats(yt,pred,hit[192:],opp,cold)
                groups[tag]=split_metrics(yt,pred,hit[192:],layouts[192:],cold)
                retained[tag]=((yt>=.05)&(pred>=.05)).any(1)
                for key in ('miss','contact_miss','false_release','retained'):
                    assert groups[tag]['all'][key]==metrics[tag][key]
    fa=retained['ordered_mse'];fb=retained['ordered_rank']
    counts=np.stack([v.reshape(32,2).sum(1) for v in (feasible,fa,fb)],axis=1)
    indices=np.random.default_rng(971).integers(0,32,(CONFIG['bootstrap'],32))
    sums=counts[indices].sum(1);valid=sums[:,0]>0
    delta=(sums[valid,2]-sums[valid,1])/sums[valid,0]
    ci=np.quantile(delta,[.025,.975]).tolist()
    if cold:
        gpu=read(RUN/'predict/GPU.json')
        if gpu['enabled']:assert gpu['iterations']==2048 and gpu['bootstrap']==10000
        assert np.array_equal(counts[:,2],details['ordered_rank']['pair_retained'])
        assert np.array_equal(counts[:,1],details['ordered_mse']['pair_retained'])
    else:write(RUN/'predict/GPU.json',gpu_verify(batches,indices,counts,guard))
    a=metrics['ordered_mse'];b=metrics['ordered_rank'];g=groups['ordered_rank']
    gate=dict(structure=True,control_zero=a['miss']==0,zero_miss=b['miss']==0,
        zero_contact_miss=b['contact_miss']==0,no_false_release=b['false_release']==0,
        retention=5*b['retained']>=4*nf,brake=4*g['brake']['retained']>=3*g['brake']['roots'],
        drive=4*g['drive']['retained']>=3*g['drive']['roots'],gain=b['retained']>a['retained'])
    return dict(gate=gate,passed=all(gate.values()),denom=denom,metrics=metrics,groups=groups,keys=keys,
        calibration=cal,models=models,fits=4,updates=1024,analytical_paths=2,finite_steps=512,actor_updates=0,truth=truth,contacts=hits,
        details=details,counts=counts.tolist(),gain_ci=ci,valid=int(valid.sum()),
        added=np.array(keys[192:])[fb&~fa].tolist(),lost=np.array(keys[192:])[fa&~fb].tolist())

