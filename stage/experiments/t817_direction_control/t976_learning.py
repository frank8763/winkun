"""T976. Fit one restricted common direction on top of the masked clearance loss.
No action selector, post-hoc threshold search, policy optimizer or execution hook.
"""
import math
import numpy as np
from t952_trial import read,write
from t969_analysis import stats,split_metrics,ARMS
from t971_learning import features,kernel
from t973_learning import motion
from t974_learning import read_data,solve,gpu_check
from t975_learning import thresholds,independent,classify

CONFIG=dict(steps=0,solves=10,ridge=.1,release=1100,bootstrap=10000,seed=976,
            cut=.05,rank=32,weights=[0,1],anchor=[0.,.1])
CUT=.05


def shadow_fit(K,target):
    """Independent positive-definite solve of the original masked regressions."""
    A=np.zeros((128,8));mu=np.empty(8)
    for j in range(8):
        col=target[:,j];rows=np.flatnonzero(np.isfinite(col))
        mu[j]=math.fsum(col[rows])/len(rows)
        m=K[np.ix_(rows,rows)]+np.eye(len(rows))*.1
        chol=np.linalg.cholesky(m)
        A[rows,j]=np.linalg.solve(chol.T,np.linalg.solve(chol,col[rows]-mu[j]))
    return A,mu


def objective(K,A,mu,labels,flag,gamma):
    fit=K@A+mu
    penalty=.1*float(np.sum(A*(K@A)))
    squared=float(np.nansum((fit-labels)**2))
    state=fit.reshape(-1,4,2).min(2).max(1)
    aux=float(np.sum((state-.1*flag)**2))
    return np.array([squared,penalty,aux,squared+penalty+gamma*aux])


def fit(K,parts,cold):
    assert K.shape==(256,128) and parts.shape==(128,4,2)
    G=K[:128]
    assert np.array_equal(G,G.T)
    raw,heads,err,_=solve(K,parts,False)
    A=np.zeros((128,8));mu=np.empty(8)
    for h in heads:
        j=2*h['arm']+h['segment']
        A[h['rows'],j]=h['alpha'];mu[j]=h['mean']
    np.testing.assert_allclose(raw.reshape(256,8),K@A+mu,atol=1.e-11,rtol=0)
    y=parts.reshape(128,8)
    c=np.isfinite(y).sum(1)
    assert np.min(c)>=4 and np.max(c)<=8
    event=np.fmin(parts[:,:,0],parts[:,:,1]).max(1)>=CUT
    s=raw[:128].min(2).max(1)
    if cold:
        B,m0=shadow_fit(G,y)
        np.testing.assert_allclose(A,B,atol=1.e-10,rtol=0)
        f=G@B+m0
        # This term includes the actual mask, residuals, and RKHS penalty.
        linear=np.nansum(f-y,axis=1)+.1*B.sum(1)
        assert np.max(abs(linear))<1.e-10
        best=f.reshape(-1,4,2).min(2).max(1)
        independent_labels=np.array([any(a>=.05 and np.isfinite(b) and b>=.05 for a,b in x) for x in parts])
        assert np.array_equal(independent_labels,event)
    outputs={}
    for gamma,name in [(0,'control'),(1,'joint')]:
        w=c+gamma
        delta=np.linalg.solve(G+np.diag(.8/w),gamma*(.10*event-s)/w)
        coef=A+delta[:,None]
        shift=K@delta
        pred=(K@coef+mu).reshape(-1,4,2)
        np.testing.assert_allclose(pred,raw+shift[:,None,None],rtol=0,atol=1.e-10)
        assert np.isfinite(pred).all() and (gamma or np.count_nonzero(delta)==0)
        start=objective(G,A,mu,y,event,gamma)
        finish=objective(G,coef,mu,y,event,gamma)
        assert finish[-1]<=start[-1]+1e-10
        other=None
        if cold:
            # Solve the unreduced stationarity condition, ordering by sample.
            weights=np.array([sum(math.isfinite(v) for v in row)+gamma for row in y])
            mat=weights[:,None]*G+.8*np.eye(128)
            rhs=gamma*(.10*independent_labels-best)-linear
            inc=np.linalg.solve(mat,rhs)
            np.testing.assert_allclose(inc,delta,rtol=0,atol=1e-10)
            other=(K@B+m0+(K@inc)[:,None]).reshape(-1,4,2)
            np.testing.assert_allclose(other,pred,rtol=0,atol=1.e-10)
            np.testing.assert_allclose(objective(G,B+inc[:,None],m0,y,independent_labels,gamma),finish,rtol=0,atol=1.e-10)
            expected=float((G@inc)@rhs)
            assert abs(start[-1]-finish[-1]-expected)<1.e-10
        model=[dict(arm=j//2,segment=j%2,rows=list(range(128)),alpha=coef[:,j].tolist(),mean=float(mu[j])) for j in range(8)]
        outputs[name]=(pred,model,other,dict(shift_m=shift.tolist(),increment=delta.tolist(),
            objective_before=start.tolist(),objective_after=finish.tolist(),normal_error=err))
    return outputs


def synthetic():
    x=np.arange(256.)[:,None];K=np.exp(-((x-x[:128].T)/4)**2)
    t=np.full((128,4,2),.07);t[::2,:]=.03;t[::3,1,1]=np.nan
    t[::3,1,0]=0.
    b=fit(K,t,True)
    a,u=[b[k][0] for k in ('control','joint')]
    assert np.max(abs(u-a))>1e-4
    np.testing.assert_allclose(np.diff(a.min(2),axis=1),np.diff(u.min(2),axis=1),rtol=0,atol=1e-10)
    K[128:]=0.
    assert np.array_equal(fit(K,t,False)['joint'][0][:128],u[:128])
    return dict(independent_normal_equations=True,censored=True,unchanged_differences=True,heldout_isolated=True)


def evaluate(out,d,record,cold,guard):
    report=record['analysis']
    if not report['passed']:return dict(passed=False,reason='STRUCTURE_GATE',gate=report['gate'],fits=0,actor_updates=0)
    h,parts,hits,stops,layouts,keys=read_data(out,d,record,cold,guard)
    observed=np.isfinite(parts[:,:,1]);y=np.fmin(parts[:,:,0],parts[:,:,1])
    valid=observed[:128].sum(0)
    if not valid.all():return dict(passed=False,reason='NO_CONTINUATION',counts=valid.tolist(),fits=0,actor_updates=0)
    x=np.stack([features(a,True) for a in h])
    K0,s=kernel(x);vel=np.stack([motion(a,True) for a in h])
    dist=((vel[:128:2]-vel[1:128:2])**2).sum(1)
    if np.count_nonzero(dist)<32:return dict(passed=False,reason='MOTION_SCALE',fits=0,actor_updates=0)
    scale=float(np.median(dist[dist>0]));xp=np.hstack([x/np.sqrt(s),vel/np.sqrt(scale)])
    K=np.exp(-((xp[:,None]-xp[None,:128])**2).sum(2))
    if cold:
        direct=np.array([[math.dist(u,v)**2 for v in vel[:128]] for u in vel])
        np.testing.assert_allclose(K,K0*np.exp(-direct/scale),atol=1.e-12,rtol=0)
    guard()
    trained=fit(K,parts[:128].copy(),cold)
    yt=y[192:];safe=yt>=CUT;hit=hits[192:];feasible=safe.any(1)
    opp=np.array([report['pairs'][f'P{i:03d}']['opposite'] for i in range(96,128)])
    early=parts[192:,:,0]<CUT;late=(~safe)&~early
    den=dict(pairs=32,feasible=int(feasible.sum()),none=int((~feasible).sum()),opposite=int(opp.sum()),
        unsafe=int((~safe).sum()),contacts=int(hit.sum()),safe=int(safe.sum()),stopped=int(stops[192:].sum()),
        early=int(early.sum()),late=int(late.sum()))
    models={};cal={};metrics={};details={};groups={};kept={};upper={};batches=[]
    for name,(pred,heads,other,aux) in trained.items():
        guard()
        m=pred.min(2)
        models[name]=dict(**aux,heads=heads,predicted_segments=pred.tolist())
        batches.append((pred,heads))
        yc=y[128:192];mc=m[128:192]
        q=thresholds(yc,mc)
        assert not (classify(mc,q)['event']&(yc<CUT)).any()
        if cold:
            assert q==independent(yc,mc)
            check=other.min(2)
            alt=independent(yc,check[128:192])
            for tag in ['raw','event']:
                assert np.array_equal(classify(m[128:],q)[tag],classify(check[128:],alt)[tag])
        cal[name]=dict(threshold=q['event'],pair_max=q['pair_unsafe'],
                       raw_miss=int(((yc<CUT)&(mc>=CUT)).sum()),unsafe=int((yc<CUT).sum()))
        raw=m[192:];scores,ranking=stats(yt,raw,hit,opp,cold)
        top=float(raw[~safe].max())
        best=np.where(safe,raw,-np.inf).max(1)
        upper[name]=dict(max_unsafe=top,separated=int((best>top).sum()),upper=int(((best>=CUT)&(best>top)).sum()))
        for kind,tag in [('raw',name+'_raw'),('event',name)]:
            opened=classify(raw,q)[kind]
            g=split_metrics(yt,opened.astype(float),hit,layouts[192:],cold)
            groups[tag]=g
            keep=(opened&safe).any(1);kept[tag]=keep
            bad=opened&~safe
            misses=[dict(key=keys[192+i],arm=ARMS[j],truth=float(yt[i,j]),score=float(raw[i,j]),
               contact=bool(hit[i,j]),stopped=bool(stops[192+i,j]),segment='early' if early[i,j] else 'late')
               for i,j in np.argwhere(bad)]
            metrics[tag]=dict(**g['all'],early_miss=int((bad&early).sum()),late_miss=int((bad&late).sum()),
                parked_miss=int((bad&stops[192:]).sum()),pair_miss=int(bad.reshape(32,8).any(1).sum()),
                safe_rejected=int((safe&~opened).sum()),raw_rmse_cm=scores['rmse_cm'],pair_correct=scores['pair_correct'])
            details[tag]=dict(opened=opened.tolist(),kept=keep.tolist(),misses=misses,choices=ranking['choice'])
            assert len(misses)==g['all']['miss'] and int(keep.sum())==g['all']['retained']
            if not bad.any():assert keep.sum()<=upper[name]['upper']
    assert details['control']['choices']==details['joint']['choices']
    ma,mb=kept['control'],kept['joint']
    counts=np.stack([v.reshape(32,2).sum(1) for v in (feasible,ma,mb)],axis=1)
    idx=np.random.default_rng(976).integers(0,32,(10000,32))
    total=counts[idx].sum(1);total=total[total[:,0]>0]
    ci=np.quantile((total[:,2]-total[:,1])/total[:,0],[.025,.975]).tolist()
    if not cold:write(out/'predict/GPU.json',gpu_check(xp,batches,idx,counts,guard))
    else:
        gpu=read(out/'predict/GPU.json')
        if gpu['enabled']:assert gpu['outputs']==16 and gpu['bootstrap']==10000
    a,b=metrics['control'],metrics['joint'];g=groups['joint']
    gate=dict(control_zero=a['miss']==0,zero_miss=b['miss']==0,zero_contact=b['contact_miss']==0,
        zero_parked=b['parked_miss']==0,no_false_release=b['false_release']==0,retention=5*b['retained']>=4*den['feasible'],
        brake=4*g['brake']['retained']>=3*g['brake']['feasible'],drive=4*g['drive']['retained']>=3*g['drive']['feasible'],
        gain=b['retained']>a['retained'],separation=upper['joint']['separated']>upper['control']['separated'])
    return dict(passed=all(gate.values()),gate=gate,denom=den,ceiling=upper,metrics=metrics,groups=groups,
        observed_by_arm=[z.sum(0).tolist() for z in (observed[:128],observed[128:192],observed[192:])],
        details=details,calibration=cal,models=models,truth=y.tolist(),contacts=hits.tolist(),keys=keys,fits=2,solves=10,
        base_scale=s,motion_scale=scale,actor_updates=0,added=np.array(keys[192:])[mb&~ma].tolist(),
        lost=np.array(keys[192:])[ma&~mb].tolist(),counts=counts.tolist(),gain_ci=ci,valid=len(total))
