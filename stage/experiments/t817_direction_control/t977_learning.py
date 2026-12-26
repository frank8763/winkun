"""T977. Fit action- and interval-specific auxiliary losses only while at risk."""
import math
import numpy as np
from t952_trial import read,write,base,fixed
from t969_analysis import stats,split_metrics,ARMS,LOC as OLD
from t970_analysis import LOC
from t971_learning import features,kernel
from t973_learning import motion,dataset
from t974_learning import segments,gpu_check
from t975_learning import thresholds,independent,classify
CONFIG=dict(steps=0,solves=16,ridge=.1,release=1100,bootstrap=10000,seed=977,
            cut=.05,rank=32,weights=[0,1],anchor=[0.,.1],mask='no earlier breach')
CUT=.05


def read_data(out,d,record,cold,guard):
    old=fixed.RUNS/'t976_feasible'
    split=read(base.DOC/'T976_FEASIBLE_AUTHORIZATION.json')['cards']
    packets=[];parts=[];hits=[];stops=[];layouts=[];keys=[]
    for root,data,loc,n,cards in [(old,read(old/'score/RESULT.json'),OLD,256,split),(out,record,LOC,128,d['cards'])]:
        h,y,c,l,k=dataset(root,data,loc,n,cards,cold,guard)
        packets.extend(h);hits.extend(c);layouts.extend(l)
        keys.extend([('fit_' if n==256 else '')+a for a in k])
        for i,key in enumerate(k):
            guard()
            pair=[];stationary=[]
            for j,arm in enumerate(ARMS):
                r=data['data']['roots'][key]['arms'][arm]
                stationary.append(r['stopped'])
                if cold:
                    s,z=loc[i+n*j];path=root/'measure'/f'slot{s}'/str(z)
                    v=read(path/'DONE.json');assert v['key']==key and v['arm']==arm
                    assert fixed.sha(path/'geometry.npy')==v['hashes']['geometry.npy']
                    dist=np.load(path/'geometry.npy',allow_pickle=False)[:,20:23].min(1)
                    assert len(dist)==v['steps']+1 and bool(v['contacts'])==c[i,j]
                    first=float(np.clip(min(dist[:1101]),0,.25))
                    last=float(np.clip(min(dist[1101:]),0,.25)) if len(dist)>1101 else np.nan
                    if c[i,j]:
                        if len(dist)>1101:last=0.
                        else:first=0.
                    cross=np.flatnonzero(dist<CUT)
                    tick=int(cross[0]) if len(cross) else v['steps'] if c[i,j] else None
                    assert (tick is None)==(y[i,j]>=CUT)
                    assert (tick is not None and tick<=1100)==(first<CUT)
                else:
                    first,last=segments(min(r['pre_gap'],r['forced_min']),r['continuation_min'],c[i,j])
                assert np.fmin(first,last)==y[i,j] and np.isfinite(last)==r['continued']
                pair.append([first,last])
            parts.append(pair);stops.append(stationary)
    return np.array(packets),np.array(parts),np.array(hits),np.array(stops),np.array(layouts),keys


def fit(K,parts,cold):
    assert K.shape==(256,128) and parts.shape==(128,4,2)
    risk=np.isfinite(parts)
    risk[:,:,1]&=parts[:,:,0]>=CUT
    assert risk[:,:,0].all() and np.isfinite(parts[:,:,0]).all()
    outputs={}
    for gamma,name in enumerate(('control','joint')):
        pred=np.zeros((256,4,2));other=np.zeros_like(pred);heads=[];counts=[];err=0.
        for a,t in np.ndindex(4,2):
            rows=np.flatnonzero(np.isfinite(parts[:,a,t]))
            y=parts[rows,a,t];b=risk[rows,a,t].astype(float)*gamma
            anchor=.10*(y>=CUT)
            mu=float(y.mean());z=(y+b*anchor)/(1+b)
            G=K[np.ix_(rows,rows)]
            M=G+np.diag(.1/(1+b))
            coef=np.linalg.solve(M,z-mu)
            err=max(err,float(np.max(abs(M@coef-(z-mu)))))
            pred[:,a,t]=K[:,rows]@coef+mu
            heads.append(dict(arm=a,segment=t,mean=mu,rows=rows.tolist(),alpha=coef.tolist()))
            counts.append(dict(observed=len(y),at_risk=int(risk[:,a,t].sum()),event=int((risk[:,a,t]&(parts[:,a,t]<CUT)).sum())))
            if cold:
                # Direct normal equation from uncombined residuals. No pseudo-target.
                flags=np.array([int(t==0 or parts[i,a,0]>=.05) for i in rows])
                q=np.array([0. if v<.05 else .1 for v in y])
                m0=math.fsum(y)/len(y)
                mat=G+gamma*flags[:,None]*G+.1*np.eye(len(rows))
                rhs=(y-m0)+gamma*flags*(q-m0)
                beta=np.linalg.solve(mat,rhs)
                np.testing.assert_allclose(coef,beta,atol=1e-10,rtol=0)
                other[:,a,t]=K[:,rows]@beta+m0
        if cold:np.testing.assert_allclose(pred,other,atol=1e-10,rtol=0)
        assert err<1e-10 and np.isfinite(pred).all()
        outputs[name]=(pred,heads,other,dict(normal_error=err,labels=counts))
    return outputs


def synthetic():
    x=np.arange(256.)[:,None];K=np.exp(-((x-x[:128].T)/4)**2)
    t=np.full((128,4,2),.07);t[::2,0,0]=.03;t[::3,1,1]=np.nan
    t[::3,1,0]=0.;t[::4,2,1]=.049;t[1::4,2,1]=.05
    b=fit(K,t,True)
    a,u=[b[k][0] for k in ('control','joint')]
    meta=b['joint'][3]['labels']
    assert meta[1]==dict(observed=128,at_risk=64,event=0)
    assert meta[3]['observed']==meta[3]['at_risk']==85 and meta[5]['event']==32
    assert np.max(abs(np.diff((u-a).min(2),axis=1)))>1.e-4
    K[128:]=0.
    assert np.array_equal(fit(K,t,False)['joint'][0][:128],u[:128])
    return dict(independent_equations=True,censored=True,at_risk=True,action_effect=True,heldout_isolated=True)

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
    opp=np.array([report['pairs'][f'P{i:03d}']['opposite'] for i in range(32,64)])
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
    ma,mb=kept['control'],kept['joint']
    counts=np.stack([v.reshape(32,2).sum(1) for v in (feasible,ma,mb)],axis=1)
    idx=np.random.default_rng(977).integers(0,32,(10000,32))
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
        details=details,calibration=cal,models=models,truth=y.tolist(),contacts=hits.tolist(),keys=keys,fits=2,solves=16,
        base_scale=s,motion_scale=scale,actor_updates=0,added=np.array(keys[192:])[mb&~ma].tolist(),
        lost=np.array(keys[192:])[ma&~mb].tolist(),counts=counts.tolist(),gain_ci=ci,valid=len(total))
