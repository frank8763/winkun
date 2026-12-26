"""Only training geometries set the scales. No truth, pairing or IDs at prediction time."""
import numpy as np,math
from t952_trial import read,write,fixed
from t969_analysis import calibrate,stats,split_metrics,ARMS,LOC as OLD
from t970_analysis import LOC
from t971_learning import CONFIG,features,train,kernel,gpu_verify
def motion(v,ordered):
    # Each earlier scan is compared to the same current return. No-return
    # transitions cannot supply reliable range motion and get zero contrast.
    ranges=6.*v[:3,:48].astype(float)
    valid=(ranges[:2]<6)&(ranges[2:]<6)
    z=np.where(valid,np.clip((ranges[:2]-ranges[2:])/.128,-1.,1.),0.)
    return (z if ordered else np.sort(z,axis=0)).ravel()
def synthetic():
    x=np.ones((3,120));x[:,3]=[.45,.47,.46];x[0,6]=.1
    assert not motion(x,True)[6] and not motion(x,True)[54]
    assert np.array_equal(motion(x,False),motion(x[[1,0,2]],False))
    assert not np.array_equal(motion(x,True),motion(x[[1,0,2]],True))
    assert np.max(abs(motion(x,True)))<=1
    return dict(unordered_invariant=True,no_return_zero=True,clip_m=.128)
def dataset(folder,record,loc,stride,split,cold,guard):
    packets=[];truth=[];hit=[];layouts=[];keys=[]
    roots=record['data']['roots']
    for i in range(128):
        guard()
        key=f'P{i//2:03d}'+'ab'[i%2]
        assert split[key]['split']==('fit' if stride==256 else 'calibrate' if i<64 else 'test')
        s,n=loc[i+(3*stride if cold else 0)];ep=folder/'measure'/f'slot{s}'/str(n)
        v=read(ep/'DONE.json')
        assert v['key']==key and v['arm']==ARMS[3 if cold else 0] and fixed.sha(ep/'trace.npz')==v['hashes']['trace.npz']
        with np.load(ep/'trace.npz',allow_pickle=False) as f:packets.append(f['states'][:3].copy())
        r=roots[key];a=[r['arms'][j] for j in ARMS]
        truth.append([0. if u['hit'] else max(0.,min(.25,u['full_min'])) for u in a])
        assert [x>=.05 for x in truth[-1]]==[u['clear'] for u in a]
        hit.append([bool(u['hit']) for u in a]);layouts.append(r['layout']);keys.append(key)
    return np.stack(packets),np.array(truth),np.array(hit),np.array(layouts),keys
def evaluate(out,d,record,cold,guard):
    if not record['analysis']['passed']:return dict(passed=False,fits=0,reason='STRUCTURE_GATE')
    old=fixed.RUNS/'t971_rank'
    from t952_trial import base
    fit=read(base.DOC/'T971_RANK_AUTHORIZATION.json')['cards']
    h0,y0,_,_,_=dataset(old,read(old/'score/RESULT.json'),OLD,256,fit,cold,guard)
    h1,y1,c1,l1,keys=dataset(out,record,LOC,128,d['cards'],cold,guard)
    h=np.concatenate([h0,h1]);y=np.concatenate([y0,y1])
    x=np.stack([features(a,True) for a in h]);K,s=kernel(x)
    frozen=read(fixed.RUNS/'t972_finite/review/RESULT.json')['models']['ordered_rank']
    assert s==frozen['scale']
    yt=y1[64:];contact=c1[64:];layouts=l1[64:];feasible=(yt>=.05).any(1)
    opp=np.array([record['analysis']['pairs'][f'P{i:03d}']['opposite'] for i in range(32,64)])
    den=dict(feasible=int(feasible.sum()),none=int((~feasible).sum()),opposite=int(opp.sum()),
        unsafe=int((yt<.05).sum()),contacts=int(contact.sum()),safe=int((yt>=.05).sum()))
    models={};similarity={};calibration={};metrics={};details={};groups={};retained={};ceiling={};batches=[]
    for name in ['base','motion','sorted']:
        if name=='base':
            mat=K;scale=None
            m=.05*(1+(mat@np.array(frozen['coef'])+np.array(frozen['mean'])))
            if cold:
                for i in range(128,256):
                    for j in range(4):
                        a=.05*(1+frozen['mean'][j]+math.fsum(u*v[j] for u,v in zip(mat[i],frozen['coef'])))
                        assert abs(a-m[i,j])<1e-10
        else:
            vel=np.stack([motion(a,name=='motion') for a in h])
            diff=((vel[:128:2]-vel[1:128:2])**2).sum(1)
            assert np.count_nonzero(diff)>=32
            scale=float(np.median(diff[diff>0]))
            assert np.isfinite(scale) and scale>0
            xp=np.hstack([x/np.sqrt(s),vel/np.sqrt(scale)])
            mat=np.exp(-((xp[:,None]-xp[None,:128])**2).sum(2))
            if cold:
                direct=np.array([[math.dist(u,v)**2 for v in vel[:128]] for u in vel])
                np.testing.assert_allclose(K*np.exp(-direct/scale),mat,rtol=0,atol=1.e-12)
                for a in h:
                    check=[]
                    for j in range(48):
                        r=[float(v)*6 for v in a[:,j]]
                        values=[min(1.,max(-1.,(v-r[2])/.128)) if max(v,r[2])<6 else 0. for v in r[:2]]
                        check.append(values if name=='motion' else sorted(values))
                    np.testing.assert_allclose(np.array(check).T.ravel(),motion(a,name=='motion'),rtol=0,atol=1.e-12)
            model,m,steps=train(mat,y0,True,guard,cold)
            batches.append((xp,1.,y0,model,steps,m))
            models[name]=dict(**model,motion_scale=scale,base_scale=s)
        similarity[name]=dict(fit_median=float(np.median(mat[np.arange(0,128,2),np.arange(1,128,2)])),
            min_fit=float(mat[np.arange(0,128,2),np.arange(1,128,2)].min()))
        q,cs=calibrate(y1[:64],m[128:192],np.ones((64,4)),cold)
        calibration[name]=dict(q=q,pair_scores=cs,calibration_pred=m[128:192].tolist())
        for tag,p in [(name+'_raw',m[192:]),(name,m[192:]-q)]:
            metrics[tag],details[tag]=stats(yt,p,contact,opp,cold)
            groups[tag]=split_metrics(yt,p,contact,layouts,cold)
            retained[tag]=((yt>=.05)&(p>=.05)).any(1)
            assert int(retained[tag].sum())==metrics[tag]['retained']
        raw=m[192:];u=float(raw[yt<.05].max());possible=((yt>=.05)&(raw>=.05)&(raw>u)).any(1)
        ceiling[name]=dict(max_unsafe=u,upper=int(possible.sum()),keys=np.array(keys[64:])[possible].tolist())
        if not metrics[name]['miss']:assert (retained[name]<=possible).all()
    ma=retained['base'];mb=retained['motion']
    counts=np.stack([v.reshape(32,2).sum(1) for v in (feasible,ma,mb)],axis=1)
    idx=np.random.default_rng(973).integers(0,32,(10000,32))
    total=counts[idx].sum(1);total=total[total[:,0]>0]
    ci=np.quantile((total[:,2]-total[:,1])/total[:,0],[.025,.975]).tolist()
    if not cold:write(out/'predict/GPU.json',gpu_verify(batches,idx,counts,guard))
    else:
        gpu=read(out/'predict/GPU.json')
        if gpu['enabled']:assert gpu['iterations']==1024 and gpu['bootstrap']==10000
    a=metrics['base'];b=metrics['motion'];g=groups['motion']
    gate=dict(control_zero=a['miss']==0,zero_miss=b['miss']==0,zero_contact=b['contact_miss']==0,
        no_false_release=b['false_release']==0,retention=5*b['retained']>=4*den['feasible'],
        brake=4*g['brake']['retained']>=3*g['brake']['roots'],drive=4*g['drive']['retained']>=3*g['drive']['roots'],
        gain=b['retained']>a['retained'])
    return dict(passed=all(gate.values()),gate=gate,denom=den,similarity=similarity,ceiling=ceiling,metrics=metrics,groups=groups,
        details=details,calibration=calibration,models=models,truth=y1.tolist(),contacts=c1.tolist(),keys=keys,fits=2,updates=1024,
        actor_updates=0,added=np.array(keys[64:])[mb&~ma].tolist(),lost=np.array(keys[64:])[ma&~mb].tolist(),
        counts=counts.tolist(),gain_ci=ci,valid=len(total))

