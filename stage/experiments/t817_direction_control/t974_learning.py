"""Matched temporal support for full-window and split-window supervision."""
import math
import numpy as np
from t952_trial import read,write,fixed
from t969_analysis import ARMS,LOC,query_gpu,split_metrics,calibrate,stats
from t971_learning import features,kernel
from t973_learning import motion
CONFIG=dict(steps=0,solves=16,ridge=.1,release=1100,bootstrap=10000,seed=974,cut=.05,rank=30)
def segments(early,late,hit):
    cont=late is not None
    first=0. if hit and not cont else float(np.clip(early,0,.25))
    later=(0. if hit else float(np.clip(late,0,.25))) if cont else np.nan
    return first,later
def read_data(out,d,score,cold,guard):
    data=score['data']['roots'];keys=sorted(data)
    packets=[];parts=[];hits=[];stopped=[];layouts=[]
    for idx,key in enumerate(keys):
        guard()
        assert d['cards'][key]['split']==('fit' if idx<128 else 'calibrate' if idx<192 else 'test')
        row=data[key];layouts.append(row['layout'])
        a=[];b=[];c=[]
        for j,arm in enumerate(ARMS):
            rec=row['arms'][arm];hit=bool(rec['hit'])
            sl,no=LOC[idx+256*j]
            ep=out/'measure'/f'slot{sl}'/str(no)
            if cold or j==0:
                item=read(ep/'DONE.json')
                assert item['key']==key and item['arm']==arm
                if j==(3 if cold else 0):
                    assert fixed.sha(ep/'trace.npz')==item['hashes']['trace.npz']
                    with np.load(ep/'trace.npz',allow_pickle=False) as t:packets.append(t['states'][:3].copy())
            if cold:
                assert fixed.sha(ep/'geometry.npy')==item['hashes']['geometry.npy']
                geo=np.load(ep/'geometry.npy',allow_pickle=False)[:,20:23]
                n=len(geo)-1
                assert n==rec['steps'] and bool(item['contacts'])==hit
                first=0. if hit and n<=1100 else max(0.,min(.25,float(geo[:1101].min())))
                later=np.nan if n<=1100 else (0. if hit else max(0.,min(.25,float(geo[1101:].min()))))
            else:
                first,later=segments(min(rec['pre_gap'],rec['forced_min']),rec['continuation_min'],hit)
            assert np.isfinite(later)==rec['continued']
            y=min(first,later) if rec['continued'] else first
            assert y==(0. if hit else min(.25,max(0.,rec['full_min']))) and (y>=.05)==rec['clear']
            a.append([first,later]);b.append(hit);c.append(rec['stopped'])
        parts.append(a);hits.append(b);stopped.append(c)
    return np.stack(packets),np.array(parts),np.array(hits),np.array(stopped),np.array(layouts),keys

def solve(K,target,cold):
    # Both groups use the same subset for each action and time interval.
    n=len(K);pred=np.empty((n,4,2));model=[];err=0.
    for a in range(4):
        for seg in range(2):
            labels=target[:128,a,seg]
            sel=np.flatnonzero(np.isfinite(labels))
            assert len(sel)>0
            mean=float(labels[sel].mean());res=labels[sel]-mean
            mat=K[np.ix_(sel,sel)]+CONFIG['ridge']*np.eye(len(sel))
            alpha=np.linalg.solve(mat,res)
            pred[:,a,seg]=K[:,sel]@alpha+mean
            err=max(err,float(np.max(abs(mat@alpha-res))))
            if cold:
                factor=np.linalg.cholesky(mat)
                beta=np.linalg.solve(factor.T,np.linalg.solve(factor,res))
                check=K[:,sel]@beta+mean
                np.testing.assert_allclose(alpha,beta,rtol=0,atol=1e-10)
                np.testing.assert_allclose(check,pred[:,a,seg],rtol=0,atol=1e-10)
                if not seg:cross=np.empty_like(pred) if a==0 else cross
                cross[:,a,seg]=check
            model.append(dict(arm=a,segment=seg,mean=mean,rows=sel.tolist(),alpha=alpha.tolist()))
    assert err<=1.e-10 and np.isfinite(pred).all()
    return pred,model,err,(cross.min(2) if cold else None)

def gpu_check(x,batches,idx,counts,guard):
    status=query_gpu()
    if not status['enabled']:return status
    import torch
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.15,0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    def dev(v):return torch.as_tensor(v,device='cuda')
    k=torch.exp(-torch.cdist(dev(x),dev(x[:128]),compute_mode='donot_use_mm_for_euclid_dist').square())
    error=0.
    for pred,model in batches:
        guard()
        for head in model:
            u=k[:,dev(np.asarray(head['rows']))]@dev(np.asarray(head['alpha']))+head['mean']
            error=max(error,float(np.max(abs(u.cpu().numpy()-pred[:,head['arm'],head['segment']]))))
    assert error<=1.e-10
    assert np.array_equal(dev(counts)[dev(idx)].sum(1).cpu().numpy(),counts[idx].sum(1))
    return dict(**status,device=torch.cuda.get_device_name(),outputs=16,max_error_m=error,bootstrap=len(idx),peak_bytes=torch.cuda.max_memory_allocated())

def synthetic():
    assert segments(.15,.02,False)==(.15,.02) and segments(.2,.19,True)==(.2,0.)
    a,b=segments(.04,None,True);assert a==0. and np.isnan(b)
    x=np.arange(140,dtype=float)/3.
    K=np.exp(-(x[:,None]-x[None,:128])**2)
    y=np.repeat(np.sin(x[:,None,None]),8,axis=1).reshape(-1,4,2)
    y[::2,:,1]=np.nan
    a,b,_,_=solve(K,y,True)
    assert np.isfinite(a).all() and len(b[1]['rows'])==64 and len(b[0]['rows'])==128
    y[128:]=500.
    assert np.array_equal(solve(K,y,False)[0],a)
    return dict(censor=True,held_out_invariance=True,closed_form=True,zero_simulator=True)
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
        assert x.shape==(256,177) and vel.shape==(256,96)
        direct=np.array([[math.dist(u,v)**2 for v in vel[:128]] for u in vel])
        np.testing.assert_allclose(K,K0*np.exp(-direct/scale),atol=1.e-12,rtol=0)
    yt=y[192:];hit=hits[192:];feasible=(yt>=.05).any(1)
    opp=np.array([report['pairs'][f'P{i:03d}']['opposite'] for i in range(96,128)])
    den=dict(pairs=32,feasible=int(feasible.sum()),none=int((~feasible).sum()),opposite=int(opp.sum()),
        unsafe=int((yt<.05).sum()),contacts=int(hit.sum()),safe=int((yt>=.05).sum()),stopped=int(stops[192:].sum()))
    whole=np.stack([y,np.where(observed,y,np.nan)],axis=2)
    assert np.array_equal(np.isnan(parts),np.isnan(whole))
    first_bad=parts[192:,:,0]<.05
    delayed=(yt<.05)&~first_bad
    models={};cal={};metrics={};details={};groups={};retained={};upper={};batches=[];mechanism={}
    for name,target in [('whole',whole),('split',parts)]:
        guard()
        both,model,err,cross=solve(K,target,cold)
        batches.append((both,model));m=both.min(2)
        models[name]=dict(heads=model,residual=err,predicted_segments=both.tolist())
        q,cs=calibrate(y[128:192],m[128:192],np.ones((64,4)),cold)
        cal[name]=dict(q=q,pair_scores=cs)
        if cold:
            q2,_=calibrate(y[128:192],cross[128:192],np.ones((64,4)),True)
            assert abs(q-q2)<1.e-10
            for shift,shift2 in [(0.,0.),(q,q2)]:assert np.array_equal(m[192:]-shift>=.05,cross[192:]-shift2>=.05)
        for tag,p in [(name+'_raw',m[192:]),(name,m[192:]-q)]:
            metrics[tag],details[tag]=stats(yt,p,hit,opp,cold)
            groups[tag]=split_metrics(yt,p,hit,layouts[192:],cold)
            retained[tag]=((yt>=.05)&(p>=.05)).any(1)
            bad=(p>=.05)&(yt<.05)
            assert int(retained[tag].sum())==metrics[tag]['retained']
            misses=[[keys[192+j],ARMS[k],float(yt[j,k]),float(p[j,k]),'first' if first_bad[j,k] else 'later'] for j,k in zip(*np.where(bad))]
            mechanism[tag]=dict(first=int((bad&first_bad).sum()),later=int((bad&delayed).sum()),parked=int((bad&stops[192:]).sum()),
               first_total=int(first_bad.sum()),later_total=int(delayed.sum()),misses=misses)
            assert len(misses)==metrics[tag]['miss']
        raw=m[192:];u=float(raw[yt<.05].max());possible=((yt>=.05)&(raw>=.05)&(raw>u)).any(1)
        upper[name]=dict(max_unsafe=u,upper=int(possible.sum()),keys=np.array(keys[192:])[possible].tolist())
        if not metrics[name]['miss']:assert (retained[name]<=possible).all()
    a,b=metrics['whole'],metrics['split'];g=groups['split']
    ma,mb=retained['whole'],retained['split']
    counts=np.stack([v.reshape(32,2).sum(1) for v in (feasible,ma,mb)],axis=1)
    idx=np.random.default_rng(974).integers(0,32,(10000,32))
    total=counts[idx].sum(1);total=total[total[:,0]>0]
    ci=np.quantile((total[:,2]-total[:,1])/total[:,0],[.025,.975]).tolist()
    if not cold:write(out/'predict/GPU.json',gpu_check(xp,batches,idx,counts,guard))
    else:
        gpu=read(out/'predict/GPU.json')
        if gpu['enabled']:assert gpu['outputs']==16 and gpu['bootstrap']==10000
    gate=dict(control_zero=a['miss']==0,zero_miss=b['miss']==0,zero_contact=b['contact_miss']==0,
        zero_parked=mechanism['split']['parked']==0,no_false_release=b['false_release']==0,retention=5*b['retained']>=4*den['feasible'],
        brake=4*g['brake']['retained']>=3*g['brake']['roots'],drive=4*g['drive']['retained']>=3*g['drive']['roots'],
        gain=b['retained']>a['retained'])
    return dict(passed=all(gate.values()),gate=gate,denom=den,ceiling=upper,metrics=metrics,groups=groups,mechanism=mechanism,
        observed_by_arm=[z.sum(0).tolist() for z in (observed[:128],observed[128:192],observed[192:])],
        details=details,calibration=cal,models=models,truth=y.tolist(),contacts=hits.tolist(),keys=keys,fits=2,solves=16,
        base_scale=s,motion_scale=scale,actor_updates=0,added=np.array(keys[192:])[mb&~ma].tolist(),lost=np.array(keys[192:])[ma&~mb].tolist(),
        counts=counts.tolist(),gain_ci=ci,valid=len(total))

