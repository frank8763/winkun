"""T971. One full-batch readout comparison, with independent cold reconstruction."""
import numpy as np
from t952_trial import fixed,read,write
from t969_analysis import ARMS,LOC,query_gpu,split_metrics,calibrate,stats,category
CONFIG=dict(steps=512,margin=.1,weight=.02,ridge=.1,alpha0=.25,alpha1=.001,bootstrap=10000)
def features(v,ordered):
    assert v.shape==(3,120) and np.isfinite(v).all()
    h=v.astype(float)
    def pack(x):
        z=np.pad(1-x[:,:48],((0,0),(1,1)))
        return np.hstack([(z[:,:-2]+2*z[:,1:-1]+z[:,2:])/4,x[:,48:57],x[:,117:119]]).ravel()
    return pack(h) if ordered else np.r_[h[:2,:48].min(0),pack(h[-1:])]

def kernel(x):
    d=((x[:,None]-x[None,:128])**2).sum(2)
    scale=float(np.median(d[:128][d[:128]>0]))
    assert scale>0 and np.isfinite(scale)
    return np.exp(-d/scale),scale

def analytic(z,safe):
    # Explicit subgradient audit, including averages over ties.
    f=safe.any(1);best=np.where(safe,z,-np.inf).max(1)
    u=z[~safe].max();line=max(0.,u);r=line+CONFIG['margin']-best[f]
    g=np.zeros_like(z);v=safe&(z==best[:,None])
    active=(line+CONFIG['margin']-best>0)&f
    g[active]=-v[active].astype(float)/v[active].sum(1,keepdims=True)/f.sum()
    if u>=0:
        worst=~safe&(z==u);g[worst]=active.sum()/f.sum()/worst.sum()
    return float(np.maximum(0.,r).mean()),g

def train(K,y,rank,guard,cold):
    import torch
    from feasible_action_ranking import feasible_action_ranking
    torch.set_num_threads(1)
    k=K[:128];safe=y>=.05;target=(y-.05)/.05
    assert target.shape==(128,4) and safe.any() and not safe.all()
    a=np.zeros_like(target);mu=target.mean(0)
    m=k+CONFIG['ridge']*np.eye(len(k))
    inv=np.linalg.solve(m,np.eye(len(k)))
    history=[];losses=[];leaders=[]
    for step,eta in enumerate(np.geomspace(CONFIG['alpha0'],CONFIG['alpha1'],CONFIG['steps'])):
        if step%16==0:guard()
        history.append(a.copy())
        z=k@a+mu
        # Check the torch loss against an explicit all-row maximum and gradient.
        q=torch.tensor(z,requires_grad=True)
        loss=feasible_action_ranking(q,torch.tensor(safe),CONFIG['margin'])
        grad=torch.autograd.grad(loss,q)[0].numpy()
        r=float(loss.detach());residual=z-target
        if cold:
            val,g=analytic(z,safe)
            np.testing.assert_allclose(grad,g,rtol=0,atol=2.e-14)
            assert abs(r-val)<2.e-14
        leaders.append(int(np.where(safe,-np.inf,z).argmax()))
        losses.append([float(np.mean(residual**2)),r])
        direction=residual+CONFIG['ridge']*a
        if rank:direction+=CONFIG['weight']*target.size*grad
        a-=eta*(inv@direction)
    if not rank:
        check=np.linalg.solve(m,target-mu)
        np.testing.assert_allclose(a,check,rtol=0,atol=1.e-10)
    scores=K@a+mu
    assert np.isfinite(scores).all()
    final_rank,_=analytic(scores[:128],safe)
    model=dict(coef=a.tolist(),mean=mu.tolist(),rank=rank,trace=losses,leaders=leaders,
        train_rank=final_rank,train_mse=float(np.mean((scores[:128]-target)**2)))
    return model,.05*(1+scores),np.stack(history)

def gpu_verify(batches,indices,counts,guard):
    meta=query_gpu()
    if not meta['enabled']:return meta
    import torch
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.15,0);torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    def T(x):return torch.as_tensor(x,device='cuda')
    diff=0.;final=0.
    for x,scale,y,model,history,p in batches:
        guard()
        k=torch.exp(-torch.cdist(T(x),T(x[:128]),compute_mode='donot_use_mm_for_euclid_dist').square()/scale)
        mu=T(np.array(model['mean']))
        forecast=.05*(1+k@T(np.array(model['coef']))+mu)
        final=max(final,float(np.max(abs(p-forecast.cpu().numpy()))))
        z=k[:128]@T(history)+mu
        safe=T(y>=.05);f=safe.any(1)
        worst=z.masked_fill(safe,-torch.inf).amax((1,2)).clamp_min(0)
        best=z.masked_fill(~safe,-torch.inf).amax(2)[:,f]
        rank=(worst[:,None]+CONFIG['margin']-best).relu().mean(1)
        mse=(z-T((y-.05)/.05)).square().mean((1,2))
        diff=max(diff,float(np.max(abs(torch.stack([mse,rank],1).cpu().numpy()-model['trace']))))
    assert diff<=1e-10 and final<=1e-10
    assert np.array_equal(T(counts)[T(indices)].sum(1).cpu().numpy(),counts[indices].sum(1))
    return dict(**meta,device=torch.cuda.get_device_name(),precision='float64',torch=str(torch.__version__),
        iterations=len(batches)*CONFIG['steps'],max_loss_diff=diff,max_error_m=final,
        bootstrap=len(indices),peak_bytes=torch.cuda.max_memory_allocated())

def synthetic():
    v=np.zeros((3,120));v[0,3]=.5;w=v[[1,0,2]]
    assert np.array_equal(features(v,False),features(w,False))
    assert not np.array_equal(features(v,True),features(w,True))
    q,_=calibrate(np.zeros((64,4)),np.repeat(np.arange(32.),8).reshape(64,4),np.ones((64,4)),True)
    assert q==29
    z=np.array([[.1,.1,0.,0.],[.2,.1,.1,.2]])
    val,g=analytic(z,z==.1)
    assert abs(val-.2)<1e-12 and np.isclose(g.sum(),0)
    return dict(ordered=177,unordered=107,rank=30,ties=True)

def evaluate(out,d,record,cold,guard):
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
        gpu=read(out/'predict/GPU.json')
        if gpu['enabled']:assert gpu['iterations']==2048 and gpu['bootstrap']==10000
        assert np.array_equal(counts[:,2],details['ordered_rank']['pair_retained'])
        assert np.array_equal(counts[:,1],details['ordered_mse']['pair_retained'])
    else:write(out/'predict/GPU.json',gpu_verify(batches,indices,counts,guard))
    a=metrics['ordered_mse'];b=metrics['ordered_rank'];g=groups['ordered_rank']
    gate=dict(structure=True,control_zero=a['miss']==0,zero_miss=b['miss']==0,
        zero_contact_miss=b['contact_miss']==0,no_false_release=b['false_release']==0,
        retention=5*b['retained']>=4*nf,brake=4*g['brake']['retained']>=3*g['brake']['roots'],
        drive=4*g['drive']['retained']>=3*g['drive']['roots'],gain=b['retained']>a['retained'])
    return dict(gate=gate,passed=all(gate.values()),denom=denom,metrics=metrics,groups=groups,keys=keys,
        calibration=cal,models=models,fits=4,updates=2048,actor_updates=0,truth=truth,contacts=hits,
        details=details,counts=counts.tolist(),gain_ci=ci,valid=int(valid.sum()),
        added=np.array(keys[192:])[fb&~fa].tolist(),lost=np.array(keys[192:])[fa&~fb].tolist())

