"""Offline diagnostic only. No policy import for decisions. Feature functions consume sensor packets only."""
import math,numpy as np
from t1007_features import observation, arc
def feature(obs,late,cold):
    # Only 0 and .2 s for the early question. Five packets plus pre-command state for the late question.
    frames=np.asarray(obs,dtype=float)
    if len(frames)!=(6 if late else 2):return None
    assert frames.shape[1]==120 and np.isfinite(frames).all()
    x=frames[[0,1,2,3,3,4] if late else [0,0,0,0,0,1]]
    out=observation(x,np.array([[-1.,0.],[1.,0.]]),cold)
    if out is None:return None
    out=out[:18]
    for k in (3,8):out[k]*=2.;out[k+1]/=2.
    side=arc(x,0,cold)[1]
    out.append(float(side))
    if late:out.extend(frames[-1,[51,52,53,54,117,118]].tolist())
    assert len(out)==(25 if late else 19)
    return out
def design(a,mode):
    if mode=='blind':return np.delete(a,[3,4,8,9],axis=1)
    return a
def fit(data,gpu,cold=False):
    models={}
    for task in ['early','late']:
        valid=[r for r in data if r[task] is not None]
        if len(valid)<8:
            models[task]=dict(n=len(valid),insufficient=True)
            continue
        X=np.asarray([r[task] for r in valid])
        y=np.array([r['labels'][task] for r in valid])
        assert y.shape==(len(X),2,2)
        targets=np.hstack([y.reshape(len(X),4),y.min(2)])
        v=dict(n=len(X),constant=targets[:,4:].mean(0).tolist(),insufficient=False)
        for mode in ('full','blind'):
            a=design(X,mode);mx=a.mean(0);scale=a.std(0)
            # Flag machine-precision constants and discard them from both fitting and forecasting.
            keep=scale>=1.e-9;scale[~keep]=1.
            u=np.column_stack([np.ones(len(a)),((a-mx)/scale)*keep])
            target=targets[:,:4] if mode=='blind' else targets
            I=np.eye(u.shape[1]);I[0,0]=0.;reg=.001*len(X)
            if cold:
                gpu.check()
                f=np.vstack([u,math.sqrt(reg)*I]);b=np.vstack([target,np.zeros((len(I),target.shape[1]))])
                if gpu.meta['enabled']:
                    import torch
                    w=torch.linalg.lstsq(torch.tensor(f,device='cuda',dtype=torch.float64),torch.tensor(b,device='cuda',dtype=torch.float64),driver='gels').solution.cpu().numpy()
                    gpu.check()
                else:
                    q,r=np.linalg.qr(f);w=np.linalg.solve(r,q.T@b)
            else:w=np.linalg.solve(u.T@u+reg*I,u.T@target)
            v[mode]=dict(mx=mx.tolist(),sd=scale.tolist(),keep=keep.tolist(),w=w.tolist())
        models[task]=v
    return models
def score(examples,models,cold):
    out=[]
    for r in examples:
        row=dict(i=r['i'])
        for task in ('early','late'):
            v=models[task];x=r[task]
            if x is None or v['insufficient']:
                row[task]=None
                continue
            res=dict(constant=v['constant'])
            for name in ('full','blind'):
                m=v[name];u=design(np.array([x]),name)[0]
                xx=((u-m['mx'])/m['sd'])*m['keep']
                if cold:
                    vec=[1.,*xx];y=np.array([math.fsum(a*b for a,b in zip(vec,col,strict=True)) for col in np.asarray(m['w']).T])
                else:y=np.r_[1.,xx]@np.asarray(m['w'])
                if name=='full':
                    res['direct']=y[4:].tolist()
                    res['people']=y[:4].reshape(2,2).tolist()
                res['split' if name=='full' else name]=[float(min(y[:2])),float(min(y[2:4]))]
            row[task]=res
        out.append(row)
    return out
def confirm(left,right):
    if isinstance(left,dict):
        assert left.keys()==right.keys()
        for k in left:confirm(left[k],right[k])
    elif isinstance(left,list):
        assert len(left)==len(right)
        for x,y in zip(left,right,strict=True):confirm(x,y)
    elif isinstance(left,float):assert math.isclose(left,right,abs_tol=1.e-6,rel_tol=1.e-6),(left,right)
    else:assert left==right,(left,right)
def decision_equal(a,b):
    confirm(a,b)
    for v,w in zip(a,b,strict=True):
        for task in ('early','late'):
            if v[task] is None:continue
            for name in ('split','direct','blind','constant'):
                x,y=[np.array(rr[task][name]) for rr in (v,w)]
                assert np.array_equal(x>=.05,y>=.05)
                assert direction(x[1]-x[0])==direction(y[1]-y[0])
def direction(v):return int(v>1.e-9)-int(v< -1.e-9)
