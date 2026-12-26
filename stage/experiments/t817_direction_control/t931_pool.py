"""Risk pooling in a single actor. The only live inputs are its own lidar packets."""
import math
import numpy as np
import t928_forecast as forecast
import t922_memory as memory

def combine(tracks,predict,actor):
    """Permutation-invariant aggregation. Each row retains the sign of lateral motion."""
    if not tracks:return None
    features=[]
    for _,xy,v,_ in tracks:
        path=xy+predict(v)
        gap=np.linalg.norm(path,axis=1)
        k=int(gap.argmin())
        d=float(gap[k])
        inward=np.clip((np.linalg.norm(xy)-d)/.25,0.,1.)
        relevance=float(inward/(1+math.exp(min(40.,(d-1.28)/.22))))
        vec=np.r_[xy,path.ravel()]
        sign=1. if vec[1]>=0 else -1.
        vec[1::2]*=sign
        learned=actor(np.tanh(vec/1.5))
        # A mover heading toward our stopped position competes with one blocking progress.
        close=1./(1.+math.exp(min(40.,(path[k,0]-.48)/.16)))
        lateral=math.tanh(xy[1]/.38)
        features.append([relevance,close,lateral,learned[0],sign*learned[1]])
    r,b,side,u,w=np.asarray(features).T
    wt=r/(r.sum()+1.e-8)
    return np.array([wt@u,wt@w,np.max(r*b),np.max(r*(1-b)),wt@side])

def make(L,cal):
    T=L.torch
    q=memory.make(L,cal['theta'])
    pred=forecast.network(T,'pred',cal['forecast'])
    head=forecast.network(T,'act',cal['actor'])
    gain=np.asarray(cal['gain'])
    previous=q.location;reset=q.reset_noise
    def clear():
        reset();q.track=forecast.History();q.saved=None;q.events=[];q.deltas=[];q.pool=[]
    def predict(v):
        if cal['cv']:return forecast.H[:,None]*.2*v[:2]
        return pred(T.from_numpy(v)).numpy().reshape(3,2)
    def actor(x):return head(T.from_numpy(x)).numpy()
    def act(h,n):
        mu=previous(h,n);risk=q.risk[-1]
        obs=q.track.read(q);q.events.append(obs)
        if cal['refresh'] or q.saved is None:
            if risk>=.10 and obs:q.saved=combine(obs,predict,actor)
            elif cal['refresh']:q.saved=None
        delta=np.zeros(2)
        if q.saved is not None:
            u,w,back,front,side=q.saved
            delta=np.array([3.2,.32])*np.tanh([u+gain[0]*back+gain[1]*front,w+gain[2]*side+gain[3]*back*side])*risk
        q.pool.append(None if q.saved is None else q.saved.tolist())
        q.deltas.append(delta.tolist())
        return mu+T.as_tensor(delta[None],dtype=mu.dtype)
    q.reset_noise=clear;q.location=act
    return q

def exposure(a,cap):
    """Training-only cost. Count a time point once even with several approaching bodies."""
    n=len(a);xy=a[:,:2];k=np.arange(n)
    slow=(k>=500)&(np.linalg.norm(xy-xy[np.maximum(k-500,0)],axis=1)<.025)
    recent=k-np.maximum.accumulate(np.where(slow,k,-1001))<=1000
    people=a[:,7:13].reshape(n,3,2)
    rel=people-xy[:,None,:]
    approaching=(rel*np.diff(people,axis=0,prepend=people[:1])).sum(2)<0.
    danger=(approaching&(np.linalg.norm(rel,axis=2)<1.5)).any(1)
    return (int((recent&danger).sum())+int(bool(a[-1,3]))*(cap-n))/cap
