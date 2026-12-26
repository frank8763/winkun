"""Nested residual forecasts for the U continuation. All displacements are in metres."""
import math
import numpy as np
import t1074_model as ref

PRIMARY='P'
NEW=('R','T','P')
K=np.arange(1,13)/6.
H=np.column_stack([K.clip(max=1.),(K-1.).clip(min=0.)])
N=ref.NOMINAL
FAMILIES=[(b,f) for b in range(4) for f in range(24) if f//8!=b]


def solve(x,y,cold):
    n,p=x.shape
    assert y.ndim==2 and n==len(y) and np.isfinite(y).all()
    if cold:
        return np.column_stack([ref.ridge(x,z,True) for z in y.T])
    pen=np.eye(p)*(.01*n)
    pen[0,0]=0.
    return np.linalg.solve(x.T@x+pen,x.T@y)


def project(y,cold):
    if cold:
        return np.linalg.lstsq(H,y.T,rcond=None)[0].T
    return np.linalg.solve(H.T@H,H.T@y.T).T


def inner(x,y,b,f,cold):
    keep=np.flatnonzero((np.arange(192)//64!=b)&(np.arange(192)//8!=f))
    test=np.arange(f*8,f*8+8)
    assert f//8!=b and len(keep)==(184 if b==3 else 120)
    assert not (set(keep//8)&set(test//8))
    assert not (keep//64==b).any()
    assert set(keep^2)==set(keep)
    norm=ref.standard(x[:,1:],keep)
    z=ref.matrices(x,norm)[0]
    low=keep[keep%4<2]
    hi=low+2
    a=y[low]-N[:12];c=y[hi]-N[:12]
    assert np.all(x[low,0]<0) and np.all(x[hi,0]>0)
    if cold:
        levels=[]
        for i,j,p,q in zip(low,hi,a,c,strict=True):
            levels.append(np.linalg.solve([[1.,x[i,0]],[1.,x[j,0]]],np.stack([p,q]))[0])
        target=np.asarray(levels)
    else:
        target=(x[hi,0:1]*a-x[low,0:1]*c)/(x[hi,0:1]-x[low,0:1])
    ids=np.stack([low,hi],axis=1).ravel()
    w=solve(z[ids],np.repeat(target,2,axis=0),cold)
    val=N[:12]+z[test]@w
    return dict(b=b,f=f,train=keep.tolist(),test=test.tolist(),pred=val.tolist())


def motion(x,m):
    a=(x[:,1:]-m['norm']['mu'])/m['norm']['sd']
    return x[:,0:1]*np.c_[np.ones(len(a)),a[:,ref.DYNAMIC]]


def drift(base):
    v=base[:,:12]-N[:12]
    return np.c_[v[:,5],v[:,11]-v[:,5]]


def fit(x,y,bval,prior,cold):
    # Contiguous, complete families in this outer training fold only.
    assert x.shape[0] in (128,192) and x.shape[0]==len(y)==len(bval)
    i=np.flatnonzero(np.arange(len(x))%4<2)
    assert np.all(x[i,0]<0) and np.all(x[i+2,0]>0)
    def paired(arr,contrast):
        if cold:
            return np.stack([arr[k+2]-arr[k] if contrast else (arr[k]+arr[k+2])*.5 for k in i])
        g=arr.reshape(-1,2,2,arr.shape[-1])
        return ((g[:,1]-g[:,0]) if contrast else g.mean(axis=1)).reshape(len(i),-1)
    z=motion(x,prior)
    res=y-bval
    fg=paired(z,True)
    yy=paired(res,True)
    r=solve(fg,yy,cold)
    t=solve(fg,project(yy,cold),cold)
    np.testing.assert_allclose(t,project(r,cold),atol=1.e-11,rtol=0)
    u=drift(bval)
    mean=u.mean(0);sd=u.std(0)
    sd[sd<1e-6]=1.
    g=np.c_[np.ones(len(u)),(u-mean)/sd]
    common=paired(res-z@t@H.T,False)
    c=solve(paired(g,False),project(common,cold),cold)
    return dict(R=r.tolist(),T=t.tolist(),P=c.tolist(),mu=mean.tolist(),sd=sd.tolist())


def predict(x,base,prior,model,cold):
    x=np.asarray(x);base=np.asarray(base)
    assert base.shape==(32,) and x.shape==(29,)
    if cold:
        vals=[x[0]]+[x[0]*(x[k+1]-prior['norm']['mu'][k])/prior['norm']['sd'][k] for k in ref.DYNAMIC]
        dr=[base[5]-N[5],(base[11]-base[5])-(N[11]-N[5])]
        u=[1.]+[(dr[j]-model['mu'][j])/model['sd'][j] for j in range(2)]
        def mat(v,k):
            return [math.fsum(a*b for a,b in zip(v,col,strict=True)) for col in zip(*model[k])]
        def series(v):
            return np.array([v[0]*min(k,6)/6.+v[1]*max(0,k-6)/6. for k in range(1,13)])
        r=np.array(mat(vals,'R'))
        t=series(mat(vals,'T'))
        p=t+series(mat(u,'P'))
    else:
        z=motion(x[None],prior)[0]
        u=np.r_[1.,(drift(base[None])[0]-model['mu'])/model['sd']]
        r=z@model['R']
        t=H@(z@model['T'])
        p=t+H@(u@model['P'])
    return {k:base+np.pad(val,(0,20),mode='edge') for k,val in zip(NEW,(r,t,p),strict=True)}


def synthetic():
    rng=np.random.default_rng(1076)
    x=rng.normal(size=(192,29))
    x[:,0]=np.where(np.arange(192)%4<2,-1.,1.)
    x[:,1:]=x[np.arange(192)&~2,1:]
    y=N[:12]+(.0008*x[:,1:2]+x[:,0:1]*.001*(H[:,0]-2*H[:,1]))
    a=inner(x,y,1,0,False);b=inner(x,y,1,0,True)
    np.testing.assert_allclose(a['pred'],b['pred'],atol=1e-12,rtol=0)
    alt=y.copy();alt[:8]+=1.;alt[64:128]-=1.
    assert a==inner(x,alt,1,0,False)
    prior=dict(norm=ref.standard(x[:,1:],np.arange(192)))
    val=np.array(192*[N[:12]])+.0008*x[:,1:2]
    for cold in (False,True):
        m=fit(x,y,val,prior,cold)
        base=N+.0008*x[0,1]
        z=predict(x[0],base,prior,m,cold)
        for name,v in z.items():
            np.testing.assert_allclose(v[:12],y[0],atol=1e-10,rtol=0)
            np.testing.assert_allclose(np.diff(v[11:]),np.diff(base[11:]),atol=1e-12,rtol=0)
            assert v[5]<base[5] and v[11]>base[11]
    return dict(same_pair=True,opposite_segments=True,inner_isolated=True,no_tail_drift=True)
