"""Direct, memoryless, one-step, and accumulated-error estimators; no simulator."""
import math
import numpy as np
import t1079_dynamics as old
KEYS=('Flat','Body','Step','Roll')
def features(x,alignment,cold):
    # Single history only. No case identity or true future actuator input.
    x=np.asarray(x)
    h=x[[0,1,2,3,4,5,6,9,10,11,12,13,17,18,20,27,28]]
    travel=x[[29,30,31,24,25,26]]*1000
    h=np.r_[h,travel.mean(),travel[-1]-travel[:3].mean(),travel.std()]
    coords=np.array(alignment['people'])
    r=np.arange(1,13)*.2
    if cold:
        q=np.array([[abs(y+v*t) for a,y,v,radius in coords] for t in r])
        u=np.maximum(.27+coords[:,3]-q,0.)
        side=np.array([np.sign(coords[:,1])*(coords[:,1]+coords[:,2]*t) for t in r])
    else:
        y=coords[None,:,1]+coords[None,:,2]*r[:,None]
        u=(.27+coords[None,:,3]-abs(y)).clip(min=0.)
        side=np.sign(coords[:,1])*y
    a=np.column_stack([np.tile(h,(12,1)),side,u,u*x[17],u*x[5]])
    assert a.shape==(12,28) and np.isfinite(a).all()
    return a
def ridge(h,v,n,cold):
    if cold:
        return np.linalg.lstsq(np.vstack([h,.1*math.sqrt(n)*np.eye(h.shape[1])]),
            np.concatenate([v,np.zeros((h.shape[1],)+v.shape[1:])]),rcond=None)[0]
    return np.linalg.solve(h.T@h+.01*n*np.eye(h.shape[1]),h.T@v)
def propagate(x,A,cold):
    if cold:
        # Explicit convolution with matrix powers. No observed future states.
        powers=[np.linalg.matrix_power(A,k) for k in range(12)]
        return np.stack([sum(x[:,j]@powers[k-j] for j in range(k+1)) for k in range(12)],axis=1)
    z=np.zeros_like(x)
    for k in range(12):z[:,k]=x[:,k]+(z[:,k-1]@A if k else 0.)
    return z
def matrices(x,A,cold):
    n,l,d=x.shape;v=A.shape[0]
    # Response of all outputs to each unit coefficient, in feature-major order.
    if cold:
        kernel=np.zeros((12,v,12,v))
        for t in range(12):
            for j in range(t+1):kernel[t,:,j,:]=np.linalg.matrix_power(A,t-j).T
        return np.einsum('tkjr,njd->ntkdr',kernel,x).reshape(n,12,v,d*v)
    out=np.empty((n,l,v,d*v))
    for k in range(l):
        out[:,k]=(x[:,k,None,:,None]*np.eye(v)[None,:,None,:]).reshape(n,v,d*v)
        if k:out[:,k]+=A.T@out[:,k-1]
    return out
def system(H,v,A,cold):
    n,l,d=H.shape;vsize=A.shape[0]
    m=matrices(H,A,cold)
    # Joint error of each step and the average accumulated error scaled as a random walk.
    scale=np.sqrt(np.arange(1,13))[None,:,None]
    if cold:
        tri=np.tril(np.ones((12,12)))
        h=np.einsum('ij,njkd->nikd',tri,m)/scale[:,:,:,None]
        z=(tri@v)/scale
    else:h=np.cumsum(m,axis=1)/scale[:,:,:,None];z=np.cumsum(v,axis=1)/scale
    design=np.r_[m.reshape(-1,d*vsize),h.reshape(-1,d*vsize)]
    y=np.r_[v.ravel(),z.ravel()]
    return design,y,2*n*l
def fit(x,labels,cold):
    n,l,d=x.shape
    assert l==12 and d==28 and labels.shape==(n,12,3)
    def center(z):
        mu=z.mean(0);scale=np.sqrt(np.mean((z-mu)**2,axis=(0,1)))
        scale[scale<1e-6]=1.
        return mu.tolist(),scale.tolist(),(z-mu)/scale
    mx,sx,h=center(x);my,sy,v=center(labels)
    mats={}
    for size in (1,3):
        target=v[:,:,:size]
        lag=np.concatenate([np.zeros((n,1,size)),target[:,:-1]],axis=1)
        z=np.concatenate([h,lag],axis=2)
        coef=ridge(z.reshape(-1,d+size),target.reshape(-1,size),n*l,cold)
        A=coef[d:];B=coef[:d]
        m,y,samples=system(h,target,A,cold)
        r=ridge(m,y,samples,cold).reshape(d,size)
        if size==3:
            flat=ridge(h.reshape(-1,d),target.reshape(-1,size),n*l,cold)
            mats['Flat']=dict(A=np.zeros_like(A).tolist(),B=flat.tolist())
            mats['Step']=dict(A=A.tolist(),B=B.tolist())
        mats['Roll' if size==3 else 'Body']=dict(A=A.tolist(),B=r.tolist())
    return dict(mx=mx,sx=sx,my=my,sy=sy,models=mats)
def predict(x,model,cold):
    h=(x-model['mx'])/model['sx'];out={}
    for k,m in model['models'].items():
        A=np.array(m['A']);dim=len(A)
        impulse=h@np.asarray(m['B'])
        z=propagate(impulse,A,cold)
        out[k]=np.array(model['my'])[:,:dim]+z*np.array(model['sy'])[:dim]
        assert np.isfinite(out[k]).all()
    return out
def synthetic():
    rng=np.random.default_rng(1085)
    x=rng.normal(size=(16,12,28));y=rng.normal(size=(16,12,3));A=rng.normal(size=(3,3))*.1
    for cold in (False,True):
        w=rng.normal(size=(28,3))
        np.testing.assert_allclose(matrices(x,A,cold)@w.ravel(),propagate(x@w,A,cold),rtol=0,atol=1e-10)
    a,b=[fit(x,y,c) for c in (False,True)]
    u=predict(x,a,False);v=predict(x,b,True)
    for k in u:
        np.testing.assert_allclose(u[k],v[k],rtol=0,atol=1e-9)
        np.testing.assert_allclose(predict(x[:1],a,True)[k],u[k][:1],rtol=0,atol=1e-10)
    assert np.linalg.norm(u['Roll']-u['Step'])>1e-5
    return dict(single=True,steps=12,convolution=True,same_transition=True)
