"""Separate displacement at a fixed rear speed from the conditional slope. SI units."""
import math
import numpy as np
from t1072_residual import design
from t1067_motion import BASE, interp, gaps, decide

METHODS=('B','S','I','J')
NOMINAL=BASE[0,:,0]
DYNAMIC=[0,1,2,3,4,5,26,27,25,22] # indices after dropping 18,20,22


def features(states,aligned,original,cold):
    x=design(states,aligned,original,cold)
    r=(abs(aligned['people'][1][2])-.245)/.03
    a=[v for i,v in enumerate(x) if i not in (18,20,22)]
    a += [x[4]-x[9], math.fsum(x[26:29])-.6*x[0]]
    assert len(a)==28 and a[25]==x[28] and a[22]==x[25]
    return [float(r),*a]


def standard(x,ids):
    mu=x[ids].mean(0);sd=x[ids].std(0)
    sd[sd<1.e-6]=1.
    return dict(mu=mu.tolist(),sd=sd.tolist())


def matrices(x,norm):
    r=x[:,0:1]
    a=(x[:,1:]-norm['mu'])/norm['sd']
    b=np.c_[np.ones(len(a)),a]
    h=np.c_[np.ones(len(a)),a[:,DYNAMIC]]
    return b,h,np.c_[b,r*h]


def ridge(X,y,cold):
    n,d=X.shape
    penalty=np.eye(d);penalty[0,0]=0
    if cold:
        left=np.vstack((X/math.sqrt(n),.1*penalty))
        return np.linalg.lstsq(left,np.r_[y/math.sqrt(n),np.zeros(d)],rcond=None)[0]
    return np.linalg.solve(X.T@X+.01*n*penalty,X.T@y)


def fit(x,y,ids,cold):
    assert x.shape[1]==29 and y.shape==(len(x),32)
    indices=set(map(int,ids))
    assert all((i^2) in indices for i in indices)
    norm=standard(x[:,1:],ids)
    b,h,j=matrices(x,norm)
    params=dict(level=[],slope=[],constant=[],joint=[],support=[],norm=norm)
    for k in range(32):
        target=y[:,k]-NOMINAL[k]
        if cold:
            used=[];loc=[];rates=[]
            for i in sorted(indices):
                if i%4>=2 or not all(math.isfinite(target[z]) for z in (i,i+2)):continue
                assert x[i,0]<0<x[i+2,0]
                u,v=np.linalg.solve([[1.,x[i,0]],[1.,x[i+2,0]]],target[[i,i+2]])
                used.extend([i,i+2]);loc.extend([u,u]);rates.extend([v,v])
            idx=np.array(used);level=np.array(loc);slope=np.array(rates)
        else:
            low=ids[(ids%4<2)&np.isfinite(target[ids])&np.isfinite(target[ids^2])]
            high=low+2
            assert np.all((x[low,0]<0)&(x[high,0]>0))
            rate=(target[high]-target[low])/(x[high,0]-x[low,0])
            level=np.repeat(target[low]-rate*x[low,0],2)
            slope=np.repeat(rate,2)
            idx=np.column_stack([low,high]).ravel()
        assert len(idx)>0 and (k>=12 or len(idx)==len(ids))
        np.testing.assert_allclose(level+x[idx,0]*slope,target[idx],atol=1.e-14,rtol=0)
        params['level'].append(ridge(b[idx],level,cold).tolist())
        params['slope'].append(ridge(h[idx],slope,cold).tolist())
        params['constant'].append(float(slope.mean()))
        params['joint'].append(ridge(j[idx],target[idx],cold).tolist())
        params['support'].append(len(idx)//2)
    return params


def infer(x,model,cold):
    a,h,j=matrices(np.asarray([x]),model['norm'])
    def dot(matrix,name):
        if cold:return np.array([math.fsum(v*w for v,w in zip(matrix[0],row,strict=True)) for row in model[name]])
        return np.array(model[name])@matrix[0]
    level=NOMINAL+dot(a,'level')
    slope=dot(h,'slope')
    return dict(B=level,S=level+x[0]*np.array(model['constant']),I=level+x[0]*slope,J=NOMINAL+dot(j,'joint'))


def project(lon,pose,alignment,cold):
    p=np.array(pose,copy=True)
    p[0,:,0]=lon
    return gaps(alignment,interp(p,cold),cold)[:2]


def apply(val,base):
    values=base['components'][:2]+list(val)+base['components'][4:]
    low=np.subtract(values,base['buffer'])
    lower=[min(low[0],low[1],low[j],low[j+1]) for j in (2,4)]
    joint=[min(values[0],values[1],values[j],values[j+1]) for j in (2,4)]
    assert base['buffer'][2:4]==[0.,0.]
    assert lower[1]==base['adjusted'][1] and joint[1]==base['joint'][1]
    return dict(components=values,buffer=base['buffer'],adjusted=list(map(float,lower)),joint=joint,
                point=[v>=.05 for v in joint],calibrated=[bool(v>.05+1e-12) for v in lower])


def synthetic():
    rng=np.random.default_rng(1074)
    x=rng.normal(size=(128,29))
    x[:,0]=np.where(np.arange(128)%4<2,-1.,1.)
    x[:,1:]=x[np.arange(128)&~2,1:]
    y=NOMINAL[None,:]+(.001*x[:,1]+.002*x[:,0]*x[:,2])[:,None]
    y[2::4,31]=np.nan
    normal,qr=[fit(x,y,np.arange(len(x)),cold) for cold in (False,True)]
    assert normal['support']==[64]*31+[32]
    for name in ('level','slope','joint','constant'):
        np.testing.assert_allclose(normal[name],qr[name],atol=1e-11,rtol=0)
    estimates=[infer(row,normal,False) for row in x]
    mse=lambda key:np.mean([(z[key][0]-a[0])**2 for z,a in zip(estimates,y,strict=True)])
    assert mse('I')<mse('S') and np.array_equal(estimates[0]['B'],estimates[2]['B'])
    assert all(np.isfinite(z[key]).all() for z in estimates for key in METHODS)
    return dict(pair_interpolation=True,interaction=True,censorship=True)

