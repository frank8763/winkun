"""Delayed information on observed U trajectories. Never used for the early decision."""
import math
import numpy as np
import t1079_dynamics as rr
CUTS=(6,9,11)
KEYS=('Original','Reset','Coast','Recent','Direct','Multi')
def feature(states,pre,j,cold):
    assert states.shape==(19+j,120) and j in CUTS
    a=states[18:].astype(float)
    g=a[:,51:53]*10000.
    if cold:
        d=np.array([math.hypot(*z) for z in g])
        h=np.array([d[0]-u for u in d[1:]])
        dx=d[:-1]-d[1:]
    else:
        d=np.linalg.norm(g,axis=1)
        h=d[0]-d[1:];dx=-np.diff(d)
    m=a[-3:,[53,54,55,117,118]]
    v=np.r_[pre[0],pre[17:21],a[-1,51:53],m[-1],m.mean(0),m[-1]-m[0],dx[-3:],np.mean(dx),np.std(dx)]
    assert len(v)==27 and np.isfinite(v).all()
    return dict(x=v.tolist(),progress=h.tolist())

def fit(x,y,j,cold):
    y=rr.accumulated(y[:,j:,:3],cold)
    return dict(Direct=rr.solve(x,y[:,:,0],0,cold),Multi=rr.solve(x,y.reshape(len(x),-1),2,cold))
def predict(m,x,h,p,j,cold):
    assert h.shape==(len(x),j) and p.shape==(len(x),12)
    dt=np.arange(1,13-j)
    v=dict(Reset=p[:,j:]-p[:,j-1:j],Coast=np.tile(11.6*dt,(len(x),1)),
           Recent=(h[:,j-1:j]-h[:,j-4:j-3])*dt/3)
    for name,w in m.items():
        y=rr.infer(x,w,cold).reshape(len(x),12-j,-1)
        v[name]=y[:,:,0]
    out={'Original':p}
    for k,u in v.items():
        if cold:
            out[k]=np.array([list(b)+[b[-1]+z for z in a] for b,a in zip(h,u,strict=True)])
        else:out[k]=np.c_[h,h[:,-1:]+u]
    return out

def metrics(y,v,j,cold):
    def mean(x):return math.fsum(x.ravel())/x.size if cold else float(np.mean(x))
    def summary(a,b,r):
        sign=lambda z:np.where(abs(z)<=1e-6,0,np.sign(z))
        t,p,ref=(rr.delta(x,cold) for x in (a,b,r))
        hit=sign(t)*sign(p)>0;old=sign(t)*sign(ref)>0
        err=p-t
        per=np.mean(err**2,axis=1)-np.mean((ref-t)**2,axis=1)
        return dict(point=math.sqrt(mean((a-b)**2)),response=math.sqrt(mean(err**2)),zero=math.sqrt(mean(t*t)),
                    amp=math.sqrt(mean(p*p)),hit=int(hit.sum()),n=int(hit.size),ties=int((sign(p)==0).sum()),
                    gain=int((hit&~old).sum()),loss=int((old&~hit).sum()),positive_families=int((per.reshape(-1,4).mean(1)<-1e-10).sum()),
                    median=float(np.median(abs(err))),p90=float(np.quantile(abs(err),.9)))
    def parts(u):
        return dict(future=u[:,j:]-u[:,j-1:j],total=u[:,j:],end=u[:,11:12],
                    net=u[:,11:12]-u[:,j-1:j],step=np.diff(u[:,j-1:],axis=1))
    a=parts(y);b=parts(v['Original'])
    out={}
    for name,p in v.items():
        q=parts(p)
        out[name]={k:summary(t,q[k],b[k]) for k,t in a.items()}
    return out

def synthetic():
    rng=np.random.default_rng(1081)
    a=rng.normal(size=(31,120));x=rng.normal(size=(128,27));y=rng.normal(size=(128,12,5))
    for j in CUTS:
        f=feature(a[:19+j],x[0],j,False)
        b=a.copy();b[19+j:]=np.nan
        g=feature(b[:19+j],x[0],j,True)
        for k in f:np.testing.assert_allclose(f[k],g[k],rtol=0,atol=1e-10)
        h=rng.normal(size=(128,j))
        p=y[:,:,0]
        m,n=[predict(fit(x,y,j,c),x,h,p,j,c) for c in (False,True)]
        for k in KEYS:
            np.testing.assert_allclose(m[k],n[k],rtol=0,atol=1e-10)
            if k!='Original':np.testing.assert_array_equal(m[k][:,:j],h)
        np.testing.assert_allclose(m['Reset'][:,j:]-h[:,-1:],p[:,j:]-p[:,j-1:j],atol=1e-10)
    return dict(no_lookahead=True,origins=list(CUTS),increment_identity=True)
