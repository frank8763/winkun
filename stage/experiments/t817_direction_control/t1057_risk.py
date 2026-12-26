"""Six physically separated offline clearance estimates. No action interface."""
import math
import numpy as np
from t1005_beams import clusters

def track(x,j,cold):
    parts=clusters(x,j,cold)
    # Only rays along the relevant lateral crossing, ignore the distant third object.
    parts=[a[abs(a[:,0])<1.65] for a in parts]
    k=max(range(len(parts)),key=lambda i:len(parts[i]))
    if len(parts[k])<3:return None
    a=parts[k];h=(.5,1.)[j]
    def ls(A,b):
        if np.linalg.matrix_rank(A)<A.shape[1]:return None
        if cold:
            q,r=np.linalg.qr(A,mode='reduced')
            return np.linalg.solve(r,q.T@b)
        return np.linalg.lstsq(A,b,rcond=None)[0]
    init=ls(np.c_[2*a,np.ones(len(a))],(a*a).sum(1))
    if init is None:return None
    vx=-math.copysign(.22,next(z for z in parts if len(z))[0,1])
    p=np.array([init[0],init[1]-vx*k*.2,vx,vx,.225**2])
    time=np.repeat(np.arange(len(parts))*.2,list(map(len,parts)))
    a,b=np.minimum(time,h),np.maximum(time-h,0.)
    u,v=np.concatenate(parts).T
    for _ in range(8):
        dx=u-p[0];dy=v-p[1]-p[2]*a-p[3]*b
        step=ls(np.c_[2*dx,2*dy,2*dy*a,2*dy*b,np.ones(len(a))],dx*dx+dy*dy-p[4])
        if step is None:return None
        p+=step
    if not (np.isfinite(p).all() and .1**2<p[4]<.4**2 and max(abs(p[2:4]))<1.):return None
    p[4]=math.sqrt(p[4])
    return p

def features(states,cold=False):
    if len(states)!=19:return None
    x=np.asarray(states,float)
    result=[]
    for j in (0,1):
        p=track(x,j,cold)
        if p is None:return None
        cx,y,v,w,r=p;h=(.5,1.)[j]
        angles=np.arctan2(x[0,49],x[0,50])-np.arctan2(x[:,49],x[:,50])
        c,s=np.cos(angles),np.sin(angles)
        ex=10*(x[0,51]-x[:,51]*c+x[:,52]*s)
        ey=10*(x[0,52]-x[:,51]*s-x[:,52]*c)
        def gap(t,xx,yy,co,si):
            dx=cx-xx;dy=y+v*np.minimum(t,h)+w*np.maximum(t-h,0)-yy
            if cold:
                g=[math.hypot(max(0,abs(a*u+b*z)-.43),max(0,abs(b*u-a*z)-.27))-r
                   for a,b,u,z in zip(dx,dy,np.broadcast_to(co,len(t)),np.broadcast_to(si,len(t)))]
            else:
                g=np.hypot(np.maximum(0,abs(dx*co+dy*si)-.43),np.maximum(0,abs(dy*co-dx*si)-.27))-r
            i=int(np.argmin(g));return float(g[i]),float(t[i])
        hist=gap(np.arange(19)*.2,ex,ey,c,s)
        dt=np.arange(1,321)*.02
        seq=[hist]
        for speed in (.058,.035):
            ds=np.minimum(dt,2.4)*speed+np.maximum(0,dt-2.4)*.058
            seq.append(gap(3.6+dt,ex[-1]+ds*c[-1],ey[-1]+ds*s[-1],c[-1],s[-1]))
        side=math.copysign(1,y)
        result.append([[g,at,side,cx,abs(y),abs(v),abs(w),r,ex[-1],ey[-1]*side,angles[-1]*side,
                        *x[-1,53:56],x[0,51],x[0,52]*side,side*(at-3.6),max(0,at-6.)] for g,at in seq])
    return np.array(result).transpose(1,0,2).reshape(6,-1).tolist()

def fit(x,y,groups,cold):
    x,y,groups=np.asarray(x),np.asarray(y),np.asarray(groups)
    def solve(ids):
        X=x[ids];z=y[ids]-X[:,0];mu=X.mean(0);sd=X.std(0)
        sd[sd<1.e-6]=1.
        Z=np.c_[np.ones(len(X)),(X-mu)/sd];reg=np.eye(Z.shape[1])*(.001*len(X));reg[0,0]=0.
        if cold:
            aug=np.vstack([Z,np.sqrt(reg)])
            b=np.linalg.lstsq(aug,np.r_[z,np.zeros(Z.shape[1])],rcond=None)[0]
            _,rr=np.linalg.qr(aug);ir=np.linalg.inv(rr);inv=ir@ir.T
        else:
            G=Z.T@Z+reg
            b=np.linalg.solve(G,Z.T@z);inv=np.linalg.inv(G)
        return dict(mu=mu.tolist(),sd=sd.tolist(),b=b.tolist(),cov=inv.tolist())
    valid=np.isfinite(y)
    residual=[]
    for k in sorted(set(groups)):
        model=solve(valid&(groups!=k))
        for z,label in zip(x[valid&(groups==k)],y[valid&(groups==k)]):
            hat,scale=infer(z,model,cold)
            residual.append((hat-label)/scale)
    m=solve(valid)
    m.update(q=max(0.,float(sorted(residual)[math.ceil(.95*len(residual))-1])),n=int(valid.sum()))
    return m

def infer(x,m,cold=False):
    z=np.r_[1.,(np.array(x)-m['mu'])/m['sd']]
    if cold:
        val=math.fsum(a*b for a,b in zip(z,m['b']))
        lev=math.fsum(z[i]*math.fsum(a*b for a,b in zip(z,row)) for i,row in enumerate(m['cov']))
    else:val=z@m['b'];lev=z@np.array(m['cov'])@z
    return float(x[0]+val),math.sqrt(1+lev)

def predict(x,models,cold=False):
    if x is None:return dict(components=None,allow=[False,False],point=[False,False],joint=None)
    values=[infer(a,b,cold) for a,b in zip(x,models,strict=True)]
    comp=[v for v,s in values];margin=[s*m['q'] for (v,s),m in zip(values,models)]
    lo=[y-d for y,d in zip(comp,margin)]
    def both(y):return [min(y[:2]+y[j:j+2]) for j in (2,4)]
    joint=both(comp)
    return dict(components=comp,margin=margin,joint=joint,lower=both(lo),
                allow=[z>=.05 for z in both(lo)],point=[z>=.05 for z in joint])
