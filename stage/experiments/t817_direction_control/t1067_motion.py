"""Forecast displacements under two fixed suffixes using prefix observations only."""
import math
import numpy as np
from t1057_risk import features,predict
from t1065_margin import calibrated
TIMES=np.arange(1,33,dtype=float)*.2
DT=np.arange(1,321,dtype=float)*.02
def nominal(t=TIMES):
    u=np.zeros((2,len(t),3));u[:,:,0]=t*.058
    u[1,:,0]-=np.minimum(t,2.4)*.023
    return u
BASE=nominal()
def describe(x,cold):
    x=np.asarray(x,float)
    assert x.shape==(19,120) and np.isfinite(x).all()
    f=features(x,cold)
    if f is None:return None
    a,b=f[:2];side=a[2];theta=a[10]*side
    ex=a[8];ey=a[9]*side
    assert side==-b[2]
    p=[]
    for h,z in zip((.5,1.),[a,b]):
        s=z[2];cy=s*(z[4]-z[5]*h-z[6]*(3.6-h))
        p.append([z[3],cy,-s*z[6],z[7]])
    act=x[:,[53,54,55,117,118]]
    yaw=np.unwrap(np.arctan2(x[:,49],x[:,50]))
    assert abs(theta-(yaw[0]-yaw[-1]))<1e-7
    dx=yaw[-4]-yaw[-1]
    v=x[-4,51:53]-np.array([[math.cos(dx),-math.sin(dx)],[math.sin(dx),math.cos(dx)]])@x[-1,51:53]
    u=[*act[-1],*act[-3:].mean(0),*x[-1,51:53],theta,dx,*v,
       side,a[6],b[6],side*a[6],side*b[6],side*p[0][1],-side*p[1][1],
       side*act[-1,4],side*act[-1,3],act[-1,4]**2]
    return dict(x=u,origin=[ex,ey,theta],people=p,features=f)
def target(pos,cold):
    t0=pos[0];u=pos[1:]-t0
    if cold:
        z=(u[:,0]+1j*u[:,1])*np.exp(-1j*t0[2])
        return np.stack([z.real,z.imag,u[:,2]],1)
    c,s=np.cos(t0[2]),np.sin(t0[2])
    return u@np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def fit(X,Y,ids,cold):
    a=X[ids];mu=a.mean(0);sd=a.std(0);sd[sd<1e-6]=1.
    z=np.c_[np.ones(len(a)),(a-mu)/sd];assert np.isfinite(Y[ids,:,:12]).all()
    dim=z.shape[1];I=np.eye(dim);I[0,0]=0.
    out=[];ns=[];cov=None
    for j in [0,1]:
        ws=[];counts=[]
        for k in range(32):
            y=Y[ids,j,k]-BASE[j,k];m=np.isfinite(y).all(1)
            b=z[m];r=y[m];n=len(r);assert n>dim
            pen=I*(n*.01);counts.append(n)
            if cold:
                aug=np.vstack([b,np.sqrt(pen)])
                w=np.linalg.lstsq(aug,np.vstack([r,np.zeros((dim,3))]),rcond=None)[0]
                if cov is None:
                    ri=np.linalg.inv(np.linalg.qr(aug,mode='r'));cov=ri@ri.T
            else:
                G=b.T@b+pen;w=np.linalg.solve(G,b.T@r)
                if cov is None:cov=np.linalg.inv(G)
            ws.append(w)
        out.append(ws);ns.append(counts)
    return dict(mu=mu.tolist(),sd=sd.tolist(),cov=cov.tolist(),weights=np.array(out).tolist(),n=ns)
def infer(desc,m,cold):
    z=np.r_[1.,(np.asarray(desc['x'])-m['mu'])/m['sd']]
    w=np.asarray(m['weights']);cov=np.asarray(m['cov'])
    if cold:
        pose=BASE+np.einsum('abcd,c->abd',w,z)
        scale=math.sqrt(1+math.fsum(z[i]*np.dot(a,z) for i,a in enumerate(cov)))
    else:
        pose=BASE+z@w
        scale=math.sqrt(1+z@cov@z)
    return pose,float(scale)
def interp(p,cold):
    p=np.concatenate((np.zeros((2,1,3)),p),axis=1)
    if cold:
        xx=np.r_[0,TIMES]
        return np.array([[np.interp(DT,xx,a) for a in b.T] for b in p]).transpose(0,2,1)
    i=np.arange(320)//10;t=((np.arange(320)%10+1)/10.)[None,:,None]
    return (1-t)*p[:,i]+t*p[:,i+1]
def gaps(d,pose,cold):
    x,y,h=d['origin'];m=np.asarray(d['people'])
    if cold:
        r=(pose[:,:,0]+1j*pose[:,:,1])*np.exp(1j*h)+complex(x,y)
        g=m[:,0,None]+1j*(m[:,1,None]+m[:,2,None]*DT)
        local=(g[None]-r[:,None])*np.exp(-1j*(h+pose[:,None,:,2]))
        foot=local.real.clip(-.43,.43)+1j*local.imag.clip(-.27,.27)
        dist=abs(local-foot)-m[None,:,3,None]
    else:
        c,s=np.cos(h),np.sin(h)
        a=x+c*pose[:,:,0]-s*pose[:,:,1];b=y+s*pose[:,:,0]+c*pose[:,:,1]
        t=h+pose[:,None,:,2];c,s=np.cos(t),np.sin(t)
        dx=m[None,:,0,None]-a[:,None];dy=m[None,:,1,None]+DT*m[None,:,2,None]-b[:,None]
        dist=np.hypot(np.maximum(abs(dx*c+dy*s)-.43,0.),np.maximum(abs(dy*c-dx*s)-.27,0.))-m[None,:,3,None]
    return dist.min(2).reshape(-1).tolist()
def project(d,m,cold,extra):
    pose,scale=infer(d,m,cold);p=interp(pose,cold)
    out=dict(value=gaps(d,p,cold),scale=scale)
    if extra:
        base=nominal(DT);lon=base.copy();lon[:,:,0]=p[:,:,0]
        turn=p.copy();turn[:,:,0]=base[:,:,0]
        geo=gaps(d,base,cold)
        np.testing.assert_allclose(geo,[z[0] for z in d['features'][2:]],atol=1e-9,rtol=0)
        out.update(pose=pose.tolist(),long=gaps(d,lon,cold),turn=gaps(d,turn,cold),geo=geo)
    return out
def decide(p,old,q):
    pt=old['components'][:2]+p['value']
    b=old['buffer'][:2]+[p['scale']*v for v in q]
    both=lambda v:[min(v[0],v[1],v[j],v[j+1]) for j in [2,4]]
    lo=both([x-v for x,v in zip(pt,b)]);joint=both(pt)
    return dict(components=pt,buffer=b,adjusted=lo,calibrated=[x>.05+1e-12 for x in lo],
                joint=joint,point=[x>=.05 for x in joint])
def previous(d,model,q,cold):
    f=d['features'];v=predict(f,model,cold)
    return dict(**v,**calibrated(dict(v,features=f),model,q,cold))
