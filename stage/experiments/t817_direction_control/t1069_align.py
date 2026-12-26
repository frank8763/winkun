"""Common-goal alignment. No true pose, identity, or scene metadata in estimator."""
import numpy as np
from t1005_beams import clusters
import t1067_motion as motion

def solve(goal,ray,k,j,z,cold):
    # Ray endpoints relative to the current goal, before rotation.
    if len(k)<28 or len(np.unique(k))!=19:return None
    ts=.2*k; switch=np.where(j==0,.5,1.)
    a,b=np.minimum(ts,switch),np.maximum(ts-switch,0.)
    eye=np.eye(19)[k,1:]
    for _ in range(8):
        theta=np.r_[0.,z[10:]][k];p=z[:10].reshape(2,5)[j]
        if cold:
            r=(ray[:,0]+1j*ray[:,1])*np.exp(1j*theta)
            delta=r+complex(*goal)-(p[:,0]+1j*(p[:,1]+a*p[:,2]+b*p[:,3]))
            jac=np.column_stack([np.where(j==s,c,0.) for s in (0,1)
                for c in (-2*delta.real,-2*delta.imag,-2*delta.imag*a,-2*delta.imag*b,-np.ones(len(j)))])
            J=np.column_stack([jac,eye*(2*(np.conj(delta)*1j*r).real)[:,None]])
            q,t=np.linalg.qr(J,mode='reduced')
            if np.min(abs(t.diagonal()))<1e-11:return None
            step=np.linalg.solve(t,q.T@(p[:,4]-abs(delta)**2))
        else:
            c,s=np.cos(theta),np.sin(theta)
            rx=c*ray[:,0]-s*ray[:,1];ry=c*ray[:,1]+s*ray[:,0]
            x=goal[0]+rx-p[:,0];y=goal[1]+ry-p[:,1]-a*p[:,2]-b*p[:,3]
            j0=np.c_[2*x,2*y,2*y*a,2*y*b,np.ones(len(x))]
            jac=np.c_[j0*(1-j[:,None]),j0*j[:,None],2*eye*(x*ry-y*rx)[:,None]]
            step,_,rank,_=np.linalg.lstsq(jac,x*x+y*y-p[:,4],rcond=None)
            if rank!=28:return None
        z=z+step
    if not np.isfinite(z).all() or any(not (.01<p[4]<.16 and max(abs(p[2:4]))<1.) for p in z[:10].reshape(2,5)):return None
    return z

def align(x,cold):
    x=np.asarray(x,float)
    if x.shape!=(19,120):return None
    d=motion.describe(x,cold)
    if d is None:return None
    yaw=np.unwrap(np.arctan2(x[:,49],x[:,50]));ang=yaw[0]-yaw
    g=x[:,51:53]*10
    ray=[];k=[];j=[];pars=[]
    for h,f in enumerate(d['features'][:2]):
        side=f[2];pars.extend([f[3],side*f[4],-side*f[5],-side*f[6],f[7]**2])
        for t,cloud in enumerate(clusters(x,h,cold)):
            uv=cloud[abs(cloud[:,0])<1.65]-g[0]
            c,s=np.cos(ang[t]),np.sin(ang[t])
            ray.extend(uv@np.array([[c,-s],[s,c]]))
            k.extend([t]*len(uv));j.extend([h]*len(uv))
    z=solve(g[0],np.asarray(ray),np.asarray(k),np.asarray(j),np.r_[pars,ang[1:]],cold)
    if z is None:return None
    theta=z[-1];c,s=np.cos(theta),np.sin(theta)
    xy=g[0]-g[-1]@np.array([[c,s],[-s,c]])
    people=[[cx,y+h*v+(3.6-h)*w,w,np.sqrt(r)] for (cx,y,v,w,r),h in zip(z[:10].reshape(2,5),(.5,1.))]
    return dict(origin=[*xy,theta],people=people,old=d['origin'],angles=z[10:].tolist(),rays=len(ray))

def synthetic():
    for turn in (0.,.13,-.09):
        orig=np.array([1.07,-.03]);t=np.linspace(0,3.6,19);theta=t*turn/3.6
        pars=np.array([[1.13,1.05,-.22,-.26,.23**2],[-.46,-1.45,.23,.27,.22**2]])
        cloud=[];ks=[];js=[]
        for h,(x,y,v,w,r) in zip((.5,1.),pars):
            for k,u in enumerate(t):
                p=x+1j*(y+v*min(u,h)+w*max(u-h,0.))
                for a in np.linspace(-2,2,6):
                    q=(p+np.sqrt(r)*np.exp(1j*a)-complex(*orig))*np.exp(-1j*theta[k])
                    cloud.append([q.real,q.imag]);ks.append(k);js.append(int(h==1.))
        expected=np.r_[pars.ravel(),theta[1:]]
        for cold in (0,1):
            args=[orig,np.array(cloud),np.array(ks),np.array(js)]
            out=solve(*args,expected+.002,cold)
            np.testing.assert_allclose(out,expected,rtol=0,atol=1e-11)
            assert solve(orig,*[a[:-6] for a in args[1:]],expected,cold) is not None
            assert solve(orig,*[a[np.array(ks)!=18] for a in args[1:]],expected,cold) is None
    return dict(cases=3,missing=True,ok=True)
