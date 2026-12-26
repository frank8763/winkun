"""CUDA rotation matrices, masked normal equations and cylinder projection."""
from t1205_io import *
import torch as t
from t1177_gpu import Device
import math,itertools
def gpu(x):return t.as_tensor(x,device='cuda',dtype=t.float64)
def features(h,a,r):
    u=((a[0]+1)*.5)**2
    return np.r_[np.c_[h[:,53:56],h[:,113:119]].ravel(),a,u*np.array([1.,a[1],a[1]**2]),np.asarray(r['corrections'])[-2:,0,:].ravel()]

def channels(q,model):
    z=gpu(q)
    w,a,b,c=z[:,:,3:7].unbind(2)
    mat=t.stack([1-2*(b*b+c*c),2*(a*b-w*c),2*(a*c+w*b),
                 2*(a*b+w*c),1-2*(a*a+c*c),2*(b*c-w*a),
                 2*(a*c-w*b),2*(b*c+w*a),1-2*(a*a+b*b)],2).reshape(*w.shape,3,3)
    h=t.atan2(mat[:,:,1,0],mat[:,:,0,0])
    turn=h-h[:,:1]
    shift=z[:,:,:2]-z[:,:1,:2]
    vals=[shift[:,:,1]*h[:,:1].cos()-shift[:,:,0]*h[:,:1].sin(),t.atan2(turn.sin(),turn.cos())]
    for i,sgn in enumerate([1.,-1.]):
        center=mat@gpu([-.3,sgn*.27,-.12])
        x,y=center[...,0],center[...,1]
        u,v,_,_=model['geom_quat'][29+2*i]
        s=z[:,:,11+i]
        r=1-2*v*v
        n=(mat@t.stack([r*s.sin(),t.full_like(s,-2*u*v),r*s.cos()],2).unsqueeze(-1)).squeeze(-1)
        X,Y,Z=n.unbind(-1)
        vals.extend([x*h.cos()+y*h.sin(),y*h.cos()-x*h.sin(),
                   t.atan2(X*h.cos()+Y*h.sin(),X*h.sin()-Y*h.cos()),t.asin(Z)])
    return (1000*t.stack(vals,2)).cpu().numpy()

def fit(x,y,L,train,test):
    X=gpu(x);Y=gpu(y[train]).transpose(0,1)
    H=X[train]
    mu=H.mean(0);sd=H.std(0,unbiased=False).clamp_min(1e-6)
    z=((X-mu)/sd).clamp(-6,6)
    x0=z[train]
    mask=(gpu(L[train])[None,:]>gpu(np.arange(300))[:,None]).double().unsqueeze(2)
    count=mask.sum(1,keepdim=True)
    assert count.min()>0
    xm=(mask*x0).sum(1,keepdim=True)/count
    ym=(mask*Y).sum(1,keepdim=True)/count
    A=mask*(x0-xm)
    cov=A.transpose(1,2)@A/count+.1*t.eye(73,dtype=t.float64,device='cuda')
    W=t.cholesky_solve(A.transpose(1,2)@(Y-ym)/count,t.linalg.cholesky(cov))
    b=ym-xm@W
    p=(z[test]@W+b).transpose(0,1)
    return t.stack([mu,sd]).cpu().numpy(),t.cat((b,W),1).cpu().numpy(),p.cpu().numpy()

def project(q,people,base,delta,kind,model):
    dev=Device()
    z=gpu(q).clone()
    corr=gpu(delta)/1000
    w,x,y,k=z[:,0,3:7].unbind(1)
    h=t.atan2(2*(w*k+x*y),1-2*(y*y+k*k))
    unit=t.stack([h.cos(),h.sin()],1)
    left=t.stack([-h.sin(),h.cos()],1)
    track=gpu(people)
    a=track[:,None,:,:2]+gpu(np.arange(1,301))[None,:,None,None]*.002*track[:,None,:,2:]
    points=z[:,0,None,None,:2]+a[:,:,:,0:1]*unit[:,None,None,:]+a[:,:,:,1:]*left[:,None,None,:]
    if kind in (1,4):z[:,:,:2]+=left[:,None,:]*corr[:,:,0:1]
    if kind in (2,4):
        w,x,y,k=z[:,:,3:7].clone().unbind(2)
        h=corr[:,:,1]*.5
        a,b=h.cos(),h.sin()
        z[:,:,3:7]=t.stack([a*w-b*k,a*x-b*y,a*y+b*x,a*k+b*w],2)
    tilt=None if kind not in (3,4) else ((gpu(base)[:,:,2:]*.001+corr[:,:,2:]).reshape(-1,8).repeat_interleave(2,0))
    v=z.reshape(-1,13).repeat_interleave(2,0)
    return geometry(dev,v,points.reshape(-1,2),.22,model,tilt).min(1).reshape(len(q),300,2)

def events(d,L):
    z=gpu(d)
    mask=gpu(np.arange(300))[None,:,None]<gpu(L)[:,None,None]
    def first(a):
        return t.where(a.any(1),a.long().argmax(1)+1,0).tolist()
    return [list(v) for v in zip(first((z<=0)&mask),first(z<=0),z[t.arange(len(z),device='cuda'),gpu(L).long()-1].tolist(),
             z.masked_fill(~mask,t.inf).amin(1).tolist(),strict=True)]

def summary(y,p):
    x=gpu(y);z=t.stack([x,x-gpu(p)]).abs()
    both=t.stack([z.mean(1),z.square().mean(1).sqrt()],1).tolist()
    return both+[int((z[1]+1e-10<z[0]).sum()),int((z[0]+1e-10<z[1]).sum())]

# T1182 local projection with an optional wheel-axis and hub override.
def geometry(dev,q0,points,radii,model,tilt=None):
    t=dev.t
    q=q0
    p=points-q[:,:2]
    r=radii
    w,i,j,k=q[:,3:7].unbind(1)
    assert (w*w+i*i+j*j+k*k-1).abs().max().item()<1e-10
    rx=t.stack((1-2*(j*j+k*k),2*(i*j+w*k)),1)
    ry=t.stack((2*(i*j-w*k),1-2*(i*i+k*k)),1)
    rz=t.stack((2*(i*k+w*j),2*(j*k-w*i)),1)
    e=rx/t.linalg.vector_norm(rx,dim=1,keepdim=True)
    dot=lambda a,b:(a*b).sum(1)
    cross=lambda a,b:a[:,0]*b[:,1]-a[:,1]*b[:,0]
    norm=lambda v:t.linalg.vector_norm(v,dim=1)
    u,v=dot(p,e),cross(e,p)
    def rect(a,b,s,h):
        m=a.abs()-s;n=b.abs()-h
        return t.hypot(m.clamp_min(0),n.clamp_min(0))+t.maximum(m,n).clamp_max(0)-r
    planar=[rect(u,v,.43,.27)]+[rect(u+.30,v-z,.12,.035) for z in [.27,-.27]]
    generators=[.43*rx,.27*ry,.10*rz]
    inside=t.ones_like(u,dtype=t.bool)
    best=t.full_like(u,t.inf)
    for n,d in enumerate(generators):
        a,b=[w for h,w in enumerate(generators) if n!=h]
        inside&=cross(d,p).abs()<=cross(d,a).abs()+cross(d,b).abs()
        for m,h in itertools.product([-1,1],repeat=2):
            delta=p-m*a-h*b
            f=(dot(delta,d)/dot(d,d).clamp_min(1.e-32)).clamp(-1,1)
            best=t.minimum(best,norm(delta-f[:,None]*d))
    full=[t.where(inside,0.,best)-r]
    center=[]
    for idx,part in enumerate((29,31,25,27)):
        h,g,_,_=model['geom_quat'][part]
        # Tilted wheel axis in joint coordinates, including the predicted wheel spin.
        s=q[:,[11,12,8,10][idx]]
        sy=-2*h*g;sz=1-2*g*g
        vx=sz*s.sin();vy=t.full_like(s,sy);vz=sz*s.cos()
        if idx>=2:
            steer=q[:,7 if idx==2 else 9]
            vx,vy=steer.cos()*vx-steer.sin()*vy,steer.sin()*vx+steer.cos()*vy
        ax=vx[:,None]*rx+vy[:,None]*ry+vz[:,None]*rz
        az=vx*2*(i*k-w*j)+vy*2*(j*k+w*i)+vz*(1-2*(i*i+j*j))
        hxy=norm(ax)
        assert (hxy>.5).all() and (hxy**2+az**2-1).abs().max().item()<1e-9
        delta=p+(.30 if idx<2 else -.30)*rx-(.27 if idx%2==0 else -.27)*ry+.12*rz
        if tilt is not None and idx<2:
            col=4*idx
            dx,dy,alpha,el=tilt[:,col:col+4].unbind(1)
            perp=t.stack([-e[:,1],e[:,0]],1)
            delta=p-dx[:,None]*e-dy[:,None]*perp
            hxy=el.cos()
            az=el.sin()
            ax=hxy[:,None]*(alpha.sin()[:,None]*e-alpha.cos()[:,None]*perp)
        center.append(rect(dot(delta,e),cross(e,delta),.12,.035))
        unit=ax/hxy[:,None]
        a=(dot(unit,delta).abs()-.035*hxy).clamp_min(0)
        b=cross(unit,delta).abs()
        radius=.12*az.abs()
        # Projection onto a convex elliptical disk with the segment already removed.
        lo=t.zeros_like(a);hi=1+.12*(a+b)
        for _ in range(64):
            mid=(lo+hi)*.5
            above=(radius*a/(radius**2+mid))**2+(.12*b/(.0144+mid))**2>1
            lo=t.where(above,mid,lo);hi=t.where(above,hi,mid)
        d=t.hypot(a*hi/(radius**2+hi),b*hi/(.0144+hi))
        inside_disk=(a<=radius*t.sqrt((1-(b/.12)**2).clamp_min(0)))&(b<=.12)
        full.append(t.where(inside_disk,0.,d)-r)
    m=t.stack(full,1)
    assert m.is_cuda and m.dtype==t.float64 and t.isfinite(m).all()
    return m.cpu().numpy()
