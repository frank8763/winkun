"""Sequential U observations only. Goal-anchored scan registration and shared remaining-horizon readout."""
import numpy as np
import math
from t1005_beams import ANGLE
from t1083_surface import projected
import t1079_dynamics as rr
CUTS=range(1,12)
KEYS=('Range','Pose','Cruise','Predict')
def observe(x,d,cold):
    # Preserve the original 3.6 s alignment. Infer each new relative yaw independently.
    assert 20<=len(x)<=30
    x=np.asarray(x,float);k=len(x)-19
    g=x[-1,51:53]*10;g0=x[18,51:53]*10
    angle=d['origin'][2];goal=np.array(d['origin'][:2])+g0@np.array([[math.cos(angle),math.sin(angle)],[-math.sin(angle),math.cos(angle)]])
    # Closest short returns near either projected circumference. No object IDs.
    f=np.asarray(d['people']);cen=f[:,:2].copy();cen[:,1]+=f[:,2]*k*.2
    initial=angle+math.atan2(x[18,49],x[18,50])-math.atan2(x[-1,49],x[-1,50])
    ranges=x[-1,:48]*6
    v=ranges[:,None]*np.c_[np.cos(ANGLE),np.sin(ANGLE)]+[.48,0]-g
    v=v[ranges<2]
    def rot(h):return np.array([[math.cos(h),math.sin(h)],[-math.sin(h),math.cos(h)]])
    dist=np.linalg.norm((goal+v@rot(initial))[:,None,:]-cen,axis=2)
    err=abs(dist-f[:,3]);sel=err.min(1)<.04
    ids=err.argmin(1)[sel];w=v[sel];radius=f[ids,3]
    u=goal-cen[ids];h=initial;valid=False
    if len(w):
        for _ in range(8):
            if cold:
                z=(w[:,0]+1j*w[:,1])*np.exp(1j*h)
                q=z+u[:,0]+1j*u[:,1];res=abs(q)**2-radius**2
                j=2*(np.conj(q)*1j*z).real
                den=math.fsum(float(b*b) for b in j)
                num=math.fsum(float(a*b) for a,b in zip(res,j))
            else:
                z=w@rot(h);q=z+u
                res=(q*q).sum(1)-radius**2
                j=2*(q[:,1]*z[:,0]-q[:,0]*z[:,1]);den=j@j;num=j@res
            if den<1e-12:break
            h-=float(num/den)
        else:valid=abs(h-initial)<.1 and np.max(abs(np.linalg.norm(w@rot(h)+u,axis=1)-radius))<.002
    if not valid:h=initial
    if cold:
        z=complex(*g0)-complex(*g)*np.exp(1j*(h-angle))
        p=[z.real,z.imag,h-angle]
    else:p=[*(g0-g@rot(h-angle)),h-angle]
    return p,bool(valid),len(ids),float(np.linalg.norm(g0)-np.linalg.norm(g))

def features(states,p,k):
    a=states[-3:,[53,54,55,117,118]].astype(float)
    q=np.vstack([np.zeros(3),p]);inc=np.diff(q,axis=0)
    return np.r_[a[-1],a.mean(0),a[-1]-a[0],inc[-1],inc[-3:].mean(0),q[-1]/k,k/12.]
def scan(states,d,cold):
    pose=[];ok=[];rays=[];delta=[];x=[]
    for j in CUTS:
        a=states[:19+j];z,good,n,r=observe(a,d,cold)
        pose.append(z);ok.append(good);rays.append(n);delta.append(r);x.append(features(a,pose,j).tolist())
    return dict(pose=pose,valid=ok,rays=rays,ranges=delta,x=x)

def learn(x,y,cold):
    # Pool origins, never endpoints across a fold. Direct readout for each horizon.
    out=[]
    for h in CUTS:
        n=12-h
        p=x[:,:n].reshape(-1,x.shape[-1])
        v=(y[:,h:]-y[:,:n]).reshape(-1,3)
        out.append(rr.solve(p,v,0,cold))
    return out
def future(x,models,j,cold):
    return np.stack([rr.infer(x[:,j-1],m,cold) for m in models[:12-j]],axis=1)
def paths(z,base,j,v,cold):
    now=np.array(z['pose'][:j]);g=np.array(z['ranges'][:j])
    out={}
    for k in KEYS:
        p=base.copy()
        if k=='Range':
            p[:j,0]=g;p[j:,0]+=g[-1]-base[j-1,0]
        else:
            p[:j]=now
            if k=='Pose':p[j:]+=now[-1]-base[j-1]
            if k=='Cruise':
                p[j:12]=now[-1]+np.arange(1,13-j)[:,None]*np.array([.0116,0.,0.])
            if k=='Predict':p[j:12]=now[-1]+v
            if k in ('Predict','Cruise'):p[12:]+=p[11]-base[11]
        out[k]=p
    return out
def score(path,d,base,cal,cold):
    gap=projected(path,d,cold,1).min(0)
    past=min(np.subtract(base['components'][:2],base['buffer'][:2]))
    result=[]
    for b in (cal['tilt'],cal['envelope']):
        if cold:result.append(min(past,*[float(g-r/1000) for g,r in zip(gap,b)]))
        else:result.append(float(min(past,np.min(gap-np.array(b)/1e3))))
    return result
def test():
    rng=np.random.default_rng(1087)
    x=rng.normal(size=(16,11,25));y=rng.normal(size=(16,12,3))
    m,n=[learn(x,y,c) for c in (False,True)]
    for j in CUTS:
        a=future(x,m,j,False);xx=x.copy();xx[:,j:]=np.nan
        np.testing.assert_allclose(a,future(xx,n,j,True),rtol=0,atol=1e-9)
        assert a.shape==(16,12-j,3)
    s=np.zeros((30,120));s[:,:48]=1;s[:,50]=1;s[:,51]=.08
    d=dict(origin=[0,0,0],people=[[1.,0.,0.,.22],[-1.,0.,0.,.22]])
    for c in (False,True):
        assert not any(scan(s,d,c)['valid'])
        r=ANGLE[23];s[:,23]=.3/6
        d['people'][0]=[.48+.3*math.cos(r)+.22,.3*math.sin(r),0.,.22]
        assert all(scan(s,d,c)['valid']);s[:,23]=1
    return dict(one_ray=True,no_lookahead=True,empty=True,models=11)

