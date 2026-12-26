"""Recorded, projected, interpolated, and forecast minimum clearance. No fitting."""
from itertools import product
import math,io
import numpy as np
from t990_confirm import _unpack,_read
HALF=np.array([.43,.27,.10])
NAMES=['record','tilted','flat','interpolated','sampled','aligned','forecast']
def frame(q,cold):
    w,x,y,z=q.T
    if cold:
        a=q[:,1:];b=2*np.cross(a[:,None,:],np.eye(3))
        return (np.eye(3)+w[:,None,None]*b+np.cross(a[:,None,:],b)).transpose(0,2,1)
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
        [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
        [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]]).transpose(2,0,1)

def box(delta,q,z,r,cold):
    # Exact horizontal projection of the oriented chassis. A cylinder spans its height.
    rot=frame(q,cold)
    span=abs(rot[:,2])@HALF
    assert np.min(z-span)>0 and np.max(z+span)<.50
    dist=np.full(delta.shape[:2],np.inf)
    corners=np.array(list(product([-1,1],repeat=3)))*HALF
    if cold:
        xy=np.einsum('nij,kj->nki',rot[:,:2],corners)
        for i,j in ((i,j) for i in range(8) for j in range(i) if (i^j) in (1,2,4)):
            v=xy[:,i]-xy[:,j];b=delta-xy[:,j,None]
            u=np.einsum('npd,nd->np',b,v)/np.maximum((v*v).sum(1)[:,None],1.e-30)
            d=np.linalg.norm(b-v[:,None,:]*u.clip(0,1)[:,:,None],axis=2)
            dist=np.minimum(dist,d)
    else:
        mat=rot[:,0,:]+1j*rot[:,1,:]
        p=delta[:,:,0]+1j*delta[:,:,1]
        for j in range(3):
            v=mat[:,j:j+1]*HALF[j]
            for u,w in product([-1,1],repeat=2):
                c=np.roll([0.,u,w],j)*HALF
                b=p-(mat@c)[:,None]
                t=((b*v.conj()).real/np.maximum(abs(v)**2,1e-30)).clip(-1,1)
                dist=np.minimum(dist,abs(b-t*v))
    # Exclude projected interior cases for which edge distance alone is insufficient.
    local=np.einsum("npj,njk->npk",delta,rot[:,:2,:2])
    assert np.all(np.max(abs(local)-HALF[:2],axis=2)>.005) and abs(rot[:,2,:2]).max()<.02
    return dist-r
def planar(delta,theta,r,cold):
    if cold:
        p=(delta[:,:,0]+1j*delta[:,:,1])*np.exp(-1j*theta[:,None])
        d=np.abs(p-p.real.clip(-.43,.43)-1j*p.imag.clip(-.27,.27))
    else:
        x,y=delta.transpose(2,0,1);c=np.cos(theta[:,None]);s=np.sin(theta[:,None])
        d=np.hypot(np.maximum(abs(x*c+y*s)-.43,0.),np.maximum(abs(x*s-y*c)-.27,0.))
    return d-r
def expand(p,n,cold):
    if cold:return np.array([np.interp(np.arange(n+1),np.arange(len(p))*100,v) for v in p.T]).T
    i=np.arange(n)//100;t=(np.arange(n)%100)[:,None]/100
    return np.vstack([p[i]+t*(p[i+1]-p[i]),p[-1]])
def projected(p,d,cold,step=10):
    n=len(p)*100
    a=expand(np.vstack([np.zeros(3),p]),n,cold)[step::step]
    t=np.arange(step,n+1,step)*.002
    h=d['origin'][2];f=np.asarray(d['people'])
    if cold:
        b=(a[:,0]+1j*a[:,1])*np.exp(1j*h)+complex(*d['origin'][:2])
        v=f[:,0]+1j*(f[:,1]+t[:,None]*f[:,2])-b[:,None]
        uv=np.stack([v.real,v.imag],axis=2)
    else:
        u=a[:,:2]@np.array([[np.cos(h),np.sin(h)],[-np.sin(h),np.cos(h)]])+d['origin'][:2]
        uv=np.tile(f[:,:2],(len(a),1,1))-u[:,None,:]
        uv[:,:,1]+=t[:,None]*f[:,2]
    return planar(uv,h+a[:,2],f[:,3],cold)
def example(path,i,card,d,forecast,scene,cold):
    done=_read(path/'DONE.json')
    n=min(5000,done['steps']//100*100)-1800
    assert 1200<=n<=3200
    g=np.load(io.BytesIO(_unpack(path,done,'geometry.npy',240)),allow_pickle=False)[1800:1801+n]
    a=np.frombuffer(_unpack(path,done,'physics.f64',136),'<f8').reshape(-1,17)[1799:1800+n]
    q=a[:,:3];people=a[:,7:11].reshape(-1,2,2);r=np.array(card['radii'][:2])
    np.testing.assert_allclose(q[:,:2],g[:,:2],atol=1e-12,rtol=0)
    v=frame(g[:,3:7],cold)
    np.testing.assert_allclose(np.arctan2(v[:,1,0],v[:,0,0]),q[:,2],atol=1e-10,rtol=0)
    delta=people-q[:,None,:2]
    flat=planar(delta,q[:,2],r,cold)
    tilt=box(delta,g[:,3:7],g[:,2],r,cold)
    u=q[::100]
    interp=expand(u,n,cold)
    interp_gap=planar(people-interp[:,None,:2],interp[:,2],r,cold)
    if cold:
        with np.load(path/'trace.npz',allow_pickle=False) as f:
            p=f['poses'][18:19+n//100]
        np.testing.assert_array_equal(p,u)
        z=((p[1:,0]-p[0,0])+1j*(p[1:,1]-p[0,1]))*np.exp(-1j*p[0,2])
        target=np.stack([z.real,z.imag,p[1:,2]-p[0,2]],axis=1)
    else:
        target=u[1:]-u[0]
        target[:,:2]=target[:,:2]@np.array([[math.cos(u[0,2]),-math.sin(u[0,2])],[math.sin(u[0,2]),math.cos(u[0,2])]])
    pose=np.array(scene,dtype=float)[:n//100].copy()
    pose[:,0]=forecast['lon'][:n//100]
    curves=[g[1:,20:22],tilt[1:],flat[1:],interp_gap[1:],interp_gap[10::10],projected(target,d,cold),projected(pose,d,cold)]
    values=np.array([x.min(0) for x in curves])*1000
    if n==3200:np.testing.assert_allclose(values[-1],np.array(forecast['components'][2:4])*1000,rtol=0,atol=1e-8)
    native=1000*g[1:,20:22]
    # Per-step increment errors. Positive means predicting excess forward motion.
    inc=np.diff(np.r_[0.,pose[:12,0]-target[:12,0]])*1000
    return dict(i=i,knots=n//100,values=values.tolist(),times=(1801+native.argmin(0)).tolist(),
         gap20=(1000*g[10::10,20:22].min(0)).tolist(),increment=inc.tolist(),
         whole=float(g[1:,20:22].min()*1000),surface_level=(1000*(flat[1:]-g[1:,20:22]).mean(0)).tolist(),
         nominal_delta=(1000*np.diff(np.r_[0.,target[:12,0]])-11.6).tolist())
def summary(rows,cold):
    v=np.array([r['values'] for r in rows])
    assert v.shape==(len(rows),7,2)
    def stats(x):
        return dict(mean=math.fsum(x)/len(x),mae=float(np.mean(abs(x))),p90=float(np.quantile(abs(x),.9)),
                    median=float(np.median(x)),max_abs=float(abs(x).max()),n=len(x))
    areas={}
    for j in (0,1):
        mask=abs(v[:,0,j]-50)<=5
        parts={}
        for name,m in [('all',np.ones(len(v),bool)),('critical',mask)]:
            z=v[m,:,j]
            if not len(z):continue
            d=np.diff(z,axis=1)
            np.testing.assert_allclose(d.sum(1),z[:,-1]-z[:,0],atol=1.e-9,rtol=0)
            parts[name]={k:stats(delta) for k,delta in zip(NAMES[1:]+['geometry','total'],[*d.T,z[:,5]-z[:,0],z[:,6]-z[:,0]])}
        areas[str(j)]=parts
    m=np.array([r['increment'] for r in rows])
    ids=np.flatnonzero(np.arange(len(rows))%4<2)
    if cold:
        err=np.array([[m[i+2,j]-m[i,j] for j in range(12)] for i in ids])
        cumulative=err@np.triu(np.ones((12,12)))
    else:
        err=m[ids+2]-m[ids];cumulative=np.cumsum(err,axis=1)
    power=err**2
    end=cumulative[:,-1];cum=err*end[:,None]
    np.testing.assert_allclose(cum.sum(1),end**2,atol=1.e-9,rtol=0)
    return dict(areas=areas,complete=sum(r['knots']==32 for r in rows),
           step_rms=np.sqrt(power.mean(0)).tolist(),step_abs_median=np.median(abs(err),0).tolist(),
           end_contribution=cum.mean(0).tolist(),single_power=float(power.sum(1).mean()),
           end_power=float((end**2).mean()),full=float(np.sqrt((cumulative**2).mean())),
           largest_two=float(np.median(np.sort(power,axis=1)[:,-2:].sum(1)/power.sum(1))),
           peak_histogram=np.bincount(power.argmax(1),minlength=12).tolist())
def synthetic():
    rng=np.random.default_rng(1083)
    p=rng.normal(size=(13,3));q=rng.normal(size=(80,4));q[:,1:]*=.001;q[:,0]=1.;q/=np.linalg.norm(q,axis=1,keepdims=True)
    d=rng.uniform(.64,1.,(80,2,2));z=np.full(80,.23);r=np.array([.23,.22])
    np.testing.assert_allclose(box(d,q,z,r,False),box(d,q,z,r,True),atol=1e-10,rtol=0)
    np.testing.assert_allclose(expand(p,1200,False),expand(p,1200,True),atol=1e-12,rtol=0)
    q[:]=[1.,0.,0.,0.]
    np.testing.assert_allclose(box(d,q,z,r,True),planar(d,np.zeros(80),r,False),atol=1e-11,rtol=0)
    return dict(corners=8,edges=12,knots=12,zero_tilt=True)
