"""T1277. Single fixed wheel and steering consistency projection. No scores."""
from t1178_control import *
from t1240_response import resource
from t1246_cross import save
from concurrent.futures import ThreadPoolExecutor
import math,queue,numpy as np
I=R/'t1259_inertia_projection'
D0=R/'t1260_chord_residual'
K=R/'t1268_relative_progress'
Y=R/'t1273_clipped_impulse'
A=R/'t1275_axial_travel'
N=R/'t1276_servo_response'

def cpu(job):
    i,d,y,s,g=job
    def xy(a):return a[:,0]+1j*a[:,1]
    def axis(a):
        w,x,h,b=a[:,3:7].T
        u=1-2*(h*h+b*b)+2j*(w*b+x*h)
        return u/abs(u)
    def flow(p,u):
        a=1000*np.diff(p)*u[:-1].conj()
        return np.c_[a.real,a.imag,270*np.angle(u[1:]*u[:-1].conj())]
    def H(delta):
        l=10/9
        m=np.zeros((len(delta),5,3))
        m[:,:3]=[[1,0,-1],[1,0,1],[0,1,-l]]
        for j,t in enumerate(delta.T):
            m[:,3+j]=np.c_[-np.sin(t),np.cos(t),l*np.cos(t)+(1-2*j)*np.sin(t)]
        return m
    def apply(m,x):return (m@x[...,None])[...,0]
    # index zero in the following segment is the end of the first beat
    dv=d[100:];iv=i[100:];a=y[99:]
    u=axis(dv);h=u*np.exp(.001j*a[:,4])
    p=xy(dv)+.001*xy(a[:,2:4])
    ty=flow(p,h);ti=flow(xy(iv),axis(iv))
    m=H(dv[:-1,[7,9]]+a[:-1,5:7]/1000)
    rhs=apply(H(iv[:-1,[7,9]]),ti)
    rhs[:,:2]+=np.diff(a[:,:2],axis=0)
    # QR on an 8 by 3 full column rank system
    B=np.concatenate([np.broadcast_to(np.eye(3),(len(m),3,3)),m],axis=1)
    v=np.c_[ty,rhs];Q,T=np.linalg.qr(B)
    z=np.linalg.solve(T,Q.transpose(0,2,1)@v[...,None])[...,0]
    rr=apply(B,z)-v
    err=np.max(abs(apply(B.transpose(0,2,1),rr)))
    assert err<1e-9 and ((rr**2).sum(1)<=((apply(m,ty)-rhs)**2).sum(1)+1e-12).all()
    newaxis=h[0]*np.exp(1j*np.r_[0.,np.cumsum(z[:,2])/270])
    path=p[0]+np.r_[0.,np.cumsum((z[:,0]+1j*z[:,1])*newaxis[:-1])]/1000
    pos=(path[1:]-xy(dv)[1:])*1000
    ang=np.angle(newaxis[1:]*u[1:].conj())*1000
    inc=z-ti
    wheel=a[0,:2]+np.cumsum(np.c_[inc[:,0]-inc[:,2],inc[:,0]+inc[:,2]],axis=0)
    ret=-np.diff(abs(complex(*g)-path)).clip(-.02,.02)*80*s[100:]
    modes=np.cumsum((ty-ti)[:,[0,2]],axis=0)
    wh=a[1:,:2]-a[0,:2]
    b=np.zeros((len(y),12));b[:100,:8]=y[:100,:8]
    b[100:]=np.c_[wheel,pos.real,pos.imag,ang,a[1:,5:7],ret,modes,wh.mean(1),.5*(wh[:,1]-wh[:,0])]
    return b,float(err)

def gpu(batch,device='cuda'):
    import torch as t
    def cast(xs):return t.as_tensor(np.stack(xs),device=device,dtype=t.float64)
    i,d,y,s,g=map(cast,zip(*batch));i=i[:,100:];d=d[:,100:];a=y[:,99:]
    def wrap(x):return t.atan2(x.sin(),x.cos())
    def yaw(q):
        w,x,b,z=q[:,:,3:7].unbind(-1)
        return t.atan2(2*(w*z+x*b),1-2*(z*z+b*b))
    def flow(p,h):
        x,y=(p.diff(dim=1)*1000).unbind(-1);c=h[:,:-1].cos();u=h[:,:-1].sin()
        return t.stack((c*x+u*y,c*y-u*x,270*wrap(h.diff(dim=1))),-1)
    psi=yaw(d);theta=psi+a[:,:,4]/1000
    p=d[:,:,:2]+a[:,:,2:4]/1000
    r=flow(i[:,:,:2],yaw(i));f=flow(p,theta)
    b=10/9
    unit=t.ones_like(r[:,:,0]);empty=t.zeros_like(unit)
    rows=[[unit,empty,-unit],[unit,empty,unit],[empty,unit,-b*unit]]
    x,v,h=r.unbind(-1)
    l,m=a[:,:,:2].diff(dim=1).unbind(-1)
    rhs=[x-h+l,x+h+m,v-b*h]
    for index,sign,j in [(7,-1,5),(9,1,6)]:
        phi=i[:,:-1,index];t0=d[:,:-1,index]+a[:,:-1,j]*.001
        rhs.append((v+b*h)*phi.cos()-(x+sign*h)*phi.sin())
        rows.append([-t0.sin(),t0.cos(),b*t0.cos()-sign*t0.sin()])
    L=t.stack([t.stack(e,-1) for e in rows],-2)
    V=t.stack(rhs,-1);Lt=L.transpose(-1,-2)
    G=Lt@L+t.eye(3,dtype=t.float64,device=device)
    rhs0=f+(Lt@V.unsqueeze(-1)).squeeze(-1)
    def dot(x,y):return (x*y).sum(-1)
    def cross(x,y):return t.linalg.cross(x,y)
    a1,a2,a3=G.unbind(-2)
    det=dot(a1,cross(a2,a3));assert det.min().item()>0.
    cof=t.stack((cross(a2,a3),cross(a3,a1),cross(a1,a2)),-2)
    z=(rhs0.unsqueeze(-1)*cof).sum(-2)/det.unsqueeze(-1)
    err=((G@z.unsqueeze(-1)).squeeze(-1)-rhs0).abs().amax((1,2))
    def cost(o):
        q=(L@o.unsqueeze(-1)).squeeze(-1)-V
        return dot(q,q)+dot(o-f,o-f)
    assert err.max().item()<1e-9 and (cost(z)-cost(f)).max().item()<1e-12
    ang=theta[:,0:1]+(z[:,:,2]/270).cumsum(1)
    pre=t.cat([theta[:,:1],ang[:,:-1]],1)
    dx,dy,dphi=z.unbind(-1)
    step=t.stack([dx*pre.cos()-dy*pre.sin(),dx*pre.sin()+dy*pre.cos()],-1)
    path=p[:,:1]+step.cumsum(1)*.001
    off=(path-d[:,1:,:2])*1000
    dist=(t.cat([p[:,:1],path],1)-g[:,None]).norm(dim=2)
    pay=80*(dist[:,:-1]-dist[:,1:]).clamp(-.02,.02)*s[:,100:]
    output=t.zeros((*s.shape,12),device=device,dtype=t.float64)
    output[:,:100,:8]=y[:,:100]
    output[:,100:,:2]=a[:,:1,:2]+((z-r)@L[0,0,:2].T).cumsum(1)
    output[:,100:,2:4]=off;output[:,100:,4]=wrap(ang-psi[:,1:])*1000
    output[:,100:,5:7]=a[:,1:,5:7];output[:,100:,7]=pay
    output[:,100:,8:10]=(f-r).cumsum(1)[:,:,[0,2]]
    output[:,100:,10:]=t.stack([l+m,m-l],-1).cumsum(1)/2
    return list(zip(output.cpu().numpy(),err.tolist()))

def fixture():
    jobs=[];ans=[]
    for j in range(4):
        q=np.zeros((201,13));q[:,3]=1.
        y=np.zeros((200,8));u=np.arange(101)*.4
        if j:q[100:,0]=u*.001
        if j==1:y[99:,0:3]=u[:,None]
        if j>=2:
            sign=1 if j==2 else -1
            y[99:,:2]=u[:,None]*([.2,.6] if sign==1 else [.6,.2])
            y[99:,5:7]=[160.,135.] if sign==1 else [-135.,-160.]
        jobs.append((q,q,y,np.ones(200),np.array([1.,0.])))
    for job,(b,e) in zip(jobs,gpu(jobs,'cpu'),strict=True):
        a,r=cpu(job);assert np.max(abs(a-b))<1e-9
        ans.append(a[-1,:7].tolist())
    assert np.max(abs(np.array(ans[:2])-[[0.]*7,[40.,40.,40.,0.,0.,0.,0.]]))<=1e-9
    l,h=np.array(ans[2:]);assert l[4]>0 and np.max(abs(l-h[[1,0,2,3,4,6,5]]*[1,1,1,-1,-1,-1,-1]))<=1e-9
    return ans

def pre(src,out,tag):
    from t1178_engine import vehicle
    from t1184_wheel import wheel_contract
    wheel_contract(vehicle()[0])
    cold=tag=='FORECAST';files={};meta=[]
    for folder in (I,D0,K,Y,A,N):
        path=folder/(tag+'.json');u=load(path);assert not u['labels_read']
        files[rel(path)]=sha(path);files.update(u.get('arrays',{}));meta.append(u)
    verify(files)
    i,d,k,y,a,n0=[u.get('data',u) for u in meta]
    def arr(folder,suffix):
        path=folder/(tag+suffix+'.npy');assert rel(path) in files
        return np.load(path,mmap_mode='r',allow_pickle=False)
    it,dt,yt,at=[arr(f,s) for f,s in [(I,'_TRACE'),(D0,'_TRACE'),(Y,'_DELTA'),(A,'_DELTA')]]
    assert len(it)==len(dt)==len(yt)==len(at)==738400
    names=sorted(a['arms']);assert len(names)==610 and set(names)==set(y['arms'])==set(n0['arms'])
    pos=0;arms={};buf=np.empty((len(it),12))
    for n in names:
        h=i['records'][n]
        assert h['ids']==d['records'][n]['ids']
        assert pos==h['start']==d['records'][n]['start']==y['arms'][n]['start']==a['arms'][n]['start']==n0['arms'][n]['start']
        assert h['length']==100*(18-src['tasks'][n][0])
        arms[n]=dict(length=h['length'],start=pos);pos+=h['length']
    assert pos==738400
    def span(n):
        h=arms[n];return slice(h['start'],h['start']+h['length'])
    def raw(n):
        sl=span(n)
        q=np.vstack([it[sl,:13],i['records'][n]['last'][:13]])
        path=np.vstack([dt[sl,:13],d['records'][n]['last'][:13]])
        return q,path,yt[sl],at[sl,0],np.asarray(k['arms'][n]['goal'])/1000
    cores=queue.SimpleQueue()
    for j in [8,9,10,11,12,13,15,24,25,26,27,28,29,31]:cores.put(j)
    def bind():os.sched_setaffinity(0,{cores.get()})
    with ThreadPoolExecutor(14,initializer=bind) as pool:
        for length in (1200,1300):
            keys=[n for n in names if arms[n]['length']==length]
            for j in range(0,len(keys),48):
                resource(out);ns=keys[j:j+48]
                result=pool.map(lambda n:cpu(raw(n)),ns) if cold else gpu([raw(n) for n in ns])
                for n,(z,err) in zip(ns,result,strict=True):
                    sl=span(n);buf[sl]=z
                    assert np.isfinite(z).all() and not z[:100,8:].any() and np.array_equal(z[:100,:8],yt[sl][:100])
                    assert np.max(abs(z[:,5:7]-yt[sl,5:7]))<=1e-9
                    ten=a['arms'][n]['ten'].copy();ten[0]=math.fsum(z[:,7]) if cold else float(z[:,7].sum())
                    arms[n].update(ten=ten,G=math.fsum(ten),endpoints=z[99::100,:7].tolist(),normal=err,parts=z[99::100,8:].tolist())
    groups={}
    for field,rows in n0['groups'].items():
        g=groups[field]={}
        for key,orig in rows.items():
            ns=orig['names'];r=g[key]=dict(names=ns,valid=orig['valid'])
            if not orig['valid']:continue
            if cold:
                co=[-1,1] if len(ns)==2 else [1,-1,-1,1]
                def contrast(v):return [math.fsum(i*j for i,j in zip(co,col)) for col in zip(*v,strict=True)]
                ten=contrast([arms[n]['ten'] for n in ns])
                parts=[contrast(row) for row in zip(*(arms[n]['parts'] for n in ns),strict=True)]
            else:
                def contrast(v):
                    m=np.array(v);return (m[1]-m[0] if len(m)==2 else (m[3]-m[2])-(m[1]-m[0])).tolist()
                parts=contrast([arms[n]['parts'] for n in ns]);ten=contrast([arms[n]['ten'] for n in ns])
            assert np.max(abs(np.subtract(ten[1:],orig['ten'][1:])))<1e-9
            assert abs(math.fsum(ten)-orig['N']+orig['ten'][0]-ten[0])<1e-9
            r.update(N=orig['N'],U=math.fsum(ten),ten=ten,parts=parts)
    return dict(data=dict(arms=arms,groups=groups),inputs=files,arrays=save(out,tag+'_DELTA',buf),
      columns='U left right relative I mm, dx dy relative D mm, yaw steerL steerR relative D mrad, weighted progress, Y vs I since step 100 body axial, 270*yaw_rad, wheel mean, wheel half difference mm',
      labels_read=False,forecast_steps=pos,internal_steps=0)
