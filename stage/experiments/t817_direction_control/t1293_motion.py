"""T1293. Forecast-only three-term attribution and single D displacement."""
from t1291_motion import *
from t1288_rays import engine
V=R/'t1287_drive_attribution'
K=R/'t1292_axial_transfer'
M91=R/'t1291_entry_speed'
def terms(b,c,d,f,q,v,cold):
    if cold:
        def dz(x):return np.diff(x[:,0]+1j*x[:,1],prepend=0j)
        u=np.repeat(np.exp(1j*np.r_[0.,q[99:-1:100]]),100)
        w=np.repeat(np.exp(1j*np.r_[0.,v[99:-1:100]]),100)
        z,h,r,s=map(dz,(b,c,d,f));m=(u+w).conjugate()/2
        x=np.column_stack([((z-h)*m).real,((r-s)*m).real,((z+r+h+s)*(u-w).conjugate()/2).real])
        assert abs(x.sum(1)-((z+r)/u-(h+s)/w).real).max()<1e-10
        mov=x*u[:,None];cum=np.cumsum(mov,axis=0)[99::100]
        prev=np.zeros_like(x[99::100])
        prev[1:]=(mov[99:-1:100]/u[100::100,None]).real
        return x.reshape(-1,100,3),prev,np.stack((cum.real,cum.imag),2)
    def diff(z):return np.diff(z,axis=0,prepend=np.zeros((1,2)))
    def axes(th):
        start=np.r_[0.,th[99:-1:100]]
        return np.repeat(np.stack((np.cos(start),np.sin(start)),1),100,axis=0)
    def dot(x,y):return np.einsum('ni,ni->n',x,y)
    u,w=map(axes,(q,v));a,e,i,j=map(diff,(b,c,d,f))
    # Average two orders of changing the axes and the displacements.
    x=np.stack([dot(a-e,u)+dot(a-e,w),dot(i-j,u)+dot(i-j,w),
        dot(a+i,u-w)+dot(e+j,u-w)],1)/2
    assert np.max(abs(x.sum(1)-dot(a+i,u)+dot(e+j,w)))<1e-10
    last=x[99:-1:100]*dot(u[99:-1:100],u[100::100])[:,None]
    prev=np.vstack([np.zeros(3),last])
    z=x.reshape(-1,100,3)
    cum=np.cumsum(z.sum(1)[:,:,None]*u[::100,None,:],axis=0)
    return z,prev,cum
def moments(x,p,cold,device=None):
    if cold:
        early=x[:,:50].sum(1);late=x[:,50:].sum(1);mid=50*x[:,49]
        return np.stack([early+late,100*p,early+mid-100*p,late-mid,early,late],axis=2)
    import torch as t
    h=t.as_tensor(x,device=device,dtype=t.float64).transpose(1,2)
    l=t.as_tensor(p,device=device,dtype=t.float64)
    y=h.diff(dim=2,prepend=l[:,:,None])*t.arange(100,0,-1,device=device,dtype=t.float64)
    return t.stack([h.sum(2),l*100,y[:,:,:50].sum(2),y[:,:,50:].sum(2),h[:,:,:50].sum(2),h[:,:,50:].sum(2)],2).cpu().numpy()
def fixture():
    cases=[]
    for th,t,d in [(0,0,0),(0,0,1),(.3,.3,-1),(math.pi/2,-math.pi/2,1),(.6,-.2,-.1),(-1.,.2,.4)]:
        q=np.r_[np.zeros(99),np.full(101,th)];v=q.copy();v[99:]=t
        b=np.column_stack((np.arange(1,201)*.001,np.arange(1,201)*.0001))
        c=b*(1+d);r=np.zeros_like(b);r[49:,0]=.001*d;f=-r
        a=terms(b,c,r,f,q,v,True);h=terms(b,c,r,f,q,v,False)
        assert all(np.max(abs(m-n))<1e-12 for m,n in zip(a,h))
        y=moments(*a[:2],True);z=moments(*h[:2],False,'cpu')
        assert np.max(abs(y-z))<1e-12 and np.max(abs(y[:,:,0]-y[:,:,1:4].sum(2)))<1e-12
        assert abs(y[1,0,1]+.1*d*math.cos(th))<1e-12
        cases.append(y[1,0,1].item())
    return cases
def forecast(out,tag,src):
    cold=tag=='FORECAST';files={}
    home=R/('t1285_common_clock' if cold else 't1285a_common_clock_continuation')
    def get(folder):
        p=folder/(tag+'.json');o=load(p);assert not o['labels_read']
        files[rel(p)]=sha(p);files.update(o['arrays']);return o
    def read(folder,key):return np.load(folder/(tag+'_'+key+'.npy'),mmap_mode='r')
    ref=get(I)['records'];qa=get(Q)['data']['arms'];va=get(V)['data']['arms']
    base=get(home)['data']['arms'];m=get(K)['data'];snap=get(Z)['data'];verify(files)
    tr=read(I,'TRACE');q=read(Q,'DRIVE');v=read(V,'DRIVE');clock=read(home,'CLOCK')
    rays=read(Z,'RAYS');k92=read(K,'TRANSFER')
    arms=m['arms'];assert snap['arms']==arms and len(arms)==610
    names=sorted(arms,key=lambda n:arms[n][0])
    def one(n):
        o,l=arms[n];u=qa[n];s=u['start'];idx=slice(s,s+100*l)
        assert l==17-src['tasks'][n][0] and u['ids']==va[n]['ids']==ref[n]['ids']==base[n]['ids']
        assert ref[n]['start']==base[n]['start']==va[n]['start']==s
        B=tr[s+1:s+1+100*l,:7];C=clock[idx]
        qth=yaw(B)+q[idx,16];vth=v[idx,2]
        b=B[:,:2];c=np.asarray(u['goal'])-C[:,:2];d=q[idx,14:16];f=v[idx,14:16]
        assert np.max(abs(c+f+v[idx,:2]-u['goal']))<1e-9
        assert np.max(abs((b+d)[99::100]-rays[o:o+l,:2]))<1e-9 and np.max(abs(C[:,2]-vth))<1e-9
        return terms(b,c,d,f,qth,vth,cold)
    rows=poolmap(names,one,out);resource(out)
    x,p,z=[np.concatenate(y) for y in zip(*rows)]
    m3=moments(x,p,cold,'cuda')
    residual=[float(np.max(abs(m3.sum(1)-k92[:,199:205]))),
        float(np.max(abs(z.sum(1)-rays[:,:2]+k92[:,:2]))),float(np.max(abs(m3[:,:,0]-m3[:,:,1:4].sum(2))))]
    assert max(residual)<=1e-9,residual
    scene=np.column_stack([rays[:,:2]-z[:,1],k92[:,2:7]])
    resource(out)
    buf=np.column_stack([scene,engine(scene,cold),m3.reshape(-1,18),z.reshape(-1,6)])
    assert buf.shape==(6774,223)
    return dict(data=dict(arms=arms,focus=m['focus'],columns='W rays 0:199, B D R each X S Aearly Alate h1 h2 199:217, B D R cumulative xy 217:223',closure=residual),
        arrays=save(out,tag+'_COMPONENT',buf),inputs=files,labels_read=False,frames=len(buf))
