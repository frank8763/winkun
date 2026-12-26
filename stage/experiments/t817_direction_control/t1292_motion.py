"""T1292. Fixed per-beat velocity transfer, no scoring input."""
from t1291_motion import *
from t1288_rays import engine
V=R/'t1287_drive_attribution'
M91=R/'t1291_entry_speed'
def transfer(q,v,cold):
    if cold:
        def split(z):
            d=np.diff(z[:,0]+1j*z[:,1])
            h=np.repeat(np.exp(1j*z[:-1:100,2]),100)
            return d*h.conjugate(),h
        a,r=split(q);b,_=split(v)
        y=np.cumsum((b.real+1j*a.imag)*r)
        return np.column_stack([y.real,y.imag])
    def vector(z):
        th=np.repeat(z[:-1:100,2],100)
        d=np.diff(z[:,:2],axis=0)
        u=np.column_stack([np.cos(th),np.sin(th)])
        return d,u,np.einsum('ij,ij->i',d,u)
    d,u,x=vector(q);_,_,t=vector(v)
    y=d+(t-x)[:,None]*u
    assert np.max(abs((y*u).sum(1)-t))<1e-12
    return np.cumsum(y,axis=0)
def fixture():
    cases=[]
    for phi,psi,d in [(0,0,0),(0,0,1),(0,math.pi/2,-1),(-math.pi/3,math.pi/4,1),(.3,-.9,.02),(math.pi,0,.01)]:
        q=np.zeros((201,3));v=q.copy();q[100:,2]=phi;v[100:,2]=psi
        q[1:,0]=.001*np.arange(1,201);q[1:,1]=-.0001*np.arange(1,201)
        v[1:,0]=d*.001*np.arange(1,201);v[1:,1]=.0003*np.arange(1,201)
        x=transfer(q,v,True);y=transfer(q,v,False)
        assert np.max(abs(x-y))<1e-12 and np.max(abs(x[99]-[.1*d,-.01]))<1e-12
        assert np.max(abs(transfer(q,q,False)-q[1:,:2]))<1e-12
        cases.append(x[-1].tolist())
    return cases
def forecast(out,tag,src):
    cold=tag=='FORECAST';files={}
    def get(folder):
        p=folder/(tag+'.json');o=load(p);assert not o['labels_read']
        files[rel(p)]=sha(p);files.update(o['arrays']);return o
    ref=get(I)['records'];q=get(Q)['data']['arms'];anchor=get(P)['data']['arms'];m=get(Z)['data']
    vref=get(V)['data']['arms'];past=get(M91)['data'];assert past['arms']==m['arms']
    verify(files)
    vv=np.load(V/(tag+'_DRIVE.npy'),mmap_mode='r');baseline=np.load(M91/(tag+'_MOTION.npy'),mmap_mode='r')
    tr=np.load(I/(tag+'_TRACE.npy'),mmap_mode='r')
    delta=np.load(Q/(tag+'_DRIVE.npy'),mmap_mode='r')
    snap=np.load(Z/(tag+'_RAYS.npy'),mmap_mode='r')
    arms=m['arms'];names=sorted(arms,key=lambda n:arms[n][0])
    assert len(arms)==610 and set(arms)==set(q)==set(anchor)
    def one(n):
        st,l=arms[n];u=q[n];s=u['start'];k=src['tasks'][n][0]
        assert u['ids']==ref[n]['ids']==anchor[n]['ids'] and ref[n]['start']==s and l==17-k
        assert u['length']==100*(l+1)
        pos=tr[s+1:s+1+100*l,:7];corr=delta[s:s+100*l,14:17]
        if cold:
            w,i,j,r=pos[:,3:7].T
            th=np.angle(1.-2*(j*j+r*r)+2j*(w*r+i*j))
            y=np.column_stack([pos[:,0]+corr[:,0],pos[:,1]+corr[:,1],th+corr[:,2]])
        else:y=np.column_stack([pos[:,:2],yaw(pos)])+corr
        assert np.max(abs(y[99::100]-snap[st:st+l,:3]))<=1e-9
        assert vref[n]['ids']==u['ids'] and vref[n]['start']==s
        w=vv[s:s+100*l,:3]
        if cold:
            g=complex(*u['goal'])-(w[:,0]+1j*w[:,1])
            v=np.column_stack([g.real,g.imag,w[:,2]])
        else:v=np.column_stack([np.asarray(u['goal'])-w[:,:2],w[:,2]])
        assert np.max(abs(v[99::100]-snap[st:st+l,199:202]))<1e-9
        q0=np.vstack(([0.,0.,0.],y));v0=np.vstack(([0.,0.,0.],v))
        p=transfer(q0,v0,cold)
        q0[1:,:2]=p
        return q0,float(anchor[n]['velocity'][0])
    ins=poolmap(names,one,out);resource(out)
    motion=combine(ins,cold);assert motion.shape==(6774,9)
    scene=np.column_stack((motion[:,:2],snap[:,201:206]))
    assert np.array_equal(snap[:,3:7],snap[:,202:206])
    proxy=baseline[:,3:]-motion[:,3:]
    assert np.max(abs(proxy[:,0]-proxy[:,1:4].sum(1)))<=1e-9
    resource(out);buf=np.column_stack([scene,engine(scene,cold),proxy])
    assert buf.shape==(6774,205)
    return dict(data=dict(arms=arms,columns='0:199 K92 ray scene; 199:205 Q minus K (X S Aearly Alate Xfirst Xsecond)',focus=past['focus']),
        arrays=save(out,tag+'_TRANSFER',buf),inputs=files,labels_read=False,frames=len(buf))
