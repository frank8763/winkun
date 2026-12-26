"""T1294. Beam geometry from longitudinal saturation with no transverse subtraction."""
from t1293_motion import *
W=R/'t1293_drive_component'
def terms(d,f,q,v,cold,az,act,ref):
    if cold:
        def dz(x):return np.diff(x[:,0]+1j*x[:,1],prepend=0j)
        u=np.repeat(np.exp(1j*np.r_[0.,q[99:-1:100]]),100)
        w=np.repeat(np.exp(1j*np.r_[0.,v[99:-1:100]]),100)
        e=np.exp(1j*np.r_[0.,az[:-1]])
        delta=dz(d);m=(u+w).conjugate()/2
        raw=(delta*e.conjugate()).real
        b=.0012*(((1+act[:,0])/2)**2-((1+act[:,1])/2)**2)
        z=raw.clip(np.minimum(0.,b),np.maximum(0.,b))
        assert abs(dz(f)-e*z).max()<1e-9
        clip=(e*m).real*(raw-z)
        x=np.column_stack([((delta-e*raw)*m).real,np.where(raw*b<=0,clip,0.),np.where(raw*b>0,clip,0.)])
        assert abs(x.sum(1)-((delta-dz(f))*m).real).max()<1e-9
        mov=x*u[:,None];cum=np.cumsum(mov,axis=0)[99::100]
        prev=np.zeros_like(x[99::100])
        prev[1:]=(mov[99:-1:100]/u[100::100,None]).real
        transfer=prev.copy();transfer[1:]-=x[99:-1:100];transfer*=100
        xy=np.stack((cum.real,cum.imag),2)
    else:
        def diff(z):return np.diff(z,axis=0,prepend=np.zeros((1,2)))
        def axes(th):return np.stack((np.cos(th),np.sin(th)),1)
        def dot(x,y):return np.einsum('ni,ni->n',x,y)
        start=np.r_[0.,q[99:-1:100]]
        u=axes(start).repeat(100,axis=0)
        w=axes(np.r_[0.,v[99:-1:100]]).repeat(100,axis=0)
        m=(u+w)*.5;e=axes(np.r_[0.,az[:-1]])
        ortho=e[:,::-1]*[-1.,1.]
        dx=diff(d);raw=dot(dx,e);a,h=act.T
        b=.0003*(a-h)*(a+h+2);sg=np.sign(b)
        z=sg*np.minimum(np.maximum(raw*sg,0.),abs(b))
        assert np.max(abs(diff(f)-z[:,None]*e))<1e-9
        block=dot(m,e)*raw*(sg*np.sign(raw)<=0)
        sat=dot(m,e)*sg*np.maximum(0.,sg*raw-abs(b))
        x=np.stack((dot(m,ortho)*dot(dx,ortho),block,sat),axis=1)
        assert np.max(abs(x.sum(1)-dot(dx-diff(f),m)))<1e-9
        last=x[99:-1:100]
        prev=np.vstack([np.zeros(3),last*dot(u[99:-1:100],u[100::100])[:,None]])
        transfer=np.vstack([np.zeros(3),100*last*(np.cos(np.diff(start))-1)[:,None]])
        xy=np.cumsum(x.reshape(-1,100,3).sum(1)[:,:,None]*u[::100,None,:],axis=0)
    assert np.max(abs(ref-np.column_stack([raw,z])))<1e-9
    return x.reshape(-1,100,3),prev,xy,transfer

def fixture():
    cases=[]
    for act,r,limit,th in [(0,0,0,0),(0,.001,0,.2),(1,.002,.0009,.3),(-1,-.001,-.0003,-.5),(-1,.003,0,1.),(1,.0001,.0001,-.4)]:
        q=np.r_[np.zeros(99),np.full(101,th)];v=q*.5
        a=np.zeros((200,2));a[:,0]=act
        d=np.tile([r,.0004],(200,1)).cumsum(0)
        f=np.tile([limit,0.],(200,1)).cumsum(0)
        ref=np.tile([r,limit],(200,1))
        args=[np.zeros(200),a,ref]
        l=terms(d,f,q,v,True,*args);h=terms(d,f,q,v,False,*args)
        assert all(np.max(abs(m-n))<1e-12 for m,n in zip(l,h))
        y=moments(*l[:2],True);z=moments(*h[:2],False,'cpu')
        assert np.max(abs(y-z))<1e-12 and np.max(abs(y[:,:,0]-y[:,:,1:4].sum(2)))<1e-12
        assert abs(y[0,1:,0].sum()-100*(r-limit))<1e-12
        assert abs(l[3][1].sum()-100*(r-limit)*(math.cos(th)-1))<1e-12
        cases.append(y[0,:,0].tolist())
    return cases
def forecast(out,tag,src):
    cold=tag=='FORECAST';files={}
    home=R/('t1285_common_clock' if cold else 't1285a_common_clock_continuation')
    def get(folder):
        p=folder/(tag+'.json');o=load(p);assert not o['labels_read']
        files[rel(p)]=sha(p);files.update(o['arrays']);return o
    def read(folder,key):return np.load(folder/(tag+'_'+key+'.npy'),mmap_mode='r')
    ref=get(I)['records'];qa=get(Q)['data']['arms'];va=get(V)['data']['arms']
    base=get(home)['data']['arms'];m=get(W)['data'];snap=get(Z)['data'];verify(files)
    tr=read(I,'TRACE');q=read(Q,'DRIVE');v=read(V,'DRIVE');clock=read(home,'CLOCK')
    rays=read(Z,'RAYS');w93=read(W,'COMPONENT')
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
        return terms(d,f,qth,vth,cold,C[:,2],q[idx,12:14],v[idx,22:24])
    rows=poolmap(names,one,out);resource(out)
    x,p,z,t=[np.concatenate(y) for y in zip(*rows)]
    m3=moments(x,p,cold,'cuda')
    residual=[float(np.max(abs(m3.sum(1)-w93[:,205:211]))),
        float(np.max(abs(z.sum(1)-rays[:,:2]+w93[:,:2]))),float(np.max(abs(z.sum(1)-w93[:,219:221]))),float(np.max(abs(m3[:,:,0]-m3[:,:,1:4].sum(2))))]
    assert max(residual)<=1e-9,residual
    scene=np.column_stack([rays[:,:2]-z[:,1:].sum(1),w93[:,2:7]])
    resource(out)
    buf=np.column_stack([scene,engine(scene,cold),m3.reshape(-1,18),z.reshape(-1,6),t])
    assert buf.shape==(6774,226)
    return dict(data=dict(arms=arms,focus=m['focus'],columns='U rays 0:199, L Z C each X S Aearly Alate h1 h2 199:217, L Z C cumulative xy 217:223, transfer L Z C 223:226',closure=residual),
        arrays=save(out,tag+'_LIMIT',buf),inputs=files,labels_read=False,frames=len(buf))
