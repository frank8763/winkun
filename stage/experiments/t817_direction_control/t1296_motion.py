"""T1296. Half-beat projected mean carry for the projected response difference."""
from t1294_motion import *
U=R/'t1294_response_limit'

Y=R/'t1295_drive_memory'
def rolling(p,cold):
    # Only the old branch retains wheel angles. Horizontal projection, not slip.
    assert (len(p)-1)%100==0 and p.shape[1]==13
    th=yaw(p)
    if cold:
        rot=np.exp(1j*th);org=p[:,0]+1j*p[:,1]
        def path(y):return (np.diff(org+complex(-.30,y)*rot)*rot[:-1].conjugate()).real
        centre=np.stack([path(.27),path(-.27)],axis=1)
        arc=np.stack([np.diff(.12*p[:,idx]) for idx in (11,12)],axis=1)
    else:
        dp=np.diff(p[:,:2],axis=0);dth=np.diff(th)
        step=dp[:,0]*np.cos(th[:-1])+dp[:,1]*np.sin(th[:-1])-.30*(np.cos(dth)-1)
        centre=step[:,None]-np.sin(dth)[:,None]*[.27,-.27]
        arc=.12*np.diff(p[:,11:13],axis=0)
    total=np.column_stack([arc,centre,arc-centre]).reshape(-1,100,6)
    return np.column_stack([total[:,-1],total[:,50:].mean(1)])

def terms(d,f,q,v,cold,az,act,ref):
    n=len(q)//100
    assert n*100==len(q) and np.all(act.reshape(n,100,2)==act[::100,None,:])
    phi=np.r_[0.,az[:-1]];end=np.zeros(n)
    if cold:
        u=np.exp(1j*np.r_[0.,q[99:-1:100]]).repeat(100)
        w=np.exp(1j*np.r_[0.,v[99:-1:100]]).repeat(100)
        e=np.exp(1j*phi)
        raw=(np.diff(d[:,0]+1j*d[:,1],prepend=0j)*e.conjugate()).real
        b=.0012*(((1+act[:,0])/2)**2-((1+act[:,1])/2)**2)
        z=raw.clip(np.minimum(0.,b),np.maximum(0.,b))
        assert abs(np.diff(f[:,0]+1j*f[:,1],prepend=0j)-z*e).max()<1e-9
        h=(e*(u+w).conjugate()).real/2
        rem=raw-z
        x=np.zeros((n*100,6));incoming=np.zeros(n);seed=np.zeros(n);carry=np.zeros(len(q))
        for k in range(n):
            s=100*k
            if s:
                end[k]=raw[s-1]*(e[s-1]*e[s].conjugate()).real
                incoming[k]=math.fsum(raw[j]*(e[j]*e[s].conjugate()).real for j in range(s-50,s))/50
            a=incoming[k];bound=b[s]
            p=seed[k]=a-max(min(0.,bound),min(max(0.,bound),a))
            for j in range(s,s+100):
                p=carry[j]=max(min(0.,p),min(max(0.,p),rem[j]))
                col=0 if act[j,0]==act[j,1] else 1 if raw[j]*bound<0 else 2
                x[j,col]=h[j]*rem[j];x[j,col+3]=h[j]*p
        mov=x*u[:,None];cum=np.cumsum(mov,axis=0)[99::100]
        xy=np.stack((cum.real,cum.imag),2)
        prev=np.zeros((n,6));prev[1:]=(mov[99:-1:100]/u[100::100,None]).real
    else:
        def hat(th):return np.stack([np.cos(th),np.sin(th)],1)
        def dot(l,r):return np.einsum('ij,ij->i',l,r)
        u=hat(np.r_[0.,q[99:-1:100]]);w=hat(np.r_[0.,v[99:-1:100]])
        e=hat(phi)
        raw=dot(np.diff(d,axis=0,prepend=np.zeros((1,2))),e)
        b=.0003*(act[:,0]-act[:,1])*(act[:,0]+act[:,1]+2)
        sg=np.sign(b);z=sg*np.minimum(np.maximum(0.,sg*raw),abs(b))
        assert abs(np.diff(f,axis=0,prepend=np.zeros((1,2)))-z[:,None]*e).max()<1e-9
        angles=phi.reshape(n,100)[:-1,50:]-phi[100::100,None]
        proj=raw.reshape(n,100)[:-1,50:]*np.cos(angles)
        end[1:]=proj[:,-1];incoming=np.r_[0.,proj.mean(1)]
        seed=incoming-incoming.clip(np.minimum(0.,b[::100]),np.maximum(0.,b[::100]))
        sign=np.sign(seed[:,None]);rem=raw-z
        prefix=np.maximum(0.,sign*rem.reshape(n,100))
        carry=(sign*np.minimum(abs(seed[:,None]),np.minimum.accumulate(prefix,axis=1))).ravel()
        h=dot((u+w).repeat(100,axis=0),e)/2
        masks=np.stack([b==0,sg*raw<0,(b!=0)&(sg*raw>=0)],1)
        x=np.hstack([masks*(h*t)[:,None] for t in (rem,carry)])
        prev=np.vstack([np.zeros(6),x[99:-1:100]*dot(u[:-1],u[1:])[:,None]])
        xy=np.cumsum(x.reshape(n,100,6).sum(1)[:,:,None]*u[:,None,:],axis=0)
    assert np.array_equal(b==0,act[:,0]==act[:,1])
    assert abs(np.column_stack([raw,z])-ref).max()<=1e-9
    steps=np.column_stack([seed,carry.reshape(n,100)])
    assert np.max(np.diff(abs(steps),axis=1))<1e-14 and np.min(steps[:,1:]*steps[:,:-1])>=0.
    assert np.max(abs(carry)-abs(rem))<1e-14
    t=np.column_stack([b[::100],np.r_[0.,b[99:-1:100]],incoming,seed,carry[49::100],carry[99::100],end])
    return x.reshape(n,100,6),prev,xy,t

def fixture():
    cases=[]
    # Synthetic raw longitudinal increments are in metres per 2 ms.
    for prior,cmd,r,turn,want in [(.0004,0.,.0005,0.,.0004),(.0006,-1.,.0005,0.,.0005),
        (.0012,1.,.0011,0.,.0002),(-.0006,1.,-.0008,0.,-.0006),(.0004,0.,.0006,math.pi/2,0.),(.0004,1.,.001,0.,0.)]:
        q=np.r_[np.zeros(100),np.full(100,turn)]
        phi=np.r_[np.zeros(99),np.full(101,turn)]
        raw=np.r_[np.full(100,prior),np.full(100,r)]
        raw[151]=0.;raw[98:100]+=[-.0003,.0003]
        raw[49]=-.0017
        old=np.zeros((201,13));old[:,0]=np.arange(201)*.0004
        old[:,3]=np.cos(turn*np.arange(201)/400)
        old[:,6]=np.sin(turn*np.arange(201)/400)
        old[:,11:13]=old[:,0,None]/.12
        assert np.max(abs(rolling(old,True)-rolling(old,False)))<1e-13
        if turn==0:assert np.max(abs(rolling(old,True)[:,[4,5,10,11]]))<1e-13
        a=np.zeros((200,2));a[100:,0]=cmd
        b=.0003*a[:,0]*(a[:,0]+2);z=raw.clip(np.minimum(b,0.),np.maximum(b,0.))
        e=np.stack([np.cos(q),np.sin(q)],1)
        d=np.cumsum(e*raw[:,None],axis=0);f=np.cumsum(e*z[:,None],axis=0)
        l,h=[terms(d,f,phi,phi,c,phi,a,np.stack([raw,z],1)) for c in [True,False]]
        assert all(np.max(abs(i-j))<1e-12 for i,j in zip(l,h))
        assert abs(l[3][1,4]-want)<1e-12 and abs(l[3][1,5])<1e-12
        assert abs(moments(*l[:2],True)-moments(*h[:2],False,'cpu')).max()<1e-12
        assert abs(l[3][1,2]-prior*math.cos(turn))<1e-12 and abs(l[3][1,6]-(prior+.0003)*math.cos(turn))<1e-12
        cases.append(l[3][1].tolist())
    return cases
def forecast(out,tag,src):
    cold=tag=='FORECAST';files={}
    home=R/('t1285_common_clock' if cold else 't1285a_common_clock_continuation')
    def get(folder):
        p=folder/(tag+'.json');o=load(p);assert not o['labels_read']
        files[rel(p)]=sha(p);files.update(o['arrays']);return o
    def read(folder,key):return np.load(folder/(tag+'_'+key+'.npy'),mmap_mode='r')
    ref=get(I)['records'];qa=get(Q)['data']['arms'];va=get(V)['data']['arms']
    base=get(home)['data']['arms'];m=get(U)['data'];snap=get(Z)['data'];memory=get(Y)['data'];verify(files)
    tr=read(I,'TRACE');q=read(Q,'DRIVE');v=read(V,'DRIVE');clock=read(home,'CLOCK')
    rays=read(Z,'RAYS');base94=read(U,'LIMIT');base95=read(Y,'MEMORY')
    arms=m['arms'];assert snap['arms']==memory['arms']==arms and len(arms)==610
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
        assert u['length']==100*(l+1)
        return (*terms(d,f,qth,vth,cold,C[:,2],q[idx,12:14],v[idx,22:24]),rolling(tr[s:s+100*l+1,:13],cold))
    rows=poolmap(names,one,out);resource(out)
    x,p,z,t,wheel=[np.concatenate(y) for y in zip(*rows)]
    m3=moments(x,p,cold,'cuda')
    residual=[float(abs(m3[:,:2].sum(1)-base94[:,205:211]).max()),
         float(abs(m3[:,2]-base94[:,211:217]).max()),float(abs(z[:,:2].sum(1)-base94[:,219:221]).max()),
         float(abs(z[:,2]-base94[:,221:223]).max()),float(abs(m3[:,:,0]-m3[:,:,1:4].sum(2)).max())]
    loc=rays[:,:2]-z[:,:3].sum(1)+z[:,3:].sum(1)
    residual.append(float(abs(loc-base94[:,:2]-z[:,3:].sum(1)).max()))
    residual.append(float(abs(t[:,6]-base95[:,249]).max()))
    assert max(residual)<=1e-9,residual
    scene=np.column_stack([loc,base94[:,2:7]])
    resource(out)
    buf=np.column_stack([scene,engine(scene,cold),m3.reshape(-1,36),z.reshape(-1,12),t,wheel])
    assert buf.shape==(6774,266)
    return dict(data=dict(arms=arms,focus=m['focus'],columns='M 0:199, ONC then carried ONC each X S Ae Al h1 h2 199:235, six cumulative xy 235:247, b previous_b projected_mean p0 p50 p100 247:253, projected_end 253, old end + last-half mean each roll_LR centre_LR roll_minus_centre_LR 254:266',closure=residual),
        arrays=save(out,tag+'_HALF',buf),inputs=files,labels_read=False,frames=len(buf))
