"""T1243. Two independent coordinate transforms, silhouette projections and factorial reductions."""
import numpy as np, math, cmath, itertools
def yaw(q):
    w,x,y,z=np.moveaxis(q[...,3:7],-1,0)
    return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
def local(q,p,cold):
    a=q.copy()
    if cold:
        import t1179_cold as geo
        t=-geo.ang(q[0]);h=cmath.rect(1.,t);o=complex(*q[0,:2])
        def convert(x):
            z=(x[...,0]+1j*x[...,1]-o)*h
            return np.stack((z.real,z.imag),axis=-1)
        a[:,:2]=convert(q[:,:2]);v=convert(p) if p is not None else None
        a[:,3:7]=orient(q,t,True)
    else:
        from t1179_main import rotate
        theta=-float(yaw(q[0]))
        a[:,:2]=rotate(q[:,:2]-q[0,:2],theta)
        v=rotate(p-q[0,:2],theta) if p is not None else None
        a[:,3:7]=orient(q,theta,False)
    assert abs(float(yaw(a[0])))<1.e-12
    return a,v
def orient(q,angle,cold):
    if cold:
        b=angle*.5;z=np.cos(b)+1j*np.sin(b)
        x=(q[:,3]+1j*q[:,6])*z;y=(q[:,4]+1j*q[:,5])*z
        return np.column_stack((x.real,y.real,y.imag,x.imag))
    c=np.cos(angle/2);s=np.sin(angle/2)
    u,v,w,t=q[:,3:7].T
    return np.stack((c*u-s*t,c*v-s*w,c*w+s*v,c*t+s*u),1)
def forward(person,L,cold):
    if cold:
        return np.stack([np.asarray([a,b])+np.arange(1,L+1)[:,None]/500*np.asarray([u,v]) for a,b,u,v in person],axis=1)
    z=np.asarray(person)
    return z[None,:,:2]+np.arange(1,L+1)[:,None,None]*.002*z[None,:,2:]
def geometry(q,p,model,dev):
    # N poses and two people per pose. Distances in mm, part codes 0..4.
    x=np.repeat(q,2,axis=0);y=p.reshape(-1,2)
    if dev is None:
        import t1179_cold as geo
        gap=geo.geometry(x,y,.22,model)
    else:
        import t1179_main as geo
        gap=geo.geometry(dev,x,y,np.full(len(x),.22),model)
    assert gap.shape==(len(x),5) and np.isfinite(gap).all()
    return np.stack((gap.min(1)*1000,gap.argmin(1)),1).reshape(-1,2,2)
def first(v,cold):
    if cold:
        return [int(next((j+1 for j in np.flatnonzero(w)),0)) for w in v.T]
    return np.where(v.any(0),v.argmax(0)+1,0).tolist()
def hit(g,cold):
    a,b=first(g<=0.,cold)
    if not (a or b):return ['none',0]
    if a==b:return ['both',a]
    return ['front',a] if a and (not b or a<b) else ['rear',b]
def summarize(g,cold):
    x=g[:,:,0]
    return dict(hit=first(x<=0.,cold),first=first(x<50.,cold),minimum=x.min(0).tolist(),stop=len(x),
                D=max(0.,50.-max(0.,float(x.min()))))
def factorial(pred,real,people,truth,post,cold):
    # rows first, then all subsets for a row. bit=1 means use forecast.
    n=len(real)
    if cold:
        a,b=yaw(real),yaw(pred)
        qs=[];ps=[]
        for mask in range(32):
            q=(pred if mask&8 else real).copy()
            q[:,0]=(pred if mask&1 else real)[:,0]
            q[:,1]=(pred if mask&2 else real)[:,1]
            q[:,3:7]=orient(q,(b if mask&4 else a)-(b if mask&8 else a),True)
            qs.append(q);ps.append(people if mask&16 else truth)
        qs.append(post);ps.append(truth)
        return np.stack(qs,1),np.stack(ps,1)
    bit=(np.arange(32)[:,None]&(1<<np.arange(5)))>0
    v=np.where(bit[None,:,3,None],pred[:,None,:],real[:,None,:])
    v[:,:,:2]=np.where(bit[None,:,:2],pred[:,None,:2],real[:,None,:2])
    theta=np.where(bit[None,:,2],yaw(pred)[:,None],yaw(real)[:,None])
    adjust=theta-yaw(v)
    v[:,:,3:7]=orient(v.reshape(-1,13),adjust.ravel(),False).reshape(n,32,4)
    pts=np.where(bit[None,:,4,None,None],people[:,None],truth[:,None])
    return np.concatenate((v,post[:,None]),axis=1),np.concatenate((pts,truth[:,None]),axis=1)
def split(values,cold):
    # values: samples by 32 subsets by 2 roles. Return samples by 2 roles by 5 contributions.
    if cold:
        out=np.zeros((len(values),2,5))
        for perm in itertools.permutations(range(5)):
            m=0
            for j in perm:
                k=m|(1<<j)
                out[:,:,j]+=values[:,k]-values[:,m]
                m=k
        return out/120.
    W=np.zeros((32,5))
    for mask in range(32):
        for j in range(5):
            if mask & (1<<j):continue
            b=mask.bit_count()
            w=1./(5*math.comb(4,b))
            W[mask,j]-=w;W[mask+(1<<j),j]+=w
    return values.transpose(0,2,1)@W
def fixture(cold):
    a=np.zeros((2,13));a[:,3]=1.
    b=a.copy();b[:,0]=[.02,.003];b[1,1]=.004
    b[:,3:7]=orient(a,np.array([.07,-.1]),cold)
    p=np.array([[[.6,.02],[-.68,-.12]],[[.63,.15],[-.62,.03]]])
    q=p+.01
    x,z=factorial(b,a,q,p,a,cold)
    assert np.allclose(x[:,0],a) and np.allclose(x[:,31],b) and np.allclose(z[:,31],q)
    f=x[:,:32,0,None]+z[:,:32,:,0]*x[:,:32,1,None]+yaw(x[:,:32])[:,:,None]*z[:,:32,:,1]
    st=split(f,cold)
    assert np.max(abs(st.sum(-1)-f[:,31]+f[:,0]))<=1e-9
    data=np.array([[[50.,0.],[49.,0.]],[[0.,0.],[.01,0.]]])
    e=summarize(data,cold)
    assert e['hit']==[2,0] and e['first']==[2,1] and e['D']==50.
    assert hit(np.array([[.1,.1],[0.,0.]]),cold)==['both',2]
    return dict(clock=e,contributions=st.tolist())
