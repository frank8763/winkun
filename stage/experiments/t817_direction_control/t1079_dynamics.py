"""Prefix-only estimation and reduced rank ridge. All outputs are in mm."""
import math
import numpy as np

OMIT={4,5,9,10,21,22,23,27,32,33,34,35,36,37}
KEEP=[j for j in range(38) if j not in OMIT]
CHANNELS=('X','W','D','C','E')
METHODS=('Direct','NoAux','Wheel','Whole','Blind','Multi')
def history(x,angles,prior,cold):
    assert x.shape==(19,120) and len(prior)==29 and len(angles)==18
    g=x[-7:,51:53].astype(float)*10
    a=np.array(angles[-7:]);u=x[-6:,117:119].astype(float)
    if cold:
        z=(g[:,0]+1j*g[:,1])*np.exp(1j*a)
        d=(-np.diff(z)*np.exp(-1j*a[-1])).real
        cmd=np.array([30*(1+v)**2 for v in u[:,0]])
        tv=np.array([math.fsum(abs(np.diff(v))) for v in u.T])
    else:
        d=-np.diff(g[:,0]*np.cos(a-a[-1])-g[:,1]*np.sin(a-a[-1]))
        cmd=30*np.square(1+u[:,0])
        tv=np.sum(abs(np.diff(u,axis=0)),axis=0)
    np.testing.assert_allclose(d[-3:],prior[24:27],rtol=0,atol=1e-10)
    avg=(cmd-d*1000).reshape(2,3).mean(1)
    f=np.r_[prior,d[:3],u[:3].mean(0),tv,avg]
    assert f.shape==(38,) and np.isfinite(f).all()
    return f.tolist()

def channels(v,cold):
    a=np.asarray(v,float)
    assert a.shape[1:]==(12,4)
    c,w,x,_=a.transpose(2,0,1)
    if cold:
        return np.array([[[z,b,b-a,a,z-b] for a,b,z,t in r] for r in a])
    return np.stack([x,w,w-c,c,x-w],axis=2)

def solve(x,y,rank,cold):
    n,d=x.shape
    assert n==len(y) and np.isfinite(y).all() and np.isfinite(x).all()
    def std(a):
        m=a.mean(0);s=a.std(0);s[s<1e-6]=1.
        return m,s,(a-m)/s
    mx,sx,u=std(x);my,sy,v=std(y)
    if cold:
        aug=np.vstack([u,.1*math.sqrt(n)*np.eye(d)])
        b=np.linalg.lstsq(aug,np.vstack([v,np.zeros((d,v.shape[1]))]),rcond=None)[0]
        if rank:
            _,eig,vt=np.linalg.svd(aug@b,full_matrices=False)
            assert eig[rank-1]-eig[rank]>1e-8
            b=(b@vt[:rank].T)@vt[:rank]
    else:
        rhs=u.T@v
        b=np.linalg.solve(u.T@u+.01*n*np.eye(d),rhs)
        if rank:
            g=rhs.T@b
            eig,V=np.linalg.eigh(.5*(g+g.T))
            assert eig[-rank]-eig[-rank-1]>1e-8
            q=V[:,-rank:]
            b=b@(q@q.T)
    return dict(mx=mx.tolist(),sx=sx.tolist(),bias=my.tolist(),coef=(b*sy).tolist())

def infer(x,m,cold):
    a=(x-m['mx'])/m['sx']
    return np.asarray(m['bias'])+(np.einsum('nd,dk->nk',a,m['coef']) if cold else a@m['coef'])

def accumulated(v,cold):
    if cold:return np.einsum('jk,nkl->njl',np.tril(np.ones((v.shape[1],v.shape[1]))),v)
    return v.cumsum(1)

def learn_proxy(x,y,cold):
    return {k:solve(f,y.reshape(len(x),-1),0,cold) for k,f in [('Direct',x),('Masked',x[:,KEEP])]}

def proxy(x,m,cold):
    result={}
    for k,f in [('Direct',x),('Masked',x[:,KEEP])]:
        a=infer(f,m[k],cold).reshape(len(x),12,5)
        np.testing.assert_allclose(a[:,:,0],a[:,:,3]+a[:,:,2]+a[:,:,4],atol=1e-9,rtol=0)
        np.testing.assert_allclose(a[:,:,1],a[:,:,3]+a[:,:,2],atol=1e-9,rtol=0)
        result[k]=a
    result['Mean']=np.broadcast_to(np.array(m['Direct']['bias']).reshape(1,12,5),a.shape)
    return result

def config(k):
    return (12 if k=='Whole' else 6,dict(NoAux=1,Wheel=2).get(k,3))

def fit(x,y,cold):
    out={}
    for k in METHODS[1:]:
        step,dim=config(k)
        feat=x[:,KEEP] if k=='Blind' else x
        out[k]=[solve(feat,accumulated(y[:,j:j+step,:dim],cold).reshape(len(x),-1),2,cold)
                for j in range(0,12,step)]
    return out

def predict(x,models,cold):
    pred={}
    for k,parts in models.items():
        step,dim=config(k)
        f=x[:,KEEP] if k=='Blind' else x
        vals=[infer(f,m,cold).reshape(len(x),step,dim) for m in parts]
        if len(vals)==2:vals[1]=vals[1]+vals[0][:,-1:,:]
        pred[k]=np.concatenate(vals,axis=1)
    return pred

def delta(a,cold):
    if cold:return np.stack([a[i+2]-a[i] for i in range(len(a)) if i%4<2])
    return np.subtract(a.reshape(-1,2,2,*a.shape[1:])[:,1],a.reshape(-1,2,2,*a.shape[1:])[:,0]).reshape(-1,*a.shape[1:])

def score(y,p,cold):
    def ms(a):return math.fsum(float(v)**2 for v in a.ravel())/a.size if cold else float(np.mean(a*a))
    def summaries(t,f):
        d=delta(t,cold);h=delta(f,cold)
        sign=lambda a:np.where(abs(a)<=1e-6,0,np.sign(a))
        ok=sign(d)*sign(h)
        return dict(point=math.sqrt(ms(t-f)),response=math.sqrt(ms(d-h)),zero=math.sqrt(ms(d)),
          amplitude=math.sqrt(ms(h)),hit=int((ok>0).sum()),ties=int((ok==0).sum()),n=int(ok.size),
          median=float(np.median(abs(d-h))),p90=float(np.quantile(abs(d-h),.9)))
    out={}
    for k,a in p.items():
        tab={}
        for j,name in enumerate(CHANNELS[:a.shape[2]]):
            b=y[:,:,j];z=a[:,:,j]
            tab[name]=dict(step=summaries(b,z))
            for l,left in [('early',0),('late',6)]:
                tab[name][l]=summaries(b[:,left:left+6].sum(1),z[:,left:left+6].sum(1))
        if a.shape[2]==5:
            err=delta((a-y)[:,6:,:].sum(1),cold)
            u=ms(err[:,2]);v=ms(err[:,3]);cross=2*float(np.mean(err[:,2]*err[:,3]))
            assert abs(u+v+cross-ms(err[:,1]))<1e-7
            tab['balance']=dict(D=u,C=v,cross=cross,W=ms(err[:,1]))
        out[k]=tab
    return out

def synthetic():
    rng=np.random.default_rng(1079)
    x=rng.normal(size=(128,38));z=rng.normal(size=(128,12,4))
    y=channels(z,False)
    a,b=[learn_proxy(x,y,c) for c in (False,True)]
    pa,pb=proxy(x,a,False),proxy(x,b,True)
    for k in pa:np.testing.assert_allclose(pa[k],pb[k],atol=1e-10,rtol=0)
    m1,m2=[predict(x,fit(x,y,c),c) for c in (False,True)]
    for k in m1:np.testing.assert_allclose(m1[k],m2[k],atol=1e-9,rtol=0)
    assert np.max(abs(m1['Wheel'][:,:,0]-m1['Multi'][:,:,0]))>1e-3
    other=x.copy();other[1:]+=100
    for k,v in predict(other,fit(x,y,False),False).items():np.testing.assert_array_equal(v[0],m1[k][0])
    return dict(rank=2,linear_identity=True,independent_endpoints=True,shared_effect=True)
