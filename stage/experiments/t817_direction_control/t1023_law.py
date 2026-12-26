"""Joint residual law for a two-action, two-pedestrian clearance readout."""
import numpy as np
EPS=1e-12
def law(g,res,cold=False,device='cpu',watch=lambda:None):
    g=np.asarray(g,float);res=np.asarray(res,float)
    assert g.ndim==res.ndim==2 and g.shape[1]==res.shape[1]==4
    watch()
    if not cold:
        x=(g[:,None,:]+res[None,:,:]).reshape(len(g),len(res),2,2)
        costs=np.clip(1.-x.min(3)/.10,0.,1.)
        a,b=costs.transpose(2,0,1);d=a-b
        p=((d>EPS)+.5*(abs(d)<=EPS)).mean(1)
        q=np.empty(len(a))
        for i,(v,w) in enumerate(zip(a,b)):
            z=np.sort(w)
            q[i]=np.mean((np.searchsorted(z,v-EPS,'left')+np.searchsorted(z,v+EPS,'right'))*.5/len(w))
        mu=d.mean(1);var=d.var(1);ind=a.var(1)+b.var(1)
        lo,hi=np.quantile(d,[.05,.95],axis=1)
    else:
        import torch as T
        aa=T.as_tensor(g,dtype=T.float64,device=device);rr=T.as_tensor(res,dtype=T.float64,device=device)
        def cost(j):
            v=aa[:,j,None]+rr[:,j];w=aa[:,j+1,None]+rr[:,j+1]
            return (1.-10*T.minimum(v,w)).clamp(0.,1.)
        A,B=cost(0),cost(2);D=A-B
        mu=(A.mean(1)-B.mean(1)).cpu().numpy()
        var=(D.square().mean(1)-D.mean(1).square()).cpu().numpy()
        ind=(A.square().mean(1)+B.square().mean(1)-A.mean(1).square()-B.mean(1).square()).cpu().numpy()
        def chance(z):
            return ((z>EPS).double().sum(-1)+.5*(abs(z)<=EPS).double().sum(-1))/z.shape[-1]
        p=chance(D).cpu().numpy();parts=[]
        for start in range(0,len(g),16):
            watch()
            outer=A[start:start+16,:,None]-B[start:start+16,None,:]
            parts.append(chance(outer.flatten(1)).cpu().numpy())
        q=np.concatenate(parts)
        s=T.sort(D,dim=1).values.cpu().numpy()
        def inter(k):
            pos=(len(res)-1)*k;low=int(pos)
            return s[:,low]+(pos-low)*(s[:,low+1]-s[:,low])
        lo=inter(.05);hi=inter(.95)
    assert np.isfinite([mu,p,q,var,ind,lo,hi]).all()
    assert min(var.min(),ind.min())>=-1e-12
    return dict(mean=mu,p=p,ind=q,var=var,indvar=ind,lo=lo,hi=hi)
def synthetic(device,watch):
    z=np.array([[.05,.15,.05,.15]]*3)
    noise=np.array([[v,0,v,0] for v in [-.012,0,.012]])
    left=law(z,noise);right=law(z,noise,True,device,watch)
    assert np.all(left['p']==.5) and np.max(abs(left['var']))<1e-12 and np.min(left['indvar'])>.001
    noise[:,2]*=-1
    u=law(z,noise);v=law(z,noise,True,device,watch)
    assert np.all(u['var']>u['indvar'])
    return max(float(abs(a[k]-b[k]).max()) for a,b in [(left,right),(u,v)] for k in a)

