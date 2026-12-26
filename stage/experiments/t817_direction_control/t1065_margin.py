"""Decision-specific empirical buffers, ordered H-front, H-rear, U-front, U-rear, A-front, A-rear."""
import math
import numpy as np
def calibrated(v,model,qs,cold=False):
    if v['components'] is None:return dict(buffer=None,adjusted=None,calibrated=[False,False])
    from t1057_risk import infer
    scales=[infer(x,m,cold)[1] for x,m in zip(v['features'],model,strict=True)]
    if cold:
        b=[float(a*s) for a,s in zip(qs,scales,strict=True)]
        lower=[min(v['components'][k]-b[k] for k in (0,1,j,j+1)) for j in (2,4)]
    else:
        b=np.multiply(qs,scales);z=np.subtract(v['components'],b)
        lower=z[[[0,1,2,3],[0,1,4,5]]].min(1).tolist();b=b.tolist()
    return dict(buffer=b,adjusted=lower,calibrated=[t>.05+1e-12 for t in lower])
def solve(X,Y,train,query,cold):
    x=X[train];y=Y[train]-x[:,0]
    m=x.mean(0);s=x.std(0);s[s<1e-6]=1.
    z=np.column_stack((np.ones(len(x)),(x-m)/s))
    penalty=np.diag([0.]+[.001*len(z)]*18)
    w=np.column_stack((np.ones(len(query)),(X[query]-m)/s))
    if not cold:
        a=z.T@z+penalty
        beta=np.linalg.solve(a,z.T@y)
        return X[query,0]+w@beta,np.sqrt(1+(w*np.linalg.solve(a,w.T).T).sum(1))
    aug=np.vstack((z,np.sqrt(penalty)))
    b=np.linalg.lstsq(aug,np.r_[y,np.zeros(19)],rcond=None)[0]
    _,rr=np.linalg.qr(aug)
    pts=[];scale=[]
    for i,u in zip(query,w,strict=True):
        pts.append(X[i,0]+math.fsum(a*h for a,h in zip(u,b)))
        scale.append(math.hypot(1.,*np.linalg.solve(rr.T,u)))
    return pts,scale

def profile(rows,old,cold):
    if cold:
        bad=[r for r in rows if r['y']<.05]
        crosses=[r for r in bad if r['point']>=.05]
        def coeff(sample):
            return max([0.]+[(r['point']-.05)/r['s'] for r in sample]) if sample else old
        q=coeff(bad)
        omit=[coeff([v for v in bad if v['group']!=g]) for g in sorted(set(v['group'] for v in rows))]
        rr=sorted((v['point']-v['y'])/v['s'] for v in rows if v['valid'])
        ref=max(0.,rr[math.ceil(.95*len(rr))-1])
    else:
        a=np.array([[r['y'],r['point'],r['s'],r['group'],r['valid']] for r in rows])
        y,p,s,g,ok=a.T
        idx=y<.05;bad=a[idx];crosses=[rows[i] for i in np.flatnonzero(idx&(p>=.05))]
        def f(m):return max(0.,float(((p[m]-.05)/s[m]).max())) if m.any() else old
        q=f(idx);omit=[f(idx&(g!=k)) for k in np.unique(g)]
        rr=((p-y)/s)[ok>0];n=math.ceil(.95*len(rr))-1
        ref=max(0.,float(np.partition(rr,n)[n]))
    assert abs(ref-old)<1e-9,(ref,old)
    return dict(q=q,old=old,n=len(rows),bad=len(bad),cross=len(crosses),groups=sorted({v['group'] for v in crosses}),
                fallback=not len(bad),omit_min=min(omit),omit_max=max(omit))
