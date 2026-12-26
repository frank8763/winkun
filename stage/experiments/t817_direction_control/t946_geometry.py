"""Surface checks independent of MuJoCo's internal convex distance iterations."""
from itertools import combinations
import numpy as np

def support(m,d,i,u):
    # World point maximizing u.p for one of the Stage collision primitives.
    R=d.geom_xmat[i].reshape(3,3)
    v=R.T@u
    s=m.geom_size[i]
    kind=int(m.geom_type[i])
    if kind==6:
        p=s*np.sign(v)
    elif kind==5:
        p=np.array([0.,0.,s[1]*np.sign(v[2])])
        r=np.linalg.norm(v[:2])
        if r:p[:2]=s[0]*v[:2]/r
    else:
        assert kind in (2,3)
        p=s[0]*v/np.linalg.norm(v)
        if kind==3:p[2]+=s[1]*np.sign(v[2])
    return d.geom_xpos[i]+R@p

def hull(simplex):
    # Exhaust all nonempty faces of a simplex of at most four points.
    delta=np.array([a-b for a,b in simplex])
    best=None
    for k in range(1,len(delta)+1):
        for ids in combinations(range(len(delta)),k):
            V=delta[list(ids)]
            if k==1:w=np.ones(1)
            else:
                a=np.linalg.lstsq((V[1:]-V[0]).T,-V[0],rcond=None)[0]
                w=np.r_[1.-a.sum(),a]
                if w.min() < -1.e-12:continue
                w=np.maximum(0.,w);w/=w.sum()
            v=w@V
            if best is None or v@v<best[0]:
                best=(v@v,v,[simplex[j] for j in ids],w)
    return best[1:]

def certificate(m,d,i,j):
    def pair(u):
        return support(m,d,i,u),support(m,d,j,-u)
    direction=d.geom_xpos[j]-d.geom_xpos[i]
    if not direction.any():direction=np.array([1.,0.,0.])
    simplex=[pair(direction)]
    for _ in range(80):
        v,simplex,w=hull(simplex)
        high=float(np.linalg.norm(v))
        axis=v/high if high>1.e-12 else np.array([1.,0.,0.])
        a,b=pair(-axis)
        low=max(0.,float(axis@(a-b)))
        assert low<=high+1.e-9
        if high-low<=.0001:
            x,y=np.einsum('i,ijk->jk',w,np.asarray(simplex))
            return dict(lo=low,hi=high,axis=axis.tolist(),x=x.tolist(),y=y.tolist())
        assert len(simplex)<4
        simplex.append((a,b))
    raise ArithmeticError('uncertified distance')

def validate(m,d,i,j,c):
    # Independent feasibility and separating-plane tests on the saved certificate.
    def extent(g,n,x):
        R=d.geom_xmat[g].reshape(3,3)
        t=np.abs((np.asarray(x)-d.geom_xpos[g])@R)
        a=np.abs(n@R)
        s=m.geom_size[g];k=int(m.geom_type[g])
        if k==6:
            assert (t<=s+1.e-8).all()
            return a@s
        if k==5:
            assert np.hypot(*t[:2])<=s[0]+1.e-8 and t[2]<=s[1]+1.e-8
            return s[0]*np.hypot(*a[:2])+s[1]*a[2]
        assert k in (2,3)
        h=s[1] if k==3 else 0.
        assert np.hypot(np.hypot(*t[:2]),max(0.,t[2]-h))<=s[0]+1.e-8
        return s[0]+a[2]*h
    n=np.array(c['axis'])
    assert abs(n@n-1)<1.e-9
    lower=n@(d.geom_xpos[i]-d.geom_xpos[j])-extent(i,n,c['x'])-extent(j,n,c['y'])
    assert abs(c['lo']-max(0.,lower))<1.e-8
    assert abs(c['hi']-np.linalg.norm(np.subtract(c['x'],c['y'])))<1.e-8
    assert -1.e-9<=c['hi']-c['lo']<=.0001

def measure(mj,m,d,i,j,contacts,cold=False):
    segment=np.zeros(6)
    raw=mj.mj_geomDistance(m,d,i,j,1.,segment)
    assert np.isfinite(raw) and raw<=1.
    proof=None
    if raw==0 and (i,j) not in contacts:
        proof=certificate(m,d,i,j)
        if cold:validate(m,d,i,j,proof)
    return dict(raw=raw,gap=proof['lo'] if proof else raw,proof=proof,
                witness=float(np.linalg.norm(segment[:3]-segment[3:])))
