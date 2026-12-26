"""Exact split of truth minus predicted capsule gap, scoring only."""
import numpy as np,math,cmath
from t1288_rays import AZ
def cold_terms(x,y,b,h):
    r=3+2*h;u=cmath.exp(-1j*x[2]);a=cmath.exp(-1j*AZ[b]);rot=cmath.exp(1j*(x[2]-y[2]))-1
    p=(complex(*x[r:r+2])-complex(*x[:2]))*u
    d=(complex(*y[:2])-complex(*x[:2]))*u
    w=(complex(*y[r:r+2])-complex(*x[r:r+2]))*u
    z=(p-.48)*a;f=((complex(*y[r:r+2])-complex(*y[:2]))*cmath.exp(-1j*y[2])-.48)*a
    parts=[-d.real,-1j*d.imag,rot*p,w,rot*(w-d)]
    assert abs(z+sum(parts)*a-f)<1e-9
    e=z-min(6.,max(0.,z.real));g=f-min(6.,max(0.,f.real))
    v=abs(e);delta=abs(g)-v
    n=e/v if v>=1e-12 else 0j
    terms=[(n.conjugate()*a*t).real for t in parts]
    return [v-.22,abs(g)-.22,z.real,f.real,abs(z)-.22,abs(f)-.22,*terms,delta-math.fsum(terms)]
def main_terms(x,y,b,h):
    def R(t):return np.array([[math.cos(t),-math.sin(t)],[math.sin(t),math.cos(t)]])
    j=3+2*h;ray=R(-AZ[b])
    P=x[j:j+2]-x[:2];dp=y[j:j+2]-x[j:j+2];dc=y[:2]-x[:2]
    X=R(-x[2]);Y=R(-y[2])
    start=ray@(X@P-[.48,0.]);end=ray@(Y@(P+dp-dc)-[.48,0.])
    def norm(t):return math.hypot(max(0.,-t[0],t[0]-6.),t[1])
    a=norm(start);g=norm(end)
    n=(start-[np.clip(start[0],0.,6.),0.])/a if a>=1e-12 else np.zeros(2)
    basis=n@ray;rot=basis@(Y-X)
    terms=[*(-basis*(X@dc)),rot@P,basis@X@dp,rot@(dp-dc)]
    curv=g-a-n@(end-start)
    return [a-.22,g-.22,start[0],end[0],np.linalg.norm(start)-.22,np.linalg.norm(end)-.22,*terms,curv]
def account(x,y,b,h,cold):
    t=list(map(float,(cold_terms if cold else main_terms)(x,y,b,h)))
    a,c,p,q,i,j=t[:6];u=t[6:];move=c-a
    assert u[-1]>=-1e-9 and abs(sum(u)-move)<1e-9
    typ='origin' if (i<=0)!=(j<=0) else 'tangent' if 0<=p<=6 and 0<=q<=6 and (a<=0)!=(c<=0) else 'other'
    def lead(inds):
        part=sum(u[k] for k in inds)
        return bool(a+.22>=1e-12 and part*move>0 and abs(part)>sum(abs(v) for k,v in enumerate(u) if k not in inds)+1e-10)
    main=next((k for k in range(6) if lead([k])),6)
    return dict(kind=typ,geometry=t[:6],parts=u,leader=main,lateral_yaw=lead([1,2]),
        undefined=a+.22<1e-12,opposed=u[1]*u[2]<0 and min(abs(u[1]),abs(u[2]))>1e-10)
