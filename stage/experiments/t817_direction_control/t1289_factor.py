"""T1289. Two exact boundary-error decompositions, executed only after the double seal."""
import numpy as np, math, cmath
from t1288_rays import AZ
def independent(a,q,i,j,role):
    x=y=t=0j;pa=pq=0j;ra=rq=1+0j
    for u,v in zip(a[:i+1],q[:i+1],strict=True):
        h=complex(*u[:2]);k=complex(*v[:2])
        da=(h-pa)/ra;dq=(k-pq)/rq;mid=.5*(ra+rq)
        x+=mid*(dq.real-da.real);y+=mid*1j*(dq.imag-da.imag);t+=(rq-ra)*(dq+da)*.5
        pa,pq=h,k;ra=cmath.exp(1j*u[2]);rq=cmath.exp(1j*v[2])
    assert abs(x+y+t-pq+pa)<1e-10
    g=3+2*role
    A=complex(*a[i,g:g+2]);B=complex(*q[i,g:g+2])
    beam=cmath.exp(-1j*float(AZ[j]));ma=1/ra;mq=1/rq
    z=((A-pa)*ma-.48)*beam;w=((B-pq)*mq-.48)*beam
    m=beam*.5*(ma+mq)
    parts=[-x*m,-y*m,-t*m,(mq-ma)*beam*.5*((B-pq)+(A-pa)),(B-A)*m]
    assert abs(sum(parts)-w+z)<1e-10
    def gap(x):return x-min(6.,max(0.,x))
    a0=gap(z.real);q0=gap(w.real)
    na=math.hypot(a0,z.imag);nq=math.hypot(q0,w.imag)
    if w.real!=z.real:k=(q0-a0)/(w.real-z.real)
    else:k=.5 if w.real in (0.,6.) else float(w.real<0 or w.real>6)
    weight=complex(k*(q0+a0),w.imag+z.imag)/(nq+na) if nq+na else 0j
    pieces=[(weight.conjugate()*val).real for val in parts]
    if (abs(z)<.22)!=(abs(w)<.22):kind=1
    elif 0<z.real<6 and 0<w.real<6 and ((abs(z.imag)<=.22)!=(abs(w.imag)<=.22)):kind=2
    else:kind=3
    return [kind,na-.22,nq-.22,*pieces,int(nq+na==0)]
def primary(a,q,ii,jj,rr):
    # Each arm has its own initial angle and position. Use 2x2 real matrices.
    def rotate(theta):
        c=np.cos(theta);s=np.sin(theta)
        return np.stack([c,-s,s,c],-1).reshape(-1,2,2)
    def mv(r,x):return np.einsum('nij,nj->ni',r,x)
    def body(x):
        rot=rotate(np.r_[0.,x[:-1,2]])
        step=np.diff(x[:,:2],axis=0,prepend=np.zeros((1,2)))
        return rot,mv(rot.transpose(0,2,1),step)
    A,u=body(a);B,v=body(q)
    delta=(v-u)[:,None,:]*(A+B)/2
    travel=np.stack((delta[:,:,0],delta[:,:,1],mv(B-A,(u+v)/2)),axis=1).cumsum(0)
    assert np.max(abs(travel.sum(1)-q[:,:2]+a[:,:2]))<1e-10
    ia=3+2*rr
    def scene(w):
        center=np.stack((w[ii,ia],w[ii,ia+1]),1)
        d=center-w[ii,:2];op=rotate(-w[ii,2])
        z=mv(op,d)-[.48,0]
        return center,d,op,z
    f,w,U,h=scene(a);g,r,V,k=scene(q)
    beam=rotate(-AZ[jj]);l=mv(beam,h);b=mv(beam,k)
    xy=-np.einsum('nij,nkj->nki',(U+V)/2,travel[ii])
    factors=np.concatenate([xy,mv(V-U,(w+r)/2)[:,None,:],mv((U+V)/2,g-f)[:,None,:]],1)
    factors=np.einsum('nij,nkj->nki',beam,factors)
    assert np.max(abs(factors.sum(1)-b+l))<1e-10
    def residual(z):
        return np.column_stack([np.minimum(z[:,0],0)+np.maximum(z[:,0]-6,0),z[:,1]])
    gl=residual(l);gb=residual(b);na=np.linalg.norm(gl,axis=1);nb=np.linalg.norm(gb,axis=1)
    lo=np.minimum(l[:,0],b[:,0]);hi=np.maximum(l[:,0],b[:,0])
    external=np.maximum(0,np.minimum(hi,0)-lo)+np.maximum(0,hi-np.maximum(6,lo))
    sl=np.where((lo==0)|(lo==6),.5,((lo<0)|(lo>6)).astype(float))
    np.divide(external,hi-lo,out=sl,where=hi>lo)
    den=na+nb
    weight=(gl+gb)/np.where(den==0,1.,den)[:,None];weight[:,0]*=sl
    pieces=np.einsum('ni,nki->nk',weight,factors)
    inside=(np.linalg.norm(h,axis=1)<.22)^(np.linalg.norm(k,axis=1)<.22)
    tangent=(lo>0)&(hi<6)&((abs(l[:,1])<=.22)^(abs(b[:,1])<=.22))
    kind=np.where(inside,1,np.where(tangent,2,3))
    return np.column_stack((kind,na-.22,nb-.22,pieces,(den==0).astype(float)))
