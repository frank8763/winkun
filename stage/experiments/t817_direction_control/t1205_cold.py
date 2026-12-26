"""Complex-plane and rotated-vector reference, least squares by augmented QR."""
import numpy as np
from t1205_io import *
from t1182_cold import centers
import math,itertools
def features(h,a,r):
    d,s=a.tolist()
    u=(1+d)**2/4
    z=[x[j] for x in h for j in (53,54,55,113,114,115,116,117,118)]
    return np.array(z+[d,s,u,u*s,u*s*s]+sum([v[0] for v in r['corrections'][-2:]],[]))

def channels(q,model):
    w=q[:,:,3:4];v=q[:,:,4:7]
    def rotate(z):return z+2*np.cross(v,w*z+np.cross(v,z))
    def flat(z):return z[...,0]+1j*z[...,1]
    axis=flat(rotate(np.array([1.,0.,0.])))
    unit=axis/abs(axis)
    local=(flat(q)-flat(q[:,:1]))/unit[:,:1]
    vals=[local.imag,np.angle(unit/unit[:,:1])]
    for i,part in enumerate([29,31]):
        hub=flat(rotate(np.asarray(model['body_pos'][model['geom_bodyid'][part]])))/unit
        a,b,_,_=model['geom_quat'][part]
        angle=2*math.atan2(b,a)
        spin=q[:,:,11+i]
        direction=np.stack([np.sin(spin)*math.cos(angle),np.full_like(spin,-math.sin(angle)),np.cos(spin)*math.cos(angle)],2)
        normal=rotate(direction)
        vals.extend([hub.real,hub.imag,np.angle(1j*flat(normal)/unit),np.arcsin(normal[:,:,2])])
    return np.stack(vals,2)*1000

def fit(x,y,L,train,test):
    mu=x[train].mean(0)
    sd=np.maximum(1e-6,x[train].std(0))
    z=np.clip((x-mu)/sd,-6,6)
    B=np.empty((300,74,10))
    for j in range(300):
        use=train&(L>j)
        assert use.any()
        a=z[use];b=y[use,j]
        A=np.vstack((a-a.mean(0),np.eye(73)*np.sqrt(.1*len(a))))
        Y=np.vstack((b-b.mean(0),np.zeros((73,10))))
        Q,R0=np.linalg.qr(A,mode='reduced')
        B[j,1:]=np.linalg.solve(R0,Q.T@Y)
        B[j,0]=b.mean(0)-a.mean(0)@B[j,1:]
    return np.stack((mu,sd)),B,np.einsum('ij,kjl->ikl',np.c_[np.ones(test.sum()),z[test]],B,optimize=True)

def project(q,people,base,delta,kind,model):
    pos=np.arange(1,301)/500
    pts=np.asarray(people)
    p=pts[:,None,:,:2]+pos[None,:,None,None]*pts[:,None,:,2:]
    w,x,y,z=np.moveaxis(q[:,:,3:7],2,0)
    theta=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    v=q[:,:,0]+1j*q[:,:,1]
    center=(v-v[:,:1])*np.exp(-1j*theta[:,:1])
    if kind in (1,4):center+=1j*delta[:,:,0]*.001
    # Evaluate in the original pose by undoing the predicted rigid correction on each person.
    u=(p[:,:,:,0]+1j*p[:,:,:,1]-center[:,:,None])
    if kind in (2,4):u*=np.exp(-1j*.001*delta[:,:,1:2])
    r=u*np.exp(1j*theta[:,:1,None])+v[:,:,None]
    rear=(base[:,:,2:]+delta[:,:,2:])*.001 if kind in (3,4) else None
    a=np.repeat(q.reshape(-1,13),2,axis=0)
    xy=np.stack((r.real,r.imag),3).reshape(-1,2)
    tilt=None if rear is None else np.repeat(rear.reshape(-1,8),2,axis=0)
    return geometry(a,xy,.22,model,tilt).min(1).reshape(len(q),300,2)

def events(d,L):
    ans=[]
    for steps,h in zip(d,L):
        first=lambda row:next((j for j,a in enumerate(row,1) if a<=0),0)
        ans.append([[first(y) for y in steps[:h].T],[first(y) for y in steps.T],
                     steps[h-1].tolist(),steps[:h].min(0).tolist()])
    return ans

def summary(y,p):
    a=np.abs(y);b=np.abs(y-p)
    return [[float(np.mean(v)),float(np.sqrt(np.mean(v*v)))] for v in [a,b]]+[int((a-b>1e-10).sum()),int((b-a>1e-10).sum())]

# T1182 local projection with an optional wheel-axis and hub override.
def geometry(q,person,r,model,tilt=None):
    q=np.asarray(q);p=np.asarray(person)-q[:,:2]
    quat=q[:,3:7]
    def rotate(v):
        xyz=quat[:,1:];a=quat[:,:1]
        return v+2*np.cross(xyz,np.cross(xyz,v)+a*v)
    xaxis=rotate(np.array([1.,0.,0.]))
    yaw=np.arctan2(xaxis[:,1],xaxis[:,0]);si=np.sin(yaw);co=np.cos(yaw)
    def flat(point):
        a,b=point.T
        return co*a+si*b,co*b-si*a
    def rect(u,v,a,b):
        outside=np.hypot(u-np.clip(u,-a,a),v-np.clip(v,-b,b))
        return np.where(outside>0,outside,-np.minimum(a-np.abs(u),b-np.abs(v)))-r
    u,v=flat(p)
    P=[rect(u,v,.43,.27),rect(u+.30,v-.27,.12,.035),rect(u+.30,v+.27,.12,.035)]
    vertices=np.stack([rotate(np.array(s)*[.43,.27,.1])[:,:2] for s in itertools.product([-1,1],repeat=3)])
    gap2=np.full(len(p),np.inf)
    inner=np.ones(len(p),dtype=bool)
    for h in (1,2,4):
        vx,vy=(vertices[h]-vertices[0]).T
        products=vertices[:,:,0]*vy-vertices[:,:,1]*vx
        proj=p[:,0]*vy-p[:,1]*vx
        inner&=(proj>=products.min(0))&(proj<=products.max(0))
    for a,b in itertools.combinations(vertices,2):
        d=b-a;t=p-a
        w=np.clip(np.sum(t*d,axis=1)/np.maximum(1.e-32,np.sum(d*d,axis=1)),0,1)
        gap2=np.minimum(gap2,np.sum((t-d*w[:,None])**2,axis=1))
    C=[];F=[np.where(inner,0,np.sqrt(gap2))-r]
    for part in [29,31,25,27]:
        link=model['geom_bodyid'][part]
        j=model['body_jntadr'][link]
        parent=model['body_parentid'][link] if part<29 else link
        delta=p-rotate(np.asarray(model['body_pos'][parent]))[:,:2]
        C.append(rect(*flat(delta),.12,.035))
        spin=q[:,model['jnt_qposadr'][j]]
        q0,q1,q2,q3=model['geom_quat'][part];assert q2==q3==0
        geom_angle=2*math.atan2(q1,q0)
        vec=np.column_stack([np.sin(spin)*math.cos(geom_angle),np.full(len(q),-math.sin(geom_angle)),
                             np.cos(spin)*math.cos(geom_angle)])
        if part<29:
            steer=q[:,model['jnt_qposadr'][model['body_jntadr'][parent]]]
            a,b=vec[:,:2].T.copy()
            vec[:,0]=a*np.cos(steer)-b*np.sin(steer)
            vec[:,1]=b*np.cos(steer)+a*np.sin(steer)
        axis=rotate(vec)
        ux,uy,uz=axis.T
        if tilt is not None and part>=29:
            j=0 if part==29 else 4
            dx,dy,bearing,elevation=tilt[:,j:j+4].T
            delta=p-np.stack([co*dx-si*dy,si*dx+co*dy],1)
            phi=yaw+bearing
            ux=np.cos(elevation)*np.sin(phi)
            uy=-np.cos(elevation)*np.cos(phi)
            uz=np.sin(elevation)
        length=np.hypot(ux,uy)
        trans=np.arctan2(uy,ux)
        X=np.maximum(np.abs(delta[:,0]*np.cos(trans)+delta[:,1]*np.sin(trans))-.035*length,0)
        Y=np.abs(delta[:,0]*np.sin(trans)-delta[:,1]*np.cos(trans))
        # Solve for the first-quadrant polar parameter of the nearest boundary point.
        a=.12*np.abs(uz);b=.12
        lo=np.zeros(len(q));hi=np.full(len(q),np.pi/2)
        for _ in range(64):
            mid=(lo+hi)/2;s=np.sin(mid);c=np.cos(mid)
            pos=(b*b-a*a)*s*c+a*X*s-b*Y*c>=0
            hi=np.where(pos,mid,hi);lo=np.where(pos,lo,mid)
        separation=np.hypot(X-a*np.cos(hi),Y-b*np.sin(hi))
        inside=(Y<=b)&(X*X+(Y*a/b)**2<=a*a)
        F.append(np.where(inside,0,separation)-r)
    return np.stack(F,1)
