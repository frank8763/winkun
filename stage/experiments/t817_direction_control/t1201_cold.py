"""CPU independent six-frame geometry and residual projection. Labels are never opened."""
from t1201_io import *
import math, numpy as np

def point(obs,ang,side):
    h=[(6.0*float(d)*math.cos(float(a)),6.0*float(d)*math.sin(float(a)))
       for d,a in zip(obs[:48],ang) if 0.0<6.0*float(d)<1.5 and side*float(a)>0]
    if len(h)<2:return None
    p,q=h[0],h[-1]; dx,dy=q[0]-p[0],q[1]-p[1]; ell=math.hypot(dx,dy)
    if not 1.e-6<ell<=.44001:return None
    mid=((p[0]+q[0])/2,(p[1]+q[1])/2); nx,ny=-dy/ell,dx/ell
    d=math.sqrt(max(0.0,.22*.22-(ell/2)**2))
    c1=(mid[0]+nx*d+.48,mid[1]+ny*d);c2=(mid[0]-nx*d+.48,mid[1]-ny*d)
    return max((c1,c2),key=lambda z:math.hypot(z[0],z[1]))

def estimate(hist,act):
    ang=np.linspace(-.75*math.pi,.75*math.pi,48,dtype=np.float32)
    bags=[[],[]]
    for i,obs in enumerate(hist):
        for side in (-1,1):
            z=point(obs,ang,side)
            if z is not None: bags[int(z[0]<.15)].append(((i-5)*.2,z[0],abs(z[1]),side))
    pars=[]
    for b in bags:
        if len(b)<2: pars.append((0.,.8,0.,.21,0.,0.)); continue
        ar=np.asarray(b,dtype=float); t=ar[:,0]; X=np.c_[t,np.ones(len(t))]
        bx=np.linalg.lstsq(X,ar[:,1],rcond=None)[0]; by=np.linalg.lstsq(X,ar[:,2],rcond=None)[0]
        pars.append((float(bx[1]),float(by[1]),float(bx[0]),float(-by[0]),float(ar[-1,3]),len(b)/6))
    drive=.25*(1+float(act[0]))**2
    steer=float(act[1])
    vals=[]
    for x,y,vx,vy,side,n in pars:
        # residual prediction is strictly from current six-frame line and current action.
        px=x+.6*vx-.20*drive
        py=y-.6*vy+.02*abs(steer)
        vals.extend([px,py,vx,vy,side,n])
    return vals

def run():
    out=start('INDEPENDENT'); synthetic(); lo,hi,split,cloud=schema()
    rows=read_inputs(split,lo,hi); angle=np.linspace(-.75*math.pi,.75*math.pi,48,dtype=np.float32)
    action_pts=np.asarray([(x,y) for _,_,x,y in cloud],float)
    findings={}
    for r in rows:
        m=estimate(r['history'],r['action'])
        q=np.asarray(r['action'],float); d=np.min(np.linalg.norm(action_pts-q,axis=1))
        findings[r['key']]=dict(metric=m+[float(d)],support=float(d),source=r['source'])
    output(out,'INDEPENDENT',findings,dict(parameters=0,optimizer_steps=0,labels_decoded=0,route='cpu'))
if __name__=='__main__': run()
