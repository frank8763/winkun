"""Vectorized GPU prediction using the rotation matrix of the vehicle."""
from t1188_io import *
import torch as t
def rotate(a,v):
    x,y=v.unbind(-1);c=a.cos();s=a.sin()
    return t.stack((c*x-s*y,s*x+c*y),-1)
def batched(paths,speeds,innovations):
    assert t.cuda.is_available()
    q,v,e=[t.as_tensor(x,device='cuda',dtype=t.float64) for x in (paths,speeds,innovations)]
    w,x,y,z=q[:,:,3:7].unbind(-1)
    a=1-2*(y*y+z*z);b=2*(x*y+w*z)
    heading=t.atan2(b,a)
    # R33 = cos(pitch) cos(roll), R11^2 + R21^2 = cos^2(pitch).
    denom=a*a+b*b
    assert denom.min().item()>1e-6
    coeff=(1-2*(x*x+y*y))/denom
    u0=rotate(-heading[:,0],v)[:,0:1]
    vel=rotate(-heading[:,1:],q[:,:,:2].diff(dim=1))[:,:,0]/.002
    steer=q[:,:,[7,9]]
    curv=steer.tan().mean(-1)/.6
    initial=curv[:,:1]
    dc=initial-(steer[:,0]-e[:,3:5]).tan().mean(-1,keepdim=True)/.6
    bias=e[:,2:3]+(curv[:,1:]-initial)*e[:,:1]+(vel-u0)*dc
    time=t.arange(1,101,dtype=t.float64,device='cuda')/50000
    turn=(coeff[:,1:]*bias*time).cumsum(1)
    rel_yaw=heading[:,1:]-heading[:,:1]
    pos=rotate(-heading[:,:1],q[:,:,:2]-q[:,:1,:2])
    d=pos.diff(dim=1)
    shift=rotate(turn,d)-d+rotate(rel_yaw+turn,time[None,:,None]*e[:,None,:2])
    wrap=t.atan2(rel_yaw.sin(),rel_yaw.cos())
    return t.cat((pos[:,1:],wrap[:,:,None],shift.cumsum(1),turn[:,:,None]),2).cpu().numpy()
if __name__=='__main__':produce('MAIN',batched)
