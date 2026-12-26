"""CUDA second route. Project via rotation axes and cumulative wheel endpoints."""
from t1198_sources import *
import torch as t
def gpu(x):return t.as_tensor(x,device='cuda',dtype=t.float64)
def features(q):
    a,b,c,d=q[:,:,3:7].unbind(2)
    tx=1-2*(c*c+d*d);ty=2*(a*d+b*c);tz=2*(b*d-a*c)
    heading=t.atan2(ty,tx)
    roll=t.atan2(2*(a*b+c*d),1-2*(b*b+c*c))
    pitch=t.atan2(-tz,t.hypot(tx,ty))
    attitude=t.stack((heading,roll,pitch),2)
    assert attitude.abs().amax().item()<1.5
    arc=.12*(q[:,:,11:13]-q[:,:1,11:13])
    axis=t.stack((tx,ty),2)
    axis=axis/axis.norm(dim=2,keepdim=True)
    distance=(q[:,:,:2].diff(dim=1)*axis[:,:-1]).sum(2).cumsum(1)
    distance=t.cat([t.zeros_like(distance[:,:1]),distance],1)
    angle=heading-heading[:,:1]
    slip=arc-t.stack([distance-.27*angle,distance+.27*angle],2)
    assert ((arc-slip).diff(dim=2)[:,:,0]-.54*angle).abs().amax().item()<=1e-9
    return t.cat((arc,slip,attitude),2)
def run():
    out=start('MAIN5');ns,q,progress,f=forecast(out,'MAIN5')
    z=t.cat([features(gpu(q)),gpu(progress)[:,:,None]],2)
    save(out,'MAIN5',z.cpu().numpy(),f,t.cuda.get_device_name())
if __name__=='__main__':run()
