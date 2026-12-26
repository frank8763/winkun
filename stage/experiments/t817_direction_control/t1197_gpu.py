"""Second route. CUDA body basis, cumulative projection and edge incidence."""
from t1197_sources import *
import torch as t
def gpu(x):return t.as_tensor(x,device='cuda',dtype=t.float64)
def run():
    out=start('MAIN5')
    names,blocks,meta,bank,e,prev=source(out,'MAIN5')
    q=gpu(bank);w,x,y,z=q[:,:,3:7].unbind(-1)
    axis=t.stack((1-2*(y*y+z*z),2*(w*z+x*y)),2)
    axis=axis/axis.norm(dim=2,keepdim=True)
    c,s=axis[:,0].unbind(1)
    basis=t.stack((c,-s,s,c),1).reshape(572,2,2)
    loc=(q[:,:,:2]-q[:,:1,:2])@basis
    loc[:,1:]-=((axis[:,:-1]@basis)*gpu(e)[:,:,None]).cumsum(1)
    half=t.atan2(s,c)*.5;u=half.cos()[:,None];v=half.sin()[:,None]
    quat=t.stack((u*w+v*z,u*x+v*y,u*y-v*x,u*z-v*w),2)
    pose=t.cat((loc,q[:,:,2:3],quat,q[:,:,7:]),2)
    ks=sorted(blocks)
    m=gpu([[meta[n]['Q'] for n in blocks[k]] for k in ks])
    A=gpu([[-1,1,0,0],[-1,0,1,0],[-1,0,0,1],[0,-1,1,0],[0,-1,0,1],[0,0,-1,1]])
    result=dict(zip([k+':'+j for k in ks for j in SIDES],(m@A.T).flatten().tolist(),strict=True))
    save(out,'MAIN5',names,meta,pose.cpu().numpy(),result,prev,t.cuda.get_device_name())
if __name__=='__main__':run()
