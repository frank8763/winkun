"""GPU route: world-frame subtraction, then matrix rotation of both paths."""
from t1194_sources import *
import torch as t
def gpu(v):return t.as_tensor(v,device='cuda',dtype=t.float64)
def run():
    out=start('MAIN5')
    ns,meta,bank,delta=inputs(out,'MAIN5')
    q=gpu(bank)
    w,x,y,r=q[:,:-1,3:7].unbind(-1)
    a=t.stack([1-2*(y*y+r*r),2*(x*y+w*r)],-1)
    a=a/a.norm(dim=2,keepdim=True)
    c,s=a[:,0].unbind(1)
    M=t.stack([c,-s,s,c],1).view(-1,2,2)
    origin=q[:,:,:2]-q[:,:1,:2]
    offset=t.nn.functional.pad((a*gpu(delta)[:,:,None]).cumsum(1),(0,0,1,0))
    pos=t.stack((origin,origin-offset),1)@M[:,None,:,:]
    assert pos.diff(dim=2).norm(dim=-1).max().item()<.02
    d=(pos-gpu([meta[n]['goal'] for n in ns])[:,None,None,:]).norm(dim=-1)
    stop=t.tensor([meta[n]['stop'] for n in ns],device='cuda')
    end=d.gather(2,stop[:,None,None].expand(-1,2,1)).squeeze(2)
    pred=80*t.stack([d[:,:,0]-d[:,:,100],d[:,:,100]-end,d[:,:,0]-end],2)
    ref=gpu([[meta[n][key] for key in ('old','new')] for n in ns])
    assert (pred-ref).abs().max().item()<=1e-9
    snapshot(out,'MAIN5',meta,(-80*d.diff(dim=2)).transpose(1,2).contiguous().cpu().numpy(),t.cuda.get_device_name())
if __name__=='__main__':run()
