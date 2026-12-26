"""CUDA: separate direction-cosine matrices, local projections and masked reductions."""
from t1192s_io import *
import torch as t
def gpu(x):return t.as_tensor(x,device='cuda',dtype=t.float64)
def main():
    out=start('MAIN5')
    ns,banks,A,data,ref=inputs(out,'MAIN5')
    q=gpu(np.stack(banks,axis=1))
    w,x,y,z=q[:,:,:-1,3:7].unbind(-1)
    ax=t.stack([1-2*(y*y+z*z),2*(x*y+w*z)],-1)
    ax=ax/ax.norm(dim=-1,keepdim=True)
    dp=q[:,:,:,:2].diff(dim=2)
    v=(dp*ax).sum(-1)
    e=v[:,2]-v.mean(1)
    cross=(dp*(ax-ax[:,2:3])).sum(-1).mean(1)
    assert (gpu(A)+(e+cross).cumsum(1)).abs().max().item()<1e-11
    a=ax[:,2];u,h=a[:,0].unbind(1)
    W=t.stack([u,-h,h,u],1).view(-1,2,2)
    step=dp[:,2]@W;directions=a@W
    newstep=step-directions*e[:,:,None]
    assert max(step.norm(dim=2).max().item(),newstep.norm(dim=2).max().item())<.02
    goal=gpu([data[n]['goal'] for n in ns])
    L=t.tensor([data[n]['stop'] for n in ns],device='cuda')
    ids=t.arange(572,device='cuda');mask=t.arange(400,device='cuda')[None,:]<L[:,None]
    gains=[]
    for s in [step,newstep]:
        rem=goal[:,None,:]-s.cumsum(1)
        mid=rem[:,99].norm(dim=-1);end=rem[ids,L-1]
        if len(gains)==0:r=end;D=r.norm(dim=1)
        d=end.norm(dim=1);startd=goal.norm(dim=1)
        gains.append(80*t.stack([startd-mid,mid-d,startd-d],1))
    old,new=gains
    assert (old[:,[0,2]]-gpu([data[n]['ref'] for n in ns])).abs().max().item()<=1e-9
    basis=(v-v[:,2:3])*mask[:,None,:]
    vec=(basis[:,:,:,None]*directions[:,None,:,:]).reshape(572,3,4,100,2).sum(3).transpose(1,2)
    b=vec.norm(dim=-1).amax(2).sum(1);assert (b<D).all().item()
    coef=80*(vec*(r/D[:,None])[:,None,None,:]).sum(-1)
    stats=dict(old=old,new=new,delta=new-old,r=r,D=D,b=b,penalty=40*b*b/(D-b),coef=coef,vec=vec)
    for key,val in stats.items():
        for n,a0 in zip(ns,val.tolist(),strict=True):data[n][key]=a0
    s=e.view(572,4,100);m=mask.view(572,4,100)
    for n,full,cut,ct in zip(ns,s.sum(2).tolist(),(s*m).sum(2).tolist(),m.sum(2).tolist(),strict=True):
        data[n]['segments']=[list(row) for row in zip(full,cut,ct)]
    record(out,'MAIN5',data,t.stack([v[:,2],e],-1).cpu().numpy(),ref,t.cuda.get_device_name())
if __name__=='__main__':main()
