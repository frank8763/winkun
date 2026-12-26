"""Main CUDA route. World basis vectors, batched ray intersections and masked integration."""
from t1196_sources import *
import torch as t
def gpu(x):return t.as_tensor(x,device='cuda',dtype=t.float64)
def run():
    out=start('MAIN5')
    ns,blocks,meta,obs,bank,e,ref=inputs(out,'MAIN5')
    q=gpu(bank)
    w,x,y,z=q[:,:,3:7].unbind(2)
    axis=t.stack((1-2*(y*y+z*z),2*(w*z+x*y)),2)
    axis=axis/axis.norm(dim=2,keepdim=True)
    c,s=axis[:,0].unbind(1)
    rot=t.stack((c,s,-s,c),1).reshape(572,2,2)
    q[:,1:,:2]-=(gpu(e)[:,:,None]*axis[:,:-1]).cumsum(1)
    goal=t.bmm(gpu([obs[n]['goal'] for n in ns])[:,None],rot)[:,0]+q[:,0,:2]
    distance=(goal[:,None]-q[:,:,:2]).norm(dim=2)
    L=t.tensor([meta[n]['L'] for n in ns],device='cuda')
    ids=t.arange(572,device='cuda')
    times=t.arange(1,401,device='cuda')
    mask=times[None,:]<=L[:,None]
    old=gpu([ref[n]['terms'] for n in ns])
    assert (80*(distance[:,0]-distance[ids,L])-old[:,0]).abs().max().item()<=1e-9
    assert (distance[:,1:][mask]>.35).all().item()
    assert (q[:,:,:2].diff(dim=1).norm(dim=2)[mask]<.02).all().item()
    tracks=gpu([obs[n]['people'] for n in ns])
    delta=tracks[:,None,:,:2]+times[None,:,None,None].double()*.002*tracks[:,None,:,2:]
    people=(delta@rot[:,None])+q[:,0,None,None,:2]
    v=people-q[:,1:,None,:2]
    heading=axis[:,1:,None,:]
    along=(v*heading).sum(3)-.48
    across=v[:,:,:,1]*heading[:,:,:,0]-v[:,:,:,0]*heading[:,:,:,1]
    angles=gpu(np.linspace(-.75*np.pi,.75*np.pi,48,dtype='f4'))
    a=along[...,None];b=across[...,None]
    h=a*angles.cos()+b*angles.sin()
    disc=.0484-(b*angles.cos()-a*angles.sin()).square()
    root=h-disc.clamp_min(0).sqrt()
    nearest=t.where((disc>=0)&(root>0),root,6.).amin((2,3))
    near=-.25*(1-nearest/.28).clamp(0,1).square()
    controls=gpu([obs[n]['actions'] for n in ns]).repeat_interleave(100,dim=1)
    last=gpu([obs[n]['previous'] for n in ns])
    seq=t.cat((last[:,None],controls),dim=1).float()
    delta2=seq.diff(dim=1).square()
    smooth=-.005*(delta2[:,:,0]+delta2[:,:,1]).double()
    step=t.tensor([meta[n]['step'] for n in ns],device='cuda')
    stall=-.02*(((1+controls[:,:,0]).square()/4<.04)&(times[None]!=step[:,None])).double()
    zero=t.zeros_like(near)
    vals=t.stack((-.005*distance[:,1:],zero-.005,zero,near,smooth,zero,stall),2)
    seg=(vals*mask[:,:,None]).reshape(572,4,100,7).sum(2)
    full=seg.sum(1)
    B2=-12.*(gpu([meta[n]['minimum'] for n in ns]).amin(1)<=0).double()
    terms=t.stack((old[:,0],old[:,2],old[:,3],full.sum(1),old[:,5],B2),1)
    matrix=gpu([[1,1,1,0,1,0],[1,1,0,1,1,0],[1,1,1,0,0,1],[1,1,0,1,0,1]])
    scores=terms@matrix.T
    assert (scores[:,0]-gpu([ref[n]['scores'][3] for n in ns])).abs().max().item()<=1e-9
    for n,d,u,w,z in zip(ns,seg.tolist(),full.tolist(),terms.tolist(),scores.tolist(),strict=True):
        meta[n].update(segment=d,parts=u,terms=w,scores=z)
    mapping={n:i for i,n in enumerate(ns)};keys=sorted(blocks)
    loc=t.tensor([[mapping[n] for n in blocks[k]] for k in keys],device='cuda')
    M=t.cat((terms,scores,full),1)[loc]
    D=gpu([[-1,1,0,0],[-1,0,1,0],[-1,0,0,1],[0,-1,1,0],[0,-1,0,1],[0,0,-1,1],[1,-1,-1,1]])@M
    pairs=dict(zip([k+':'+s for k in keys for s in SIDES],D[:,:6].reshape(-1,17).tolist(),strict=True))
    inter=dict(zip(keys,D[:,6].tolist(),strict=True))
    save(out,'MAIN5',meta,pairs,inter,t.cuda.get_device_name())
if __name__=='__main__':run()
