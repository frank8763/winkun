"""Forecast route two. Independent batched Cartesian projection, native CUDA masks and contrasts."""
from t1195_sources import *
import torch as t
def gpu(a):return t.as_tensor(a,device='cuda',dtype=t.float64)
class Device:
    tensor=staticmethod(gpu)
    def __init__(self):self.t=t
def run():
    out=start('MAIN5')
    ns,blocks,meta,pack,obs,bank,e,old,model=inputs(out,'MAIN5')
    a=np.linspace(-.75*np.pi,.75*np.pi,48,dtype='f4').astype(float)
    feature,=pure('t1098_data.py',['readout'],A=a,XY=np.stack([np.cos(a),np.sin(a)],1))
    basis,=pure('t1098_fit.py',['actionbasis'])
    make,gap=pure('t1099_value_r2.py',['make','gap'],actionbasis=basis)
    geometry,=pure('t1182_main.py',['geometry'])
    dev=Device()
    f,x,b=make([dict(feature=feature(h),action_normalized=u) for h,u in pack])
    prev=(gpu(x)-gpu(old['center']))@gpu(old['beta'])
    raw=gpu(gap(f,.8))*1000;corrected=raw+gpu(b)@gpu(old['corr']).T
    def prob(z):return t.sigmoid((-5*z.amin(1)).clamp(-60,60))
    B0=-12*(prob(corrected)-prob(raw))
    q=gpu(bank)
    w,x,y,z=q[:,:,3:7].unbind(2)
    axis=t.stack((1-2*(y*y+z*z),2*(w*z+x*y)),2)
    axis=axis/axis.norm(dim=2,keepdim=True)
    c,s=axis[:,0].unbind(1)
    rot=t.stack((c,s,-s,c),1).reshape(572,2,2)
    q[:,1:,:2]-=(gpu(e)[:,:,None]*axis[:,:-1]).cumsum(1)
    goal=t.bmm(gpu([obs[n]['goal'] for n in ns])[:,None],rot)[:,0]+q[:,0,:2]
    target=goal[:,None]-q[:,:,:2];distance=target.norm(dim=2)
    L=t.tensor([meta[n]['L'] for n in ns],device='cuda')
    ids=t.arange(572,device='cuda')
    P=gpu([meta[n]['P'] for n in ns])
    assert (80*(distance[:,0]-distance[ids,L])-P).abs().max().item()<1e-9
    times=t.arange(1,401,device='cuda')
    mask=times[None,:]<=L[:,None]
    assert (distance[:,1:][mask]>.35).all().item()
    cos=((target[:,1:]*axis[:,1:]).sum(2)/distance[:,1:]).clamp_min(0)
    ratio=(1+gpu([obs[n]['actions'] for n in ns])[:,:,0]).square()*.25
    H=.03*(cos*mask).reshape(572,4,100).sum(2)*ratio
    H1=H.sum(1)
    tracks=gpu([obs[n]['people'] for n in ns])
    delta=tracks[:,None,:,:2]+times[None,:,None,None].double()*.002*tracks[:,None,:,2:]
    people=(delta@rot[:,None])+q[:,0,None,None,:2]
    poses=q[:,:-1].cpu().numpy();pts=people.cpu().numpy()
    dist=np.empty((572,400,2))
    for i in range(0,len(ns),32):
        health()
        car=np.repeat(poses[i:i+32],2,axis=1).reshape(-1,13)
        centers=pts[i:i+32].reshape(-1,2)
        val=geometry(dev,car,centers,np.full(len(car),.22),model)
        dist[i:i+32]=val.min(1).reshape(-1,400,2)
    d=gpu(dist)
    first=t.where(d<=0,times[None,:,None],401).amin(1)
    idx=first.amin(1)
    who=t.where(idx==401,0,t.where(first[:,0]==first[:,1],3,1+first.argmin(1)))
    minima=d.amin(1);B1=-12*t.sigmoid((-5000*minima.amin(1)).clamp(-60,60))
    terms=t.stack((P,prev[:,1],H1,prev[:,2],B0,B1),1)
    design=gpu([[1,1,0,1,1,0],[1,0,1,1,1,0],[1,1,0,1,0,1],[1,0,1,1,0,1]])
    scores=terms@design.T
    results=[a.tolist() for a in (H,terms,scores,first.masked_fill(first==401,0),who,
                                   idx.masked_fill(idx==401,0),minima,d[:,-1])]
    for n,(h,u,v,l,r,j,f,p) in zip(ns,zip(*results),strict=True):
        meta[n].update(heading=h,terms=u,scores=v,first=l,event=['none','front','rear','both'][r],step=j,minimum=f,last=p)
    mapping={n:i for i,n in enumerate(ns)};keys=sorted(blocks)
    loc=t.tensor([[mapping[n] for n in blocks[k]] for k in keys],device='cuda')
    matrix=t.cat((terms,scores),1)[loc]
    i,j=t.triu_indices(4,4,offset=1,device='cuda')
    assert [str(x)+str(y) for x,y in zip(i.tolist(),j.tolist())]==SIDES
    v=(matrix[:,j]-matrix[:,i]).reshape(-1,10).tolist()
    pairs=dict(zip([k+':'+s for k in keys for s in SIDES],v,strict=True))
    inter=dict(zip(keys,(gpu([1,-1,-1,1])@matrix).tolist(),strict=True))
    save(out,'MAIN5',meta,pairs,inter,dist,t.cuda.get_device_name())
if __name__=='__main__':run()
