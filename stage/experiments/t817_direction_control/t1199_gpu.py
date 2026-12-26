"""Second route. CUDA endpoint contrasts, rotation matrices and batched geometry."""
from t1199_sources import *
import torch as t
def gpu(x):return t.as_tensor(x,device='cuda',dtype=t.float64)
class Device:
    tensor=staticmethod(gpu)
    def __init__(self):self.t=t
def orient(q):
    w,i,j,k=q[...,3:7].unbind(-1)
    return t.stack((t.atan2(2*(i*j+w*k),1-2*(j*j+k*k)),
      t.atan2(2*(w*i+j*k),1-2*(i*i+j*j)),t.asin(2*(w*j-i*k))),-1)
def rot(a):
    c,s=a.cos(),a.sin()
    return t.stack((c,s,-s,c),-1).reshape(*a.shape,2,2)
def run():
    out=start('MAIN5')
    ns,banks,obs,e,old,base,blocks,model=inputs(out,'MAIN5')
    geo,=pure('t1182_main.py',['geometry'])
    z=t.zeros((572,401,10),device='cuda',dtype=t.float64)
    z[:,1:201,8:]=gpu(old[:,:200])
    models=gpu(np.stack(banks,axis=2))
    angles=orient(models)
    assert angles[:,:,:,0].diff(dim=1).abs().amax().item()<math.pi
    stats=t.stack(((models[:,:,:,12]-models[:,:,:,11])*.12,angles[:,:,:,0]),-1)
    z[:,201:,:6]=(stats[:,201:]-stats[:,200:201]).reshape(572,200,6)
    terms=z[:,:,:6].reshape(572,401,3,2)
    z[:,:,6:8]=terms.mean(2)-terms[:,:,2]
    d,yaw=z[:,:,6:8].unbind(2)
    q=models[:,:,2].clone();att=angles[:,:,2]
    h=att[:,:,0];axis=t.stack([h.cos(),h.sin()],2)
    raw=q[:,:,:2].diff(dim=1)-axis[:,:-1]*gpu(e)[:,:,None]
    world=(raw.unsqueeze(2)@rot(yaw[:,:-1])).squeeze(2)
    assert world.norm(dim=2).amax().item()<.02
    loc=q[:,:1,:2].clone()
    q[:,1:,:2]=loc+world.cumsum(1)
    w,x,y,u=q[:,:,3:7].clone().unbind(2)
    c=(yaw*.5).cos();s=(yaw*.5).sin()
    q[:,:,3:7]=t.stack((c*w-s*u,c*x-s*y,c*y+s*x,c*u+s*w),2)
    orig=q[:,:,11:13].clone()
    q[:,:,11:13]+=d[:,:,None]*gpu([-.5,.5])/.12
    assert ((q[:,:,11:13]-orig).diff(dim=2).squeeze(2)*.12-d).abs().amax().item()<1e-9
    compare=orient(q)-att
    assert compare[:,:,1:].abs().amax().item()<1e-9 and (compare[:,:,0]-yaw).sin().abs().amax().item()<1e-9 and (compare[:,:,0]-yaw).cos().amin().item()>.999999999
    ids=t.arange(572,device='cuda');clock=t.arange(1,401,device='cuda')
    L=t.tensor([base[n]['L'] for n in ns],device='cuda')
    initial=rot(h[:,0])
    goal=loc+(gpu([obs[n]['goal'] for n in ns])[:,None]@initial)
    relative=goal-q[:,:,:2];dist=relative.norm(dim=2)
    mask=clock[None]<=L[:,None]
    assert dist[:,1:][mask].min().item()>.35
    Pnew=80*(dist[:,0]-dist[ids,L])
    oldpos=loc[:,0]+raw.cumsum(1)[ids,L-1]
    origP=80*(dist[:,0]-(goal[:,0]-oldpos).norm(dim=1))
    old_terms=gpu([[base[n]['P'],base[n]['terms'][1],base[n]['terms'][3],base[n]['terms'][5],base[n]['scores'][3]] for n in ns])
    assert (origP-old_terms[:,0]).abs().amax().item()<1e-9
    heading=h+yaw
    forward=t.stack([heading.cos(),heading.sin()],2)
    cs=((relative*forward).sum(2)/dist)[:,1:].clamp_min(0)
    gain=gpu([obs[n]['actions'] for n in ns])[:,:,0].add(1).square()*.0075
    Anew=((cs*mask).reshape(572,4,100).sum(2)*gain).sum(1)
    track=gpu([obs[n]['people'] for n in ns])
    centers=track[:,None,:,:2]+track[:,None,:,2:]*(clock[200:].double()[None,:,None,None]*.002)
    centers=centers@initial[:,None]+loc[:,None]
    dev=Device()
    for j in range(0,572,32):
        health()
        cars=q[j:j+32,200:400].repeat_interleave(2,1).reshape(-1,13).cpu().numpy()
        points=centers[j:j+32].reshape(-1,2).cpu().numpy()
        gap=geo(dev,cars,points,np.full(len(cars),.22),model)
        z[j:j+32,201:,8:]=gpu(gap).amin(1).reshape(-1,200,2)
    g=z[:,1:,8:];lo=g.amin(1)
    first=t.where(g<=0,clock[None,:,None],401).amin(1)
    tick=first.amin(1)
    event=t.where(tick==401,0,t.where(first[:,0]==first[:,1],3,first.argmin(1)+1))
    penalties=-12.*(tick<=400).double()
    partial=t.stack([Pnew,Anew,old_terms[:,2],penalties],1)
    full=t.cat([old_terms,partial,partial.sum(1,keepdim=True)],1)
    data=[v.tolist() for v in [full,first.masked_fill(first==401,0),event,tick.masked_fill(tick==401,0),lo,g[:,-1,1]]]
    rows={}
    for n,(v,ft,ev,j,b,end) in zip(ns,zip(*data),strict=True):
        x=base[n]
        rows[n]=dict(old=v[:5],new=v[5:],fold=x['fold'],input=x['input'],L=x['L'],
           before=[x['event'],x['step'],x['last'][1],x['minimum'][1]],first=ft,minimum=b,
           after=[['none','front','rear','both'][ev],j,end,b[1]])
    ids={n:i for i,n in enumerate(ns)};keys=sorted(blocks)
    index=t.tensor([[ids[n] for n in blocks[k]] for k in keys],device='cuda')
    matrix=gpu([[-1,1,0,0],[-1,0,1,0],[-1,0,0,1],[0,-1,1,0],[0,-1,0,1],[0,0,-1,1],[1,-1,-1,1]])
    values=matrix@full[index]
    pairs=dict(zip([k+':'+b for k in keys for b in SIDES],values[:,:6].reshape(-1,10).tolist(),strict=True))
    inter=dict(zip(keys,values[:,6].tolist(),strict=True))
    save(out,'MAIN5',z.cpu().numpy(),rows,pairs,inter,t.cuda.get_device_name())
if __name__=='__main__':run()
