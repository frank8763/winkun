"""CUDA route: body quaternions, batched mask projections, factorial Shapley matrix."""
from t1200_sources import *
import torch as t
def gpu(v):return t.as_tensor(v,dtype=t.float64,device='cuda')
class Device:
    tensor=staticmethod(gpu)
    def __init__(self):self.t=t
def run():
    out=start('MAIN5')
    ns,f,q,old,z,tr,model,pins=inputs(out,'MAIN5')
    geom,=pure('t1182_main.py',['geometry'])
    dev=Device()
    c=max(abs(1.-2*model['geom_quat'][j][1]**2) for j in [29,31])
    base=gpu(q[:,200:]);orig=gpu(old);delta=gpu(z)
    yaw=delta[:,200:400,7];turn=delta[:,200:400,6]/.24
    step=base[:,:,:2].diff(dim=1)
    cs=yaw[:,:-1].cos();sn=yaw[:,:-1].sin()
    mat=t.stack((cs,sn,-sn,cs),2).reshape(N,199,2,2)
    rot=(step[:,:,None,:]@mat).squeeze(2)
    shift=t.zeros_like(base[:,:,:2]);shift[:,1:]=(rot-step).cumsum(1)
    pad=t.zeros_like(yaw)
    pad[:,1:]=(step.norm(dim=2)*yaw[:,:-1].square()).cumsum(1)*.125
    half=yaw*.5
    w,x,y,b=base[:,:,3:7].unbind(2)
    ca,sa=half.cos(),half.sin()
    quat=t.stack((ca*w-sa*b,ca*x-sa*y,ca*y+sa*x,ca*b+sa*w),2)
    track=gpu(tr)
    clock=t.arange(1,401,device='cuda')
    people=track[:,None,:,:2]+track[:,None,:,2:]*(clock[200:].double()[None,:,None,None]*.002)
    m=t.arange(1,7,device='cuda')
    raw=t.empty((N,200,2,7),device='cuda',dtype=t.float64)
    raw[:,0,:,:6]=orig[:,200,:,None]
    full=base.clone();full[:,:,:2]+=shift;full[:,:,3:7]=quat;full[:,:,11:13]+=turn[:,:,None]*gpu([-1,1])
    flags=(m[:,None]&t.tensor([1,1,0,2,2,2,2,0,0,0,0,4,4],device='cuda'))!=0
    for i in range(0,N,16):
        health()
        sl=slice(i,i+16)
        hybrid=t.where(flags[None,None],full[sl,1:,None],base[sl,1:,None])
        cars=hybrid[:,:,None].expand(-1,-1,2,-1,-1).reshape(-1,13).cpu().numpy()
        points=people[sl,1:,:,None].expand(-1,-1,-1,6,-1).reshape(-1,2).cpu().numpy()
        vals=geom(dev,cars,points,np.full(len(cars),.22),model)
        raw[sl,1:,:,:6]=gpu(vals).amin(1).reshape(-1,199,2,6)
    g=orig[:,:,:,None].expand(-1,-1,-1,8).clone()
    g[:,200:,:,1:7]=raw[:,:,:,:6];g[:,:,:,7]=delta[:,1:,8:]
    endpoints=t.stack((base[:,:,:2],full[:,:,:2]),2)
    M2=(people[:,:,:,None]-endpoints[:,:,None]).square().sum(4).amax(3)
    variance=.25*(shift.square().sum(2)[:,:,None]+M2*yaw.square()[:,:,None])
    radius=(.22+g[:,200:,:,:4].amin(3)).clamp_min(0.)
    spin_cost=(.12**2+.035**2)**.5*c*turn.abs()
    floor=orig-1e-9
    floor[:,200:]=(radius.square()-variance).clamp_min(0.).sqrt()-.22-1e-9
    floor[:,200:]-=.125*M2.sqrt()*yaw.square()[:,:,None]+(spin_cost+pad)[:,:,None]
    assert (floor<=g.amin(3)).all().item()
    raw[:,:,:,6]=floor[:,200:]
    first=t.where(g<=0,clock[None,:,None,None],401).amin(1)
    stop=first.amin(1);event=t.where(stop>400,0,t.where(first[:,0]==first[:,1],3,1+first.argmin(1)))
    penalty=-12.*(stop<=400).double()
    vals=t.cat([g[:,-1],g.amin(1),penalty[:,None]],1)
    T=t.zeros((8,3),dtype=t.float64,device='cuda')
    ranges=[]
    for j in range(3):
        bits=[i for i in range(8) if (i&(1<<j))==0]
        W=[math.factorial(i.bit_count())*math.factorial(2-i.bit_count())/6 for i in bits]
        ids=t.tensor(bits,device='cuda')
        T[ids,j]=-gpu(W);T[ids+(1<<j),j]=gpu(W)
        dif=vals[:,:,ids+(1<<j)]-vals[:,:,ids]
        ranges.append(t.stack([dif.amin(2),dif.amax(2)],2))
    phi=vals@T;lo,hi=t.stack(ranges,2).unbind(3)
    assert (phi.sum(2)-vals[:,:,7]+vals[:,:,0]).abs().amax().item()<1e-9
    rows={}
    stacks=[v.tolist() for v in [vals,phi,lo,hi,event,stop.masked_fill(stop>400,0),floor.amin(1),floor[:,-1]]]
    for n,(values,p,l,h,events,times,lower,tail) in zip(ns,zip(*stacks),strict=True):
        rec=f['arms'][n]
        ev=[[['none','front','rear','both'][code],j] for code,j in zip(events,times,strict=True)]
        for j,k,b in [(0,'old','before'),(7,'new','after')]:
            assert ev[j]==rec[b][:2] and values[4][j]==rec[k][3]
            assert abs(values[1][j]-rec[b][2])<1e-9 and abs(values[3][j]-rec[b][3])<1e-9
        rows[n]=dict(values=values,event=ev,phi=p,lo=l,hi=h,lower=lower,tail=tail,
                    old=rec['old'],new=rec['new'],fold=rec['fold'],history=rec['input'][0])
    save(out,'MAIN5',raw.cpu().numpy(),rows,pins,t.cuda.get_device_name())
if __name__=='__main__':run()
