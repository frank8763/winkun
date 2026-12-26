"""Second archive view. CUDA reductions over immutable signed gap arrays."""
from t1200s_io import *
import torch as t
import numpy as np
def gpu(x):return t.as_tensor(x,dtype=t.float64,device='cuda')
def chk(x):assert x.abs().amax().item()<=1e-9
def run():
    out=start('MAIN5')
    a,b,pins=frozen(out,'MAIN5')
    names=sorted(a);xs=[a[n] for n in names]
    raw=gpu(np.load(F/'MAIN5.npy',allow_pickle=False))
    g=gpu(np.load(R/'t1195_heading_collision/MAIN5.npy',allow_pickle=False)).unsqueeze(3).expand(-1,-1,-1,8).clone()
    g[:,200:,:,1:7]=raw[:,:,:,:6];g[:,:,:,7]=gpu(np.load(Y/'MAIN5.npy',allow_pickle=False))[:,1:,8:]
    assert t.isfinite(g).all() and (raw[:,:,:,6]<=g[:,200:].amin(3)).all()
    low=t.minimum(g[:,:200,: ,0].amin(1)-1e-9,raw[:,:,:,6].amin(1))
    chk(low-gpu([x['lower'] for x in xs]));chk(raw[:,-1,:,6]-gpu([x['tail'] for x in xs]))
    first=t.where(g<=0,t.arange(1,401,device='cuda')[None,:,None,None],401).amin(1)
    times=first.amin(1)
    code=(first==times[:,None,:]).long()*t.tensor([1,2],device='cuda')[None,:,None]
    code=code.sum(1).masked_fill(times==401,0)
    events=[[[['none','front','rear','both'][c],j] for c,j in zip(cs,ts,strict=True)]
            for cs,ts in zip(code.tolist(),times.masked_fill(times==401,0).tolist(),strict=True)]
    assert events==[x['event'] for x in xs]
    v=t.cat([g[:,-1],g.amin(1),(-12.*(times<=400).double()).unsqueeze(1)],1)
    chk(v-gpu([x['values'] for x in xs]))
    q=gpu([[x['old'],x['new']] for x in xs])
    chk(q[:,:,:4].sum(2)-q[:,:,4]);chk(q[:,:,3]-v[:,4,[0,7]])
    indices=t.tensor([[0,2,4,6],[0,1,4,5],[0,1,2,3]],device='cuda')
    dif=v[:,:,indices+t.tensor([[1],[2],[4]],device='cuda')]-v[:,:,indices]
    chk(dif.amin(3)-gpu([x['lo'] for x in xs]));chk(dif.amax(3)-gpu([x['hi'] for x in xs]))
    phi=gpu([x['phi'] for x in xs])
    chk(dif@gpu([2,1,1,2])/6.-phi);chk(phi.sum(2)-v[:,:,7]+v[:,:,0])
    last=v[:,1,[0,7]].tolist();least=v[:,3,[0,7]].tolist()
    rows={n:dict(edge=[events[j][m]+[last[j][k],least[j][k]] for k,m in enumerate((0,7))],
             history=a[n]['history'],fold=a[n]['fold'],lower=low[j].tolist()) for j,n in enumerate(names)}
    emit(out,'MAIN5',rows,pins,t.cuda.get_device_name())
if __name__=='__main__':run()
