from t1201r1_io import *
from t1176_gpu import observe
import torch as t
def gpu(v):
    return t.as_tensor(v,dtype=t.float64,device='cuda')
def gradient():
    a=gpu([.2,-.3]).requires_grad_(True)
    d,s=a
    z=((1+d)/2)**2*(1+s)-s*s
    loss=-z+10*t.relu(1.02-z+t.nn.functional.softplus(z))**2+5*t.sigmoid(-z)+t.nn.functional.softplus(z)
    return t.autograd.grad(loss,a)[0].tolist()
def run():
    out=start('MAIN')
    fixtures(); grad=gradient()
    seq,cloud,_=streams(out,'MAIN')
    rows={}
    for name,ids,h,a in seq:
        state=np.r_[h[5,53:56],h[5,113:119]]
        rows[name]=[ids,a,state.tolist(),observe(h),[],None]
    active=[v for v in rows.values() if v[3]]
    if active:
        m=gpu([v[3] for v in active])
        x=(m[:,:,0]+.6*m[:,:,2]-.598*gpu([v[2][0] for v in active])[:,None]).abs()
        y=(m[:,:,1]+.6*m[:,:,3]).abs()
        body=t.hypot(t.relu(x-.43),t.relu(y-.27))
        wheels=t.hypot(t.relu((x-.30).abs()-.12),t.relu(y-.305))
        gaps=(t.minimum(body,wheels)-.22)*1000
        for v,g in zip(active,gaps.tolist(),strict=True):v[4]=g
    mat=gpu([v[1] for v in rows.values()])
    nearest=t.cdist(mat,gpu(cloud),compute_mode='donot_use_mm_for_euclid_dist').amin(1)
    for v,d in zip(rows.values(),nearest.tolist(),strict=True):v[5]=d
    output(out,'MAIN',rows,grad)
if __name__=='__main__':run()
