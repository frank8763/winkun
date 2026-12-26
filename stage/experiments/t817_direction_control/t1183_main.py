"""CUDA double-precision distance endpoints and paired residual partition."""
from t1178_control import *
import torch
import numpy as np

def arr(x):
    return torch.as_tensor(np.asarray(x),device='cuda',dtype=torch.float64)
def as_set(names,mask):
    return [n for n,b in zip(names,mask.tolist(),strict=True) if b]

def stats(a,mask):
    u=a[mask];m=len(u)
    square=(u[:,[6,3,4]]**2).sum(dim=0)
    cross=(2*u[:,3]*u[:,4]).sum()
    assert abs((square[1:].sum()+cross-square[0]).item())<1e-9
    count=torch.bincount(u[:,2:6].abs().argmax(dim=1),minlength=4)
    return [m,square.tolist()+[cross.item()],(square/m).sqrt().tolist() if m else [],count.tolist()]

def run():
    out=start('MAIN')
    T5=load(R/'t1175_progress/MAIN.json')['findings']['pairs']
    t6=load(R/'t1176_goal_frame/CUDA_FORECAST.json')
    t7=load(R/'t1177_rear_projection/MAIN.json')['findings']['rows']
    groups=sorted(set(k[:-3] for k in T5))
    ids=[s+':'+u for s in groups for u in ('01','23')]
    names=sorted(t7)
    assert (len(names),len(groups))==(572,143)
    index={n:i for i,n in enumerate(names)}
    ab=torch.tensor([[index[n] for n in T5[k][0]] for k in ids],device='cuda')
    assert ab.unique().numel()==572
    steps=torch.arange(572,device='cuda')
    result={};matrix={};wrong={};late={}
    for tag,path,score in [('new','t1181_visible_state','t1182_visible_score'),('old','t1178_ego','t1179_ego_score')]:
        health()
        f=load(R/score/'MAIN.json')['findings']
        meta=load(R/path/'MAIN5.json')['findings']
        head=load(R/path/'MAIN6.json')['findings']
        assert list(meta)==names==sorted(f['rows'])
        assert all(f['pairs'][k][0]==T5[k][0] for k in ids)
        assert all(t7[n][:2]==[f['rows'][n][0]-600,f['rows'][n][1]] and
                   head[n]['people']==t6[n][1] for n in names)
        q=arr(np.load(R/path/'MAIN5.npy',allow_pickle=False))
        assert q.shape==(572,401,13) and q.is_cuda
        xy=q[:,:,:2]
        assert xy.diff(dim=1).norm(dim=2).max().item()<.02
        p=xy-xy[:,:1]
        w,x,y,z=q[:,0,3:7].T
        angle=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        c=angle.cos();s=angle.sin()
        rot=torch.stack((c,-s,s,c),1).reshape(-1,2,2)
        d=(arr([meta[n]['goal'] for n in names])[:,None,:]-torch.bmm(p,rot)).norm(dim=2)
        t=arr([[f['rows'][n][0]-500,f['plans'][n][0]] for n in names]).long()
        assert 100<t.min().item() and t.max().item()<=400
        C=80*(d[:,100:101]-d.gather(1,t));H=80*(d[:,0]-d[:,100])
        plan=arr([[f['plans'][n][2][0],f['plans'][n][3]] for n in names])
        assert (torch.stack([C[:,1]+H,H],1)-plan).abs().max().item()<1.e-9
        rear=arr([[f['rows'][n][2]['6']['last'][1],t7[n][3][2],t7[n][4][2]] for n in names])
        mat=torch.cat((C.flip(1),H[:,None],rear,-rear.diff(dim=1)),1)
        arms={n:ts+v+[f['rows'][n][1],f['rows'][n][2]['6']['first'][1]] for n,ts,v in zip(names,t.tolist(),mat.tolist(),strict=True)}
        target=arr([T5[k][4][::2] for k in ids])
        diff=mat[ab[:,1],:3]-mat[ab[:,0],:3]
        obs=arr([f['pairs'][k][3] for k in ids])
        assert (diff[:,[2,0]]-obs).abs().max().item()<1e-9
        value=arr([f['pairs'][k][1] for k in ids])
        h=diff[:,2]-target[:,0]
        k=diff[:,1]-target[:,1]
        delay=diff[:,0]-diff[:,1]
        cont=obs[:,1]-target[:,1]
        non=value[:,7]-value[:,0]-h-cont
        assert (value[:,3]-target.sum(1)).abs().max().item()<1e-9
        a=torch.stack([value[:,0],value[:,7],h,k,delay,non,cont],dim=1)
        assert (a[:,3:5].sum(1)-a[:,6]).abs().max().item()<1e-9
        assert (a[:,2:6].sum(1)-a[:,1]+a[:,0]).abs().max().item()<1e-9
        ag=a.reshape(143,2,7);dd=ag[:,1]-ag[:,0]
        sign=(ag[:,:,:2].sign()*(ag[:,:,:2].abs()>1e-10)).long()
        assert (sign[:,:,0]!=0).all()
        miss=(sign[:,:,0]!=sign[:,:,1])
        flips=sign.prod(1)<0
        real=flips[:,0];false=flips[:,1]&~real;failed=real&miss.any(1)
        wrong[tag]=miss.flatten()
        late[tag]=(t[:,1]!=t[:,0])[ab].any(1)
        matrix[tag]=a
        result[tag]=dict(arms=arms,pairs=dict(zip(ids,a.tolist())),inter=dict(zip(groups,dd.tolist())),
            wrong=as_set(ids,wrong[tag]),shift=as_set(ids,late[tag]),miss=as_set(groups,failed),
            false=as_set(groups,false),true=as_set(groups,real),
            blocks={key:stats(dd,mask) for key,mask in [('true',real),('miss',failed),('false',false)]})
    overtime=late['old']|late['new']
    for tag,a in matrix.items():
        masks=dict(all=torch.ones_like(overtime),timing=late[tag],exact=~late[tag],wrong=wrong[tag],
                   both_exact=~overtime,either_off=overtime,lost=wrong['new']&~wrong['old'])
        result[tag]['sets']={key:stats(a,mask) for key,mask in masks.items()}
    finish(out,'MAIN','CUDA',physics=0,policy_queries=0,device=torch.cuda.get_device_name(),findings=result)
if __name__=='__main__':run()
