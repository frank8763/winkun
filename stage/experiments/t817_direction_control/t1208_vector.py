"""CUDA implementation: relative complex headings and masked matrix reductions."""
from t1208_control import *
import torch as t
def gpu(x):
    return t.as_tensor(x,dtype=t.float64,device='cuda')
def sign(x):
    return t.where(x.abs()<=EPS,0.,x.sign()).long()
def split(tag):
    data=gpu(fixed(tag,'contributions'))
    op=gpu([[1,0,0,0,1],[0,1,0,1,1],[0,0,1,1,1],[0,1,0,1,1],[0,0,1,1,1]])
    resp=data@op
    w,left,right,turn,total=resp.unbind(2)
    first=t.stack((data[:,:,1],data[:,:,2],left,w),2)
    last=t.stack((data[:,:,3],data[:,:,4],right,turn),2)
    mask=sign(first)*sign(last)
    canceled=t.where(first*last<0,2*t.minimum(first.abs(),last.abs()),0.)
    gross=data.abs().sum(-1,keepdim=True)
    assert (gross[:,:,0]-total.abs()-canceled.sum(-1)).abs().max().item()<=EPS
    cat=t.where(mask[:,:,3]==1,2,3)
    contested=(mask[:,:,3]==-1)&(sign(total)!=0)
    cat=t.where(contested,(turn.abs()>w.abs()).long(),cat)
    s=sign(resp)
    changed=sign(total[:,:,None]-resp[:,:,:3])!=s[:,:,4:]
    flags=t.cat([cat[:,:,None],mask== -1,changed,s,sign(gpu(fixed(tag,'old')))[:,:,None]],2)
    return dict(response=resp.cpu().numpy(),cancel=t.cat([gross,canceled],2).cpu().numpy(),
                flags=flags.to(t.int8).cpu().numpy())
def relative(q):
    w,x,y,z=q.unbind(2)
    a=1-2*(y*y+z*z);b=2*(x*y+z*w)
    return t.atan2(a[:,:1]*b-b[:,:1]*a,a[:,:1]*a+b[:,:1]*b)
def score(tag,names,fold):
    w,c,h,p,q,y,cache,geom,L=evidence(tag,names)
    lengths=t.as_tensor(L,device='cuda')[:,None]
    step=t.arange(1,301,device='cuda')[None,:]
    arm=t.arange(1220,device='cuda')[:,None]
    valid=step<=lengths
    observed=t.nn.utils.rnn.pad_sequence([t.from_numpy(k) for k in cache],batch_first=True)
    truth=t.cat((gpu(y),1000*(relative(gpu(observed))-relative(gpu(geom)))),0)
    truth=truth.masked_fill(~valid,0.)
    P=gpu(p);Q=gpu(q);H=gpu(h);C=gpu(c)
    T=sign(truth);A=sign(P);B=sign(Q)
    tr=t.where(A==T,2,0)+t.where(B==T,1,0)
    mag=Q.abs();base=truth.abs()
    cl=t.where((B*T)==0,0,t.where(B!=T,1,t.where(mag>2*base+EPS,2,t.where(mag>base+EPS,3,4))))
    classes=t.stack((tr,cl),2).masked_fill(~valid[:,:,None],-1)
    one=(tr[:,:,None]==t.arange(4,device='cuda')).double()
    err=t.stack((base,(P-truth).abs(),(Q-truth).abs()),2)
    sq=err.square()
    points=t.cat([valid.double()[:,:,None],one,t.stack([err,sq],3).flatten(2)],2)
    per=points.masked_fill(~valid[:,:,None],0.).reshape(1220,3,100,11).sum(2)
    cost=t.stack([err[:,:,2]-base,sq[:,:,2]-sq[:,:,0],err[:,:,2]-err[:,:,1],sq[:,:,2]-sq[:,:,1]],2)
    # Magnitude-only loss; the residual relative to it is the directional contribution.
    magerr=(t.stack((P,Q),2).abs()-base[:,:,None]).abs()
    dir_a=err[:,:,1:]-magerr
    dir_s=sq[:,:,1:]-magerr.square()
    assert min(dir_a.amin().item(),dir_s.amin().item())>=-1e-9
    components=t.stack([magerr,dir_a,magerr.square(),dir_s],3).flatten(2)
    def account(mask):
        i,j=mask.nonzero(as_tuple=True)
        n=len(i)
        if n==0:return dict(n=0,arms=0)
        ag=t.cat([one[i,j],C[i,j],err[i,j],sq[i,j],components[i,j]],1).sum(0)
        e=t.stack([ag[9:12]/n,(ag[12:15]/n).sqrt()],1)
        kind=cl[i,j,None]==t.arange(5,device='cuda')
        shifts=one[i,j]
        denom=t.ones((n,1),device='cuda',dtype=t.float64)
        table=t.cat((kind,shifts),1).T@t.cat((denom,cost[i,j]/n),1)
        cases=[[int(u[0]),*u[1:]] for u in table.tolist()]
        flags=H[i,j]
        grp=t.cat([flags[:,:1]==t.arange(4,device='cuda'),flags[:,1:8]],1)
        counts=grp.T@t.cat((denom,shifts,cost[i,j,2:]/n),1)
        bins=[[*map(int,u[:5]),*u[5:]] for u in counts.tolist()]
        return dict(n=n,arms=int(mask.any(1).count_nonzero()),trans=ag[:4].long().tolist(),
             mass=(ag[4:9]/n).tolist(),errors=e.tolist(),components=(ag[15:]/n).reshape(2,4).tolist(),
             categories=cases[:5],moves=cases[5:],mode=bins[:4],opposing=bins[4:8],decisive=bins[8:])
    cells={}
    F=gpu(fold)[:,None]
    for batch,m in [('original',arm<=647),('grid',arm>647),('all',arm>=0)]:
        health()
        mask=valid&m
        def add(key,cond):cells[batch+'/'+key]=account(mask&cond)
        add('prefix',valid);add('terminal',step==300);add('endpoint',step==lengths)
        for k in range(5):add(f'fold_{k}',F==k)
        for start in range(0,300,100):
            window=(step>start)&(step<=start+100)
            add(f'steps_{start+1}_{start+100}',window)
            add('complete_'+str(start//100),window&(lengths==300))
            for k in range(5):add(f'fold_{k}_segment_{start//100}',window&(F==k))
        if batch=='grid':
            add('f2_late',(F==2)&(step>200));add('f2_early',(F==2)&(step<=200))
            add('others_late',(F!=2)&(step>200));add('others_early',(F!=2)&(step<=200))
    focus={}
    for name in CASES:
        i=names.index(name)
        j=int(L[i]-1)
        focus[name]=dict(length=j+1,fold=int(fold[i]),end=[float(x[i,j]) for x in (truth,P,Q)],
            response=w[i,j].tolist(),flags=h[i,j].tolist(),prefix=account((arm==i)&valid),segments=per[i].tolist())
    code=H[names.index(CASES[2]),-1,8:]
    same=(H[:,-1,8:]==code).all(1)&valid[:,299]
    signs=t.stack([T[:,299],A[:,299],B[:,299]],1)
    members={names[i]:a for i,a in zip(t.nonzero(same).flatten().tolist(),signs[same].tolist())}
    loss=same&(T[:,-1]==A[:,-1])&(T[:,-1]!=-1)
    conflict=dict(code=code.long().tolist(),members=members,lost=sorted(names[i] for i in loss.nonzero().flatten().tolist()))
    return dict(target=truth.cpu().numpy(),classes=classes.to(t.int8).cpu().numpy(),per_arm=per.cpu().numpy()),dict(
        cells=cells,focus=focus,conflict=conflict,names=names)
