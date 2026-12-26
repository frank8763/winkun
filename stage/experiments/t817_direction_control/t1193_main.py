"""CUDA labels route. Use sealed contrasts, incidence matrix and signed ordered prefixes."""
from t1193_sources import *
import torch as t
def gpu(x):return t.as_tensor(x,dtype=t.float64,device='cuda')
def same(x,y):assert (x-y).abs().max().item()<=1e-9
def read9(source,keys):
    assert all(source[k][0]==100 for k in keys)
    a=gpu([source[k][1:] for k in keys]);assert a.shape==(len(keys),3,40)
    rows=-a[:,:,[0,32,33]]
    same(rows[:,:,0],rows[:,:,1:].sum(2));same(rows[:,2],rows[:,:2].sum(1))
    return rows.reshape(len(keys),9)
def run():
    out=start('MAIN')
    obs,a,w=scoring(out,'MAIN')
    members=load(out/'CHECK.json')['blocks']
    ids=sorted(members);ns=sorted(obs);index={n:i for i,n in enumerate(ns)}
    ix=t.tensor([[index[n] for n in members[k]] for k in ids],device='cuda')
    assert ix.shape==(143,4) and ix.unique().numel()==572
    sides=['01','02','03','12','13','23']
    ends=t.tensor([[int(i) for i in s] for s in sides],device='cuda')
    A=t.eye(4,device='cuda',dtype=t.float64)[ends[:,1]]-t.eye(4,device='cuda',dtype=t.float64)[ends[:,0]]
    data=[];paired=[];keys=[]
    for block in ids:
        rows=[]
        for side in sides:
            key=block+':'+side;d=a['pairs'][key]
            assert d['arms']==[members[block][int(j)] for j in side]
            rows.append(d['values'])
            if side in ('01','23'):
                keys.append(key);paired.append(d['motion']['H'][1:3])
        data.append(rows)
    y=gpu(data);actual=gpu([a['arms'][n]['actual'][2] for n in ns])[ix]
    same(y[:,:,0],actual@A.T)
    assert y[:,:,0].abs().min().item()>1e-10
    centered=(A.T@y[:,:,:3])*.25
    same(A@centered,y[:,:,:3])
    order=actual.argsort(1)
    s=gpu([1.,-1.,-1.,1.])
    co=-s[order].cumsum(1)[:,:3]
    sigma=(co.amin(1)>=0).long()-(co.amax(1)<=0).long()
    orient=t.where(y[:,0,0]*y[:,-1,0]<0,y[:,-1,0].sign(),0.).long()
    I=y[:,4,:3]-y[:,1,:3]
    same(I,s@centered)
    sorted_scores=t.gather(centered,1,order[:,:,None].expand(-1,-1,3))
    same(I,(sorted_scores.diff(dim=1)*co[:,:,None]).sum(1))
    g=y[:,[0,5],5:11].reshape(143,2,3,2)
    inten=g[:,1]-g[:,0]
    hc=inten[:,1:]-inten[:,:1]
    non=y[:,[0,5],:3]-g.sum(3)
    other=(non[:,1]-non[:,0]).diff(dim=1)[:,0]
    error=t.cat([hc,other[:,None,None].expand(-1,2,1)],2)
    same(error.sum(2),I[:,1:]-I[:,:1])
    flip=(orient!=0).double().unsqueeze(1)*2e-10-orient[:,None]*I[:,1:]
    rank=(sigma!=0).double().unsqueeze(1)*1e-10*co.abs().sum(1,keepdim=True)-sigma[:,None]*I[:,1:]
    tests=t.stack([flip,rank],2)
    original=gpu([a['arms'][n]['motion']['H'][1:3] for n in ns])
    m=read9(w['arms'],ns);same(m[:,6],original[:,0])
    p=gpu([obs[n]['signal'][:5] for n in ns])
    ar=t.cat([m,p,original[:,1:]],1)
    arm_rows=dict(zip(ns,ar.tolist()))
    contrasts=(A[[0,5]]@ar[ix]).reshape(286,15)
    same(contrasts[:,:9],read9(w['pairs'],keys))
    same(contrasts[:,[6,14]],gpu(paired))
    cross=s@ar[ix]
    same(cross[:,:9],read9(w['inter'],ids))
    pairs={};blocks={}
    for key,v,row in zip(keys,contrasts.tolist(),y[:,[0,5]].reshape(286,-1).tolist()):
        item=a['pairs'][key];names=item['arms']
        pairs[key]=dict(arms=names,sat=any(obs[n]['sat'] for n in names),fold=item['fold'],
            motion=v,q=row[:3],progress=row[5:11])
    values=[x.tolist() for x in [order,co.long(),t.stack([orient,sigma],1),I,error,tests,cross]]
    for k,(o,c,sg,iv,e,z,u) in zip(ids,zip(*values)):
        blocks[k]=dict(arms=members[k],order=o,coeff=c,orientation=sg,interaction=iv,errors=e,deficit=z,motion=u)
    finish(out,'MAIN','CUDA_FACTORIAL_CERTIFICATES',device=t.cuda.get_device_name(),
           findings=dict(arms=arm_rows,pairs=pairs,blocks=blocks))
if __name__=='__main__':run()
