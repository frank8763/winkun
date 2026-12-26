"""Independent vector route, no access to the CPU route's numeric outputs."""
from t1207_six import *
import torch as t
import re
def dev(x):return t.as_tensor(x,dtype=t.float64,device='cuda')
def signed(x):return t.where(x.abs()<=EPS,0.,x.sign()).to(t.long)
def forecast(fold):
    data,scale,weights=inputs('MAIN')
    x=dev(data)
    physical=x*dev(SCALE)
    extrap=t.einsum('ijk,j->ik',x[:,:5],dev([-4,-1,2,5,8]))/10
    e=t.einsum('ijk,j->ik',x,dev([4,1,-2,-5,-8,10]))*dev(SCALE)/10
    stat=dev(scale)[t.as_tensor(fold,device='cuda')]
    mean,sd=stat.unbind(1)
    actual=((x[:,-1]-mean)/sd).clamp(-6.,6.)
    ref=((extrap-mean)/sd).clamp(-6.,6.)
    terms=dev(weights)[t.as_tensor(fold,device='cuda')]*(actual-ref)[:,None,:]
    s=terms.sum(-1)
    vote=signed(s)
    old=dev(magnitude_reference('MAIN'))
    d=dict(observed=physical,step=(x[:,5]-x[:,4])*dev(SCALE),innovation=e,
           contributions=terms,score=s,vote=vote.to(t.int8),old=old,probe=old.abs()*vote,
           saturation=x.abs().eq(dev(LIMIT)).to(t.uint8))
    return {k:a.cpu().numpy() for k,a in d.items()}
def targets(keys,src):
    quat=np.zeros((572,300,4));quat[:,:,0]=1.
    counts=np.empty(572,dtype=np.int64)
    for i,k in enumerate(keys):
        if i%90==0:health()
        prev=None
        with gzip.open((ROOT/src['files']['grid'][k]).parent/'ticks.jsonl.gz') as f:
            for step,row in enumerate(f,1):
                if step<600:continue
                assert int(re.search(rb'"step":(\d+)',row)[1])==step
                assert abs(float(re.search(rb'"time":([-+0-9.eE]+)',row)[1])-step/500)<1e-10
                if prev is not None:
                    a=prev.partition(b'"qpos":[')[2].partition(b']')[0]
                    quat[i,step-601]=np.fromstring(a,sep=',',count=7)[3:7]
                prev=row
        counts[i]=step-600
    def angles(a):
        w,x,y,z=dev(a).unbind(2)
        X=1-2*(y**2+z**2);Y=2*(x*y+w*z)
        return t.atan2(Y*X[:,:1]-X*Y[:,:1],X*X[:,:1]+Y*Y[:,:1])
    assert int((counts+600).sum())==482808 and int((counts==300).sum())==384
    return (1000*(angles(quat)-angles(array(G/'MAIN6.npy')[:,:300,3:7]))).cpu().numpy(),counts

def ambiguity(v,tgt):
    unique,rev=np.unique(v,axis=0,return_inverse=True)
    table=np.zeros((len(unique),3),dtype='int64')
    np.add.at(table,(rev.reshape(-1),tgt+1),1)
    conflict=(table>0).sum(1)>1
    return [len(table),int(conflict.sum()),int(table[conflict].sum()),int(len(v)-table.max(1).sum())]
def audit(src):
    keys,fold,v,lf,r=scoreset('MAIN',src)
    u,lg=targets(keys[1],src)
    y=np.concatenate([r,u])
    L=np.concatenate([lf,lg]).astype('int64')
    assert int(np.sum(lf==300))==349 and L.min()>0 and L.max()<=300
    names=keys[0]+keys[1]
    Y=dev(y);old=dev(v['old']);new=dev(v['probe'])
    T=signed(Y);P=signed(old);Q=signed(new);V=dev(v['vote']).long()
    I=signed(dev(v['innovation']))
    j=t.arange(1,301,device='cuda')[None,:]
    i=t.arange(1220,device='cuda')
    last=t.as_tensor(L,device='cuda')[:,None]
    valid=j<=last
    err=t.stack([Y,Y-old,Y-new],dim=2)
    def count(m):
        t0=T[m]
        def matrix(pred):
            return t.stack([((t0==a)[:,None]&(pred[m][:,None]==dev([-1,0,1])[None,:])).sum(0)
                            for a in [-1,0,1]]).tolist()
        h=P[m]==t0;z=Q[m]==t0
        errors=err[m]
        return dict(n=int(m.sum()),arms=int(m.any(1).sum()),old=matrix(P),probe=matrix(Q),vote=matrix(V),
            transitions=[int((~h&~z).sum()),int((~h&z).sum()),int((h&~z).sum()),int((h&z).sum())],
            raw_correct=(I[m.nonzero()[:,0]]==t0[:,None]).sum(0).tolist(),
            errors=t.stack((errors.abs().mean(0),errors.square().mean(0).sqrt()),1).tolist())
    masked=err.masked_fill(~valid[:,:,None],0)
    et=t.stack((masked.abs().sum(1)/last,(masked.square().sum(1)/last).sqrt()),2)
    costs=et.tolist()
    loss=((P==T)&(Q!=T)&valid).cpu().numpy()
    endpoint=t.stack((Y,old,new),2)[i,last[:,0]-1]
    end=endpoint.tolist()
    sign=signed(endpoint).tolist()
    per={n:dict(length=int(L[k]),errors=costs[k],end=end[k],signs=sign[k],
                lost_steps=(np.where(loss[k])[0]+1).tolist()) for k,n in enumerate(names)}
    focus={}
    for n in CASES:
        k=names.index(n);m=int(L[k]-1)
        focus[n]=dict(frame6=v['observed'][k,-1].tolist(),step=v['step'][k].tolist(),
            innovation=v['innovation'][k].tolist(),terms=v['contributions'][k,m].tolist(),target=end[k][0],
            old=end[k][1],probe=end[k][2],vote=int(V[k,m]),target_sign=sign[k][0],
            probe_sign=sign[k][2],score=float(v['score'][k,m]))
    groups={};conflicts={};by={}
    cuts=dict(prefix=valid,endpoint=j==last,terminal=(j==300)&valid)
    for a,b in [(1,100),(101,200),(201,300)]:cuts[f'steps_{a}_{b}']=(j>=a)&(j<=b)&valid
    for f in range(5):cuts['fold_'+str(f)]=(dev(fold)[:,None]==f)&valid
    for tag,keep in [('original',i<648),('grid',i>=648),('all',i>=0)]:
        health()
        groups[tag]={name:count(mask&keep[:,None]) for name,mask in cuts.items()}
        by[tag]={}
        for b,base in enumerate(['base','old']):
            dif=signed(et[keep,2,:]-et[keep,b,:])
            for c,metric in enumerate(['mae','rmse']):
                by[tag][metric+'_'+base]=[int((dif[:,c]==k).sum()) for k in (-1,0,1)]
        conflicts[tag]={}
        for s in ('endpoint','terminal'):
            chosen=cuts[s]&keep[:,None]
            ids=chosen.nonzero()[:,0].cpu().numpy()
            truth=T[chosen].cpu().numpy()
            conflicts[tag][s]={}
            for key in ('step','innovation'):
                f=v[key][ids]
                conflicts[tag][s][key]=[ambiguity(f,truth),ambiguity(signed(dev(f)).cpu().numpy(),truth)]
    order={}
    for size in (3,4):
        order[str(size)]={}
        for key in ('frame6','step','innovation'):
            vec=dev([focus[n][key] for n in CASES[:size]])
            gaps=(vec[:2,None,:]-vec[None,2:,:]).reshape(-1,5)
            order[str(size)][key]=[gaps.amin(0).tolist(),(-gaps).amin(0).tolist()]
    ref=check_reference('MAIN',y,L,keys,groups)
    return dict(groups=groups,by_arm=by,focus=focus,conflicts=conflicts,order=order,per_arm=per),ref
