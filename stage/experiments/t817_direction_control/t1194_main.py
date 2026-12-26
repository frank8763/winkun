"""CUDA double. Binary step masks, signed endpoint masks and a direct four-arm incidence matrix."""
from t1194_sources import *
import gzip,torch as t
def gpu(x):return t.as_tensor(x,device='cuda',dtype=t.float64)
def check(x,y):assert x.shape==y.shape and (x-y).abs().max().item()<=1e-9,(x.shape,y.shape)
def unpack(M):
    err=M[:,1:]-M[:,:1]
    check(M[:,:,2:10].sum(2),M[:,:,13:].sum(2))
    check(err[:,:,2:10].sum(2),err[:,:,13:].sum(2))
    return [dict(rows=r,errors=e,q=q) for r,e,q in zip(M.tolist(),err.tolist(),M[:,:,:13].sum(2).tolist(),strict=True)]
def run():
    out=start('MAIN')
    data,pred,files,blocks,old,score,cross,prior=labels(out,'MAIN')
    names=sorted(data);ix={n:i for i,n in enumerate(names)};keys=sorted(blocks)
    loc=t.tensor([[ix[n] for n in blocks[k]] for k in keys],device='cuda')
    assert loc.shape==(143,4) and loc.unique().numel()==572
    a=np.zeros((572,400,10));ends=[];events=[];lines=0
    for i,n in enumerate(names):
        if i%48==0:health()
        with gzip.open(files[n],'rt') as fp:
            for j in range(500):next(fp)
            seq=list(map(json.loads,fp))
        b=len(seq);lines+=500+b;ends.append(b)
        assert 100<b<=400 and [v['step'] for v in seq]==list(range(501,501+b))
        assert max(abs(v['time']*500-v['step']) for v in seq)<1e-8
        assert all(v['status']=='running' and not v['contact'] for v in seq[:-1])
        z=seq[-1];assert z['status']!='running'
        assert [z['status'],z['contact'],500+b,b]==old['arms'][n][1:5]
        ev={'real_circle_obs_0':'front','real_circle_obs_1':'rear'}[z['contact'][0]] if z['contact'] else 'none'
        assert ev==cross['arms'][n]['event']
        events.append(ev)
        a[i,:b]=[v['terms'] for v in seq]
        assert np.max(np.abs(a[i,:b].sum(1)-np.array([v['reward'] for v in seq])))<1e-10
        assert not np.any(a[i,:b-1,5]) and a[i,b-1,5]==(-12. if z['contact'] else 0.)
    assert lines==482808 and sum(ends)==196808
    health()
    T=t.tensor(ends,device='cuda')
    L=t.tensor([data[n]['stop'] for n in names],device='cuda')
    check(t.stack((T,L),1).double()-100,gpu([cross['arms'][n]['steps'][:2] for n in names]))
    U=t.minimum(T,L)
    M=t.empty_like(U);M[loc]=U[loc].amin(1,keepdim=True).expand(-1,4)
    J=t.arange(400,device='cuda')[None,:]
    prefix=(J<M[:,None]).reshape(572,8,50)
    coverage=prefix.sum(2)
    assert (coverage.sum(1)==M).all().item()
    raw=gpu(a);ten=raw.sum(1)
    check(ten,gpu([old['arms'][n][6] for n in names]))
    check(ten.sum(1),gpu([old['arms'][n][5] for n in names]))
    paths=t.cat((raw[:,:,:1],gpu(pred)),2).transpose(1,2)
    head=(paths.reshape(572,3,8,50)*prefix[:,None]).sum(3)
    extra=(paths*((J>=M[:,None])&(J<U[:,None]))[:,None]).sum(2)
    end=t.stack([T,L,L],1)
    mask=J[:,None,:]<end[:,:,None]
    unmatched=(paths*(mask&(J>=U[:,None])[:,None])).sum(2)
    K=(paths*((J>=100)&(J<T[:,None]))[:,None]).sum(2)
    D=(paths*(mask.double()-(J<T[:,None])[:,None].double())).sum(2)
    archived=gpu([old['arms'][n][7][1:4] for n in names])
    truth=t.stack((ten[:,1],ten.sum(1)-ten[:,[0,1,5]].sum(1),ten[:,5]),1)
    non=t.stack((truth,archived,archived),1)
    mat=t.cat([head,extra[:,:,None],unmatched[:,:,None],non,K[:,:,None],D[:,:,None]],2)
    check(mat[:,:,:10].sum(2),(paths*mask).sum(2))
    check(t.stack([head[:,1,:2].sum(1),head[:,0,:2].sum(1),K[:,0],K[:,1],K[:,1]+D[:,1],D[:,1],ten[:,5]],1),
          gpu([cross['arms'][n]['totals'][:7] for n in names]))
    clocks=t.stack((T,L,U,M,U-M,T-U,L-U),1)
    arms=dict(zip(names,unpack(mat),strict=True))
    for n,c,l,ev,v in zip(names,clocks.tolist(),coverage.tolist(),events,ten.tolist(),strict=True):
        arms[n].update(clock=c,coverage=l,event=ev,ten=v,fold=data[n]['fold'])
    A=gpu([[-1,1,0,0],[0,0,-1,1],[1,-1,-1,1]])
    contrast=(A@mat[loc].reshape(143,4,45)).reshape(143,3,3,15)
    paired=contrast[:,:2].reshape(286,3,15)
    inter=contrast[:,2]
    check(inter,contrast[:,1]-contrast[:,0])
    ids=[k+s for k in keys for s in (':01',':23')]
    for k in ids:
        assert score['pairs'][k][0]==prior['pairs'][k]['arms']==[blocks[k.rsplit(':',1)[0]][int(i)] for i in k[-2:]]
    check((A[:2]@ten[loc]).reshape(286,10),gpu([score['pairs'][k][4] for k in ids]))
    q=paired[:,:,:13].sum(2)
    check(q[:,:2],gpu([[score['pairs'][k][1][i] for i in (0,7)] for k in ids]))
    check(q,gpu([prior['pairs'][k]['q'] for k in ids]))
    check(t.stack([paired[:,:,:2].sum(2),paired[:,:,2:10].sum(2)],2).reshape(286,6),
          gpu([prior['pairs'][k]['progress'] for k in ids]))
    check(paired[:,1,13:]-paired[:,0,13:],gpu([cross['pairs'][k]['values'][5:7] for k in ids]))
    check(inter[:,1,13:]-inter[:,0,13:],gpu([cross['inter'][k][5:7] for k in keys]))
    check(inter[:,:,:13].sum(2),gpu([prior['blocks'][k]['interaction'] for k in keys]))
    err=inter[:,1:]-inter[:,:1]
    check(t.stack([err[:,:,:2].sum(2),err[:,:,2:10].sum(2),err[:,:,10:13].sum(2)],2),
          gpu([prior['blocks'][k]['errors'] for k in keys]))
    pairs=dict(zip(ids,unpack(paired),strict=True));group=dict(zip(keys,unpack(inter),strict=True))
    target=q[:,0].reshape(143,2)
    direct=t.where(target[:,0]*target[:,1]<0,target[:,1].sign(),0.).long()
    for k,m,sg in zip(keys,M[loc[:,0]].tolist(),direct.tolist(),strict=True):
        assert blocks[k]==prior['blocks'][k]['arms'] and sg==prior['blocks'][k]['orientation'][0]
        group[k].update(arms=blocks[k],m=m,orientation=sg)
    finish(out,'MAIN','CUDA_COMMON_CLOCK',device=t.cuda.get_device_name(),
           findings=dict(arms=arms,pairs=pairs,blocks=group,log_rows=lines,decoded=sum(ends)))
if __name__=='__main__':run()
