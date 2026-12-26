"""Main post-seal scoring. Project all ten environment terms and score all contrasts on CUDA."""
from t1196_sources import *
import torch as t
def gpu(x):return t.as_tensor(x,dtype=t.float64,device='cuda')
def check(a,b):
    assert a.shape==b.shape and (a-b).abs().max().item()<=1e-9,(a.shape,b.shape)
def unpack(keys,M,prior):
    ten=M[:,:10];terms=M[:,10:16];scores=M[:,16:20];pred=M[:,20:]
    actual=ten[:,[2,3,4,6,7,8,9]]
    error=pred-actual
    truth=t.stack((ten[:,0],ten[:,1],actual.sum(1),ten[:,5]),1)
    check(truth,gpu([prior[k]['truth'] for k in keys]))
    check(ten.sum(1),gpu([prior[k]['G'] for k in keys]))
    check(terms[:,[0,1,2,4]],gpu([prior[k]['terms'] for k in keys])[:,[0,2,3,5]])
    check(terms[:,3],pred.sum(1))
    check(scores[:,0],gpu([prior[k]['q'][3] for k in keys]))
    post=scores+(truth[:,:1]-terms[:,:1])
    check(post[:,0],gpu([prior[k]['exactP'][3] for k in keys]))
    check(post[:,3]-truth.sum(1),error.sum(1)+terms[:,1]-ten[:,1]+terms[:,5]-ten[:,5])
    raw=[z.tolist() for z in (truth,truth.sum(1),terms,scores,post,actual,pred,error)]
    return {k:dict(truth=u,G=g,terms=p,q=q,exactP=qp,actual=a,pred=r,errors=e)
             for k,u,g,p,q,qp,a,r,e in zip(keys,*raw,strict=True)}
def run():
    out=start('MAIN')
    f,blocks,c,prev=labels(out,'MAIN')
    ns=sorted(f['arms']);ids={n:i for i,n in enumerate(ns)};ks=sorted(blocks)
    ix=t.tensor([[ids[n] for n in blocks[k]] for k in ks],device='cuda')
    def data(n):
        v=f['arms'][n]
        return c['arms'][n]['ten']+v['terms']+v['scores']+v['parts']
    full=gpu([data(n) for n in ns])
    arms=unpack(ns,full,prev['arms'])
    for n in ns:
        z=c['arms'][n];v=f['arms'][n];T,L=z['clock'][:2]
        assert T==prev['arms'][n]['T'] and L==v['L']
        assert z['ten'][5]==(-12. if z['event']!='none' else 0.)
        assert T==400 or z['event']!='none'
        front,rear=[x if x>0 else 401 for x in v['first']]
        m=min(front,rear)
        event='none' if m>400 else ('both' if front==rear else 'front' if front<rear else 'rear')
        assert event==v['event'] and (m if m<=400 else 0)==v['step']
        arms[n].update(T=T,L=L,event=z['event'],actual_first=T if z['event']!='none' else 0,
               forecast_first=v['step'],forecast_event=event,observable=event if m<=T else 'none',fold=v['fold'])
    J=gpu([[-1,1,0,0],[-1,0,1,0],[-1,0,0,1],[0,-1,1,0],[0,-1,0,1],[0,0,-1,1],[1,-1,-1,1]])
    v=J@full[ix]
    keys=[k+':'+s for k in ks for s in SIDES]
    pairs=v[:,:6].reshape(-1,27);group=v[:,6]
    check(pairs[:,10:],gpu([f['pairs'][k] for k in keys]))
    check(group[:,10:],gpu([f['inter'][k] for k in ks]))
    finish(out,'MAIN','CUDA_SEVEN_TERMS_AUDIT',device=t.cuda.get_device_name(),gate=sha(out/'CHECK.json'),
           findings=dict(arms=arms,pairs=unpack(keys,pairs,prev['pairs']),inter=unpack(ks,group,prev['inter'])))
if __name__=='__main__':run()
