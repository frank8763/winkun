"""Post-seal CUDA recomputation of arm and pair attribution."""
from t1200_sources import *
import torch as t
def gpu(x):return t.as_tensor(x,dtype=t.float64,device='cuda')
def check(x):assert x.abs().amax().item()<=1e-9
def run():
    out=start('MAIN')
    f,raw,old,new,blocks,y=evidence(out,'MAIN')
    names=f['order'];labels=[y['arms'][n] for n in names]
    times=t.tensor([r['T'] for r in labels],device='cuda')
    at=gpu(old)[:,:,:,None].expand(-1,-1,-1,8).clone()
    at[:,:,:,7]=gpu(new);at[:,200:,:,1:7]=gpu(raw)[:,:,:,:6]
    lower=gpu(old)-1e-9;lower[:,200:]=gpu(raw)[:,:,:,6]
    idx=t.arange(N,device='cuda')
    targets=at[idx,times-1];bounds=lower[idx,times-1]
    assert (bounds<=targets.amin(2)).all()
    check(lower.amin(1)-gpu([f['arms'][n]['lower'] for n in names]))
    check(lower[:,-1]-gpu([f['arms'][n]['tail'] for n in names]))
    actual=-12.*gpu([r['target']>0 for r in labels])
    arms={}
    for n,a,v,b,c in zip(names,labels,targets.tolist(),bounds.tolist(),actual.tolist(),strict=True):
        x=f['arms'][n]
        assert x['history']==a['history'] and x['fold']==a['fold']
        assert (c==0. and a['event']=='none') or (c==-12. and a['event'] in ('front','rear') and a['T']==a['target'])
        assert x['event'][0]==a['before'][:2] and x['event'][7]==a['after'][:2]
        arms[n]=dict(x,T=a['T'],actual=a['event'],target=a['target'],at=v,bound=b,received_B=c)
    keys=sorted(blocks);mp={n:i for i,n in enumerate(names)}
    loc=t.tensor([[mp[n] for n in blocks[k]] for k in keys],device='cuda')
    basis=gpu([[-1,1,0,0],[-1,0,1,0],[-1,0,0,1],[0,-1,1,0],[0,-1,0,1],[0,0,-1,1],[1,-1,-1,1]])
    X=t.cat([gpu([arms[n]['values'] for n in names]).flatten(1),
             gpu([arms[n]['phi'] for n in names]).flatten(1),
             gpu([arms[n]['old']+arms[n]['new'] for n in names]),
             actual[:,None]],1)
    Y=t.einsum('oi,bif->bof',basis,X[loc])
    output=[]
    for name,ls,seg in [('pairs',[k+':'+s for k in keys for s in SIDES],Y[:,:6,:]),('inter',keys,Y[:,6:7,:])]:
        data=seg.reshape(-1,seg.shape[2])
        ref=[y[name][k] for k in ls]
        vals=data[:,:40].reshape(-1,5,8);phi=data[:,40:55].reshape(-1,5,3)
        q=data[:,55:65].reshape(-1,2,5);received=data[:,65]
        truth=gpu([r['truth'] for r in ref]);check(received-truth[:,3])
        check(truth.sum(1)-gpu([r['G'] for r in ref]))
        check(q-gpu([[r['old'],r['new']] for r in ref]))
        check(q[:,:,:4].sum(2)-q[:,:,4]);check(vals[:,4,[0,7]]-q[:,:,3])
        check(phi.sum(2)-vals[:,:,7]+vals[:,:,0])
        edges=t.tensor([[0,2,4,6],[0,1,4,5],[0,1,2,3]],device='cuda')
        bits=t.tensor([[1],[2],[4]],device='cuda')
        margins=vals[:,:,edges+bits]-vals[:,:,edges]
        check(margins@gpu([2,1,1,2])/6.-phi)
        lo,hi=margins.amin(3),margins.amax(3)
        d=q[:,1]-q[:,0];check(d[:,2])
        change=t.cat([d[:,:2],phi[:,4]],1);check(change.sum(1)-d[:,4])
        rows={}
        for k,r,(v,p,l,h,qs,c,b) in zip(ls,ref,zip(*(x.tolist() for x in [vals,phi,lo,hi,q,change,received])),strict=True):
            rows[k]=dict(values=v,phi=p,lo=l,hi=h,old=qs[0],new=qs[1],change=c,received_B=b,
                G=r['G'],truth=r['truth'],post=r['post'])
        output.append(rows)
    done(out,'MAIN',arms,*output)
if __name__=='__main__':run()
