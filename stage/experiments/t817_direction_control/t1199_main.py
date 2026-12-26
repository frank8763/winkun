"""CUDA scoring. Segmented endpoint gathers and full group contrast matrices."""
from t1199_sources import *
import torch as t
def gpu(x):return t.as_tensor(x,dtype=t.float64,device='cuda')
def check(x):assert x.abs().amax().item()<=1e-9
def run():
    out=start('MAIN')
    f,z,blocks,h,q=evidence(out,'MAIN')
    ns=f['order'];idx=t.arange(572,device='cuda')
    nrows=[h['arms'][n] for n in ns]
    T=t.tensor([v['T'] for v in nrows],device='cuda')
    points=t.minimum(T[:,None]-1,t.arange(0,401,100,device='cuda')[None])
    count=points.diff(dim=1)
    bet=gpu(z)[idx[:,None],points,:8].reshape(572,5,4,2).diff(dim=1)
    bank=gpu([v['beats']+[[0.]*7]*(4-len(v['beats'])) for v in nrows])
    err=bank@gpu([[-1,0,0],[1,0,0],[0,0,-1],[0,0,1],[0,1,0],[0,0,0],[0,0,0]])
    check(err[:,:,0]-.54*err[:,:,1]-err[:,:,2])
    inc=bet@gpu([[1,0,1],[0,1,-.54]])
    possible=inc[:,:,:3,:]+(err-inc[:,:,2])[:,:,None,:]
    lower=possible.amin(2);upper=possible.amax(2)
    updated=err+inc[:,:,3]
    check(updated-possible.mean(2))
    V=t.stack((err,-inc[:,:,3],updated,lower,upper,t.maximum(lower,-upper).clamp_min(0)),3).tolist()
    count=count.tolist();rows={}
    for i,n in enumerate(ns):
        v=nrows[i];w=f['arms'][n];u=q['arms'][n]
        assert v['event']==u['event'] and v['T']==u['T'] and v['L']==w['L']
        assert w['before'][:2]==[u['forecast_event'],u['forecast_first']]
        beats=[dict(count=count[i][j],roll=a[5],pitch=a[6],D=V[i][j][0],yaw=V[i][j][1],slip=V[i][j][2])
             for j,a in enumerate(v['beats'])]
        rows[n]=dict(T=v['T'],event=u['event'],target=0 if u['event']=='none' else u['T'],
            fold=w['fold'],history=w['input'][0],before=w['before'],after=w['after'],beats=beats)
    keys=sorted(blocks);mp={n:i for i,n in enumerate(ns)}
    loc=t.tensor([[mp[n] for n in blocks[k]] for k in keys],device='cuda')
    obs=gpu([q['arms'][n]['truth']+f['arms'][n]['old']+f['arms'][n]['new'] for n in ns])
    mat=gpu([[-1,1,0,0],[-1,0,1,0],[-1,0,0,1],[0,-1,1,0],[0,-1,0,1],[0,0,-1,1],[1,-1,-1,1]])@obs[loc]
    output=[]
    for name,labels,values in [('pairs',[k+':'+x for k in keys for x in SIDES],mat[:,:6].reshape(-1,14)),('inter',keys,mat[:,6])]:
        truth=values[:,:4];G=truth.sum(1)
        check(truth-gpu([q[name][k]['truth'] for k in labels]))
        check(G-gpu([h[name][k][0] for k in labels]))
        check(values[:,4:]-gpu([f[name][k] for k in labels]))
        scores=values[:,4:].reshape(-1,2,5);check(scores[:,:,:4].sum(2)-scores[:,:,4])
        check(scores[:,0,4]-gpu([h[name][k][1] for k in labels]))
        post=scores[:,:,4]+truth[:,:1]-scores[:,:,0]
        output.append({k:dict(G=g,truth=v,old=r[0],new=r[1],post=p) for k,g,v,r,p in zip(labels,G.tolist(),truth.tolist(),scores.tolist(),post.tolist(),strict=True)})
    p=[n for n in ns if rows[n]['T']==400 and rows[n]['event']=='rear']
    n0=[n for n in ns if rows[n]['event']=='none']
    assert (len(p),len(n0))==(5,379)
    rank={}
    for i,field in enumerate(['last','minimum'],2):
        rank[field]={}
        for side in ['before','after']:
            diff=gpu([rows[n][side][i] for n in p])[:,None]-gpu([rows[n][side][i] for n in n0])[None]
            bad={p[a]+'|'+n0[b]:float(diff[a,b].item()) for a,b in (diff>=-1e-10).nonzero().tolist()}
            rank[field][side]=dict(bad=bad,ties=int((diff.abs()<=1e-10).sum().item()),total=diff.numel())
    done(out,'MAIN',rows,*output,rank)
if __name__=='__main__':run()
