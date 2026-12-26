"""Main scoring route. CUDA indexed differences and terminal masks, scalar keys reconstructed."""
from t1192s_io import *
import torch as t,gzip
def gpu(x):return t.as_tensor(x,device='cuda',dtype=t.float64)
def summarize(q,T):
    prefix=t.nn.functional.pad(q.cumsum(1),(0,0,1,0))
    a=t.tensor([0,100,200,300,200,100],device='cuda')
    b=t.tensor([100,200,300,400,400,400],device='cuda')
    end=t.minimum(T[:,None],b)
    count=(end-a).clamp_min(0)
    val=prefix[t.arange(T.numel(),device='cuda')[:,None],end]-prefix[:,a]
    x=t.cat([val,(val[:,:,0]-val[:,:,1]).unsqueeze(-1)],2)
    return [{name:([m]+v if m else None) for name,m,v in zip(['H','E','M','N','late','C'],steps,line)}
            for steps,line in zip(count.tolist(),x.tolist())]
def main():
    out=start('MAIN')
    ns,data,z,score,files=scoring(out,'MAIN')
    lengths=[];N=len(ns);pos=np.empty((N,401,7));labels=np.zeros((N,400,2))
    for i,n in enumerate(ns):
        if i%48==0:health()
        with gzip.open(files[n],'rt') as f:
            rows=[json.loads(line) for j,line in enumerate(f) if j>=499]
        h=len(rows)-1
        assert 100<h<=400 and score['rows'][n][0]==500+h
        assert [v['step'] for v in rows]==list(range(500,501+h))
        assert rows[-1]['status']!='running' and all(v['status']=='running' for v in rows[:-1])
        lengths.append(h)
        pos[i,:h+1]=[v['qpos'][:7] for v in rows];pos[i,h+1:]=pos[i,h]
        labels[i,:h]=[[v['terms'][0],v['reward']] for v in rows[1:]]
    T=t.tensor(lengths,device='cuda')
    q=gpu(pos);w,x,y,zq=q[:,:-1,3:7].unbind(2)
    direction=t.stack([1-2*(y*y+zq*zq),2*(w*zq+x*y)],dim=2)
    dx=(q[:,:,:2].diff(dim=1)*direction).sum(-1)/direction.norm(dim=2)
    move=gpu(z).clone();move[:,:,0]-=dx
    l=gpu(labels)
    real=t.stack((l[:,:100,0].sum(1),l[:,100:,0].sum(1),l[:,:,1].sum(1)),1)
    arms={n:dict(T=h,L=data[n]['stop'],fold=data[n]['fold'],actual=ar,motion=mo)
          for n,h,ar,mo in zip(ns,lengths,real.tolist(),summarize(move,T))}
    keys=sorted(score['pairs']);index={n:i for i,n in enumerate(ns)}
    columns=[]
    for k in keys:
        block,tile,side=k.split(':');xx,yy=divmod(int(tile),11)
        names=[block+'-B'+str(1000+44*xx+2*yy+22*(int(s)//2)+int(s)%2) for s in side]
        assert names==score['pairs'][k][0]
        assert len({data[n]['input'][0] for n in names})==len({data[n]['fold'] for n in names})==1
        columns.append([index[n] for n in names])
    lo,hi=t.tensor(columns,device='cuda').unbind(1)
    def diff(x):return x[hi]-x[lo]
    def field(key):return gpu([data[n][key] for n in ns])
    H,C,y=diff(real).unbind(1)
    raw=gpu([score['pairs'][k][1] for k in keys])
    Q=raw[:,7];ten=raw[:,8]
    old=diff(field('old'));new=diff(field('new'))
    d=diff(field('delta'))[:,2]
    compare=t.stack([y,H+C,old[:,2],new[:,2]-old[:,2]],1)
    assert (compare-t.stack([raw[:,0],raw[:,3],raw[:,6],d],1)).abs().max().item()<1e-9
    c=diff(field('coef'));err=field('penalty')
    lower=c.amin(2).sum(1)-err[hi]-1e-9;upper=c.amax(2).sum(1)+err[lo]+1e-9
    assert ((lower<=d)&(d<=upper)&(y.abs()>1e-10)).all().item()
    ss=y.sign();base_margin=ss*Q;post=ss*(Q+d)
    minimum=base_margin+t.where(ss>0,lower,-upper);maximum=base_margin+t.where(ss>0,upper,-lower)
    mat=t.stack([y,Q,Q+d,ten,ten+d,H,C,old[:,0],old[:,1],new[:,0],new[:,1],d,lower,upper,base_margin,post,minimum,maximum],1)
    sel=[i for i,k in enumerate(keys) if k.endswith(('01','23'))]
    assert len(sel)==286
    vals=summarize(move[hi[sel]]-move[lo[sel]],t.minimum(T[hi[sel]],T[lo[sel]]))
    portions=dict(zip(sel,vals))
    pairs={k:dict(arms=score['pairs'][k][0],fold=data[ns[columns[i][0]]]['fold'],motion=portions.get(i),values=row)
           for i,(k,row) in enumerate(zip(keys,mat.tolist()))}
    assert sum(lengths)==196808 and len(keys)==858
    finish(out,'MAIN','CUDA_PREFIX_RECONSTRUCTION',forecast=sha(out/'MAIN5.json'),device=t.cuda.get_device_name(),
       findings=dict(arms=arms,pairs=pairs,log_rows=sum(lengths)+500*N,decoded=sum(lengths)+N))
if __name__=='__main__':main()
