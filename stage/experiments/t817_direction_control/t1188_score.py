"""CUDA reconstruction, with batched minimum-prefix joins and contrast matrices."""
from t1188_io import *
import torch as t
import gzip
def gpu(v):return t.as_tensor(v,dtype=t.float64,device='cuda')
def table(x):
    def signed(q):return t.where(q.abs()<=1e-10,0.,q.sign())
    a,b=x.chunk(2,dim=-1);c=a-b
    def norms(arr):return t.stack((arr.abs().mean(0),arr.square().mean(0).sqrt()),1).tolist()
    old,new=norms(a),norms(c)
    d=signed(a.abs()-c.abs());good=signed(a)!=0
    y=t.stack([good.sum(0),(signed(b)!=0).sum(0),((signed(a)==signed(b)) & good).sum(0),
               (d>0).sum(0),(d<0).sum(0),(d==0).sum(0)],1).tolist()
    return dict(n=len(x),axes=[dict(base=old[i],new=new[i],eligible=row[0],movable=row[1],hit=row[2],changes=row[3:])
                for i,row in enumerate(y)])
def run():
    out=start('MAIN')
    pred,meta=inputs(out,'MAIN')
    old=load(OLD/'MAIN.json')['findings']
    names=sorted(meta[0]);index={n:i for i,n in enumerate(names)}
    logs=sorted((C/'physical').glob('slot*/T1097*-B*/ticks.jsonl.gz'),key=lambda f:f.parent.name)
    assert names==[f.parent.name for f in logs]==sorted(old['arms'])
    raw=np.zeros((572,201,7));lengths=[];lines=decoded=0
    for i,f in enumerate(logs):
        if i%64==0:health()
        n=f.parent.name
        with gzip.open(f,'rb') as fp:
            for j,line in enumerate(fp):
                if not 499<=j<700:continue
                x=json.loads(line);assert x['step']==j+1
                if j>=500:assert x['entered']==meta[j//100-5][n][1]
                raw[i,j-499]=x['qpos'][:7];decoded+=1
        lines+=j+1;lengths.append(j+1-600)
        assert lengths[-1]==old['arms'][n]['steps'] and old['arms'][n]['hist']==meta[0][n][0][0]
    assert lines==482808 and min(lengths)>0
    membership=dict(arms={n:[n] for n in names},pairs={k:z[0] for k,z in old['pairs'].items()})
    membership['inter']={k:sum((membership['pairs'][k+suffix] for suffix in (':01',':23')),[]) for k in old['inter']}
    records={};stats={}
    for h in (0,1):
        k=str(5+h);records[k]={};stats[k]={}
        q=gpu(raw[:,h*100:h*100+101])
        w,x,y,z=q[...,3:7].unbind(-1)
        a=t.atan2(2*(w*z+x*y),1-2*(y.square()+z.square()))
        c=a[:,0].cos();s=a[:,0].sin()
        basis=t.stack((c,-s,s,c),-1).reshape(-1,2,2)
        xy=(q[:,1:,:2]-q[:,:1,:2])@basis
        p=gpu(pred[h]);angle=a[:,1:]-a[:,:1]-p[:,:,2]
        target=t.cat([xy-p[:,:,:2],t.atan2(angle.sin(),angle.cos()).unsqueeze(-1),p[:,:,3:]],2)
        data=t.cat([t.zeros_like(target[:,:1]),target],1)
        length=(t.tensor(lengths,device='cuda')+(1-h)*100).clamp_max(100)
        if h:
            b=gpu([old['arms'][n]['motion'][1][0][8:11] for n in names])
            assert (b+data[t.arange(len(names),device='cuda'),length,:3]).abs().max().item()<=1e-9
        for kind,group in membership.items():
            keys=sorted(group)
            ix=t.tensor([[index[n] for n in group[key]] for key in keys],device='cuda')
            m=length[ix].min(1).values
            def at(z):
                v=data[ix,z[:,None]]
                if kind=='arms':return v[:,0]
                gaps=v[:,1::2]-v[:,::2]
                return gaps[:,0] if kind=='pairs' else gaps[:,1]-gaps[:,0]
            r,b=at(m),at(m-1)
            records[k][kind]={key:[dt,u,v] for key,dt,u,v in zip(keys,m.tolist(),r.tolist(),b.tolist(),strict=True)}
            stats[k][kind]=dict(end=table(r),prior=table(b),full=table(r[m==100]))
    finish(out,'MAIN','CUDA_SCORE',physics=0,policy_queries=0,device=t.cuda.get_device_name(),
           findings=dict(records=records,stats=stats,members=membership,lines=lines,decoded=decoded))
if __name__=='__main__':run()
