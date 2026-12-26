"""Batched GPU projection using stored wheel axes and 3-D link generators."""
from t1168_io import *
from t1134_projection import geometry,synthetic
import gzip,numpy as np
P=R/'t1176_goal_frame'
class Device:
    def __init__(self):
        import torch
        self.t=torch
    def tensor(self,x):
        return self.t.as_tensor(np.asarray(x),device='cuda',dtype=self.t.float64)
def read_file(p):
    with gzip.open(p,'rt') as stream:
        suffix=[json.loads(z) for i,z in enumerate(stream) if i>=599]
    assert suffix[0]['step']==600 and suffix[-1]['step']==599+len(suffix)
    return np.array([d['qpos'] for d in suffix[:-1]]),suffix[-1]['contact']
def compute(dev,model,names,bank,sources,tracks,cards=None):
    out={}
    for k in range(0,len(names),48):
        health()
        subset=names[k:k+48]
        q=[bank[sources[n]] for n in subset]
        lens=np.array(list(map(len,q)))
        block=np.vstack(q)
        row=np.repeat(np.arange(len(q)),lens)
        step=np.arange(len(block))+1-np.repeat(np.cumsum(lens)-lens,lens)
        if cards is None:
            first=np.array([z[0] for z in q])
            w,a,b,c=first[:,3:7].T
            ang=np.arctan2(2*(w*c+a*b),1-2*(b*b+c*c))
            co=np.cos(ang);si=np.sin(ang)
            m=np.array([tracks[n][1][1] for n in subset])
            p=m[row,:2]+m[row,2:]*(.002*step[:,None])
            point=first[row,:2]+np.stack([p[:,0]*co[row]-p[:,1]*si[row],p[:,1]*co[row]+p[:,0]*si[row]],1)
        else:
            objects=[cards[n.split('-B')[0]] for n in subset]
            assert all(c['split']=='TRAIN' for c in objects)
            init=np.array([c['origin'][1] for c in objects])
            v=np.array([c['velocity'][1] for c in objects])
            point=init[row]+v[row]*(.002*(step[:,None]+600))
        g=geometry(dev,block,point,np.full(len(block),.22),model)[:,7:10]
        assert np.isfinite(g).all()
        out.update(zip(subset,np.split(g,np.cumsum(lens)[:-1]),strict=True))
    return out
def stats(d,flags=None):
    v=d.min(1);idx=np.flatnonzero(v<=0)
    val=[int(idx[0])+1 if len(idx) else 0,float(v.min()),float(v[-1]),[23,29,31][int(d[-1].argmin())]]
    if flags is not None:
        neg=v[:len(v)-int(flags)]
        val.extend([float(neg.min()),float(v[-2]),int((neg<=0).sum()),bool(v[-1]<=0)])
    return val
def run():
    out=start('MAIN');dev=Device()
    model=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    assert synthetic(dev,model)==4
    f=load(P/'CUDA_FORECAST.json')
    files={p.parent.name:p for p in (C/'physical').glob('slot*/T1097*-B*/ticks.jsonl.gz')}
    names=sorted(files,reverse=True)
    sources={n:f[n][0] for n in names}
    bank={};contacts={}
    for i,n in enumerate(names):
        if i%24==0:health()
        assert sources[n].split('-')[1]!=n.split('-')[1] and sources[n][-5:]==n[-5:]
        if n.split('-')[2]=='V0':
            bank[n],contacts[n]=read_file(files[n])
            assert len(bank[n])==300
    assert len(bank)==352 and set(sources.values())==bank.keys()
    d=compute(dev,model,names,bank,sources,f)
    pred={n:stats(d[n]) for n in names}
    dst=out/'CUDA_REAR.json';ctl.put(dst,pred);seal=sha(dst)
    cards=load(C/'REGISTRATION.json')['cards']
    labels=load(P/'MAIN.json')['findings']['events']
    for i,n in enumerate(names):
        if i%24==0:health()
        if n not in bank:bank[n],contacts[n]=read_file(files[n])
    own={n:n for n in names}
    y=compute(dev,model,names,bank,own,f)
    z=compute(dev,model,names,bank,own,f,cards)
    rows={}
    for n in names:
        num=len(bank[n])
        status={'real_circle_obs_1':'rear','real_circle_obs_0':'front'}[contacts[n][0]] if contacts[n] else 'none'
        assert labels[n][:2]==[num,status]
        rows[n]=[num,status,stats(d[n][:num],status=='rear'),stats(y[n],status=='rear'),stats(z[n],status=='rear')]
    observed=sum(len(u) for u in bank.values())
    assert sha(dst)==seal and observed==139608
    finish(out,'MAIN','CUDA_TILTED_REAR',forecast=seal,device=dev.t.cuda.get_device_name(),
           findings=dict(pred=pred,rows=rows,observed=observed,synthetic=4))
if __name__=='__main__':run()
