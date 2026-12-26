"""CUDA batch geometry and endpoint differences, scored only after a forecast seal."""
from t1168_io import *
from t1098_data import readout
import gzip, numpy as np
from collections import defaultdict

def run():
    out=start('MAIN')
    import torch as t
    def tensor(x):return t.as_tensor(x,dtype=t.float64,device='cuda')
    paths=sorted((C/'physical').glob('slot*/T1097*-B*'),key=lambda q:q.name)
    names=[q.name for q in paths]
    tab=load(C/'REGISTRATION.json')['table']
    groups=defaultdict(list)
    feats=[]; goals=[]; commands={}; library=defaultdict(list); data={}
    for i,q in enumerate(paths):
        if i%24==0:health()
        n=q.name
        base,code=n.rsplit('-B',1)
        slot=tab[str(int(code)-1000)]
        groups[base+':'+str(slot['t'])].append((int(code),i))
        with (q/'decisions.jsonl').open() as file:records=[json.loads(file.readline()) for _ in range(6)]
        history=[r['frame']['packet'] for r in records]
        assert records[-1]['frame']['step']==500 and records[-1]['command']['a']==slot['a']
        commands[n]=slot['a']
        assert max(map(abs,history[-1][51:53]))<2 and history[-1][48]<2
        goals.append(history[-1][51:53])
        feats.append(readout(history))
        if base[-2:]=='V0':
            library[code].append(n)
            with gzip.open(q/'ticks.jsonl.gz','rt') as stream:
                part=[json.loads(line)['qpos'][:7] for j,line in enumerate(stream,1) if j>=500]
            assert len(part)==401
            data[n]=part
    assert len(data)==352 and len(library)==176 and len(names)==572
    sources=[]
    for n in names:
        pair=library[n.rsplit('-B',1)[1]]
        assert len(pair)==2
        src,=[x for x in pair if x.split('-')[1]!=n.split('-')[1]]
        assert commands[src]==commands[n]
        sources.append(src)
    health()
    f=tensor(feats)[:,4:16].reshape(-1,2,6)
    h=(t.arange(400,dtype=t.float64,device='cuda')+1)*.002
    x=(f[:,:,0,None]+f[:,:,2,None]*h).abs()
    y=f[:,:,1,None]-f[:,:,3,None]*h
    def pos(a):return a.clamp_min(0).square()
    s=t.minimum(pos(x-.43)+pos(y-.27),pos((x-.30).abs()-.12)+pos(y-.305))
    end=t.where(s.amin(1)<=.22**2,t.arange(1,401,device='cuda'),400).amin(1)
    r=tensor(np.array([data[k] for k in sources]))
    w,a,b,c=r[:,0,3:].T
    angle=t.atan2(2*(w*c+a*b),1-2*(b*b+c*c))
    rot=t.stack((angle.cos(),-angle.sin(),angle.sin(),angle.cos()),1).reshape(-1,2,2)
    xy=r[:,:,:2]
    bound=t.linalg.vector_norm(xy.diff(dim=1),dim=2).max().item()
    assert bound<.02
    delta=t.bmm(xy-xy[:,:1],rot)
    gd=tensor(goals)[:,None,:]*10
    distances=t.linalg.vector_norm(gd-delta,dim=2)
    amount=(distances[:,:1]-distances)*80
    ix=t.arange(572,device='cuda')
    prog=amount[ix,end]
    hold=amount[ix,end.clamp_max(100)]
    pred={n:[u,j,p,a] for n,u,j,p,a in zip(names,sources,end.tolist(),prog.tolist(),hold.tolist(),strict=True)}
    sealed=out/'CUDA_FORECAST.json'
    ctl.put(sealed,dict(pred=pred,bound=bound))
    seal=sha(sealed)
    health()
    ev=load(R/'t1170_steer_boundary/MAIN.json')['findings']
    old=load(R/'t1169_frozen_transfer/MAIN.json')['findings']['pairs']
    arms=[ev['arms'][n] for n in names]
    assert all(a[0]==commands[n] for n,a in zip(names,arms))
    z=tensor([a[7] for a in arms])
    val=t.stack([tensor([a[5] for a in arms]),z.sum(1),z[:,1:].sum(1)+prog,
                 tensor([a[6][0] for a in arms]),z[:,0],prog],1)
    joins={}
    for k,v in groups.items():
        rows=[j for _,j in sorted(v)]
        assert len(rows)==4 and len(set(pred[names[j]][1] for j in rows))==1
        for code in ('01','02','03','12','13','23'):
            joins[k+':'+code]=[rows[int(index)] for index in code]
    left,right=zip(*joins.values())
    left=list(left);right=list(right)
    diff=val[right]-val[left]
    dec=(diff.sign()*(diff.abs()>1e-10)).long()
    early=hold[right]-hold[left]
    pairs={}
    for k,(i,j),v,signs,first in zip(joins,joins.values(),diff.tolist(),dec.tolist(),early.tolist(),strict=True):
        assert signs[:2]==old[k]
        piece=[]
        if k.endswith(('01','23')):
            block=ev['pairs'][k]
            assert block[0]==[names[i],names[j]]
            part=block[2][0][0]
            piece=[part,first,v[3]-part,v[5]-first]
        pairs[k]=[[names[i],names[j]],[arms[i][4],arms[j][4]],signs,v,piece]
    assert len(pairs)==858 and sha(sealed)==seal
    finish(out,'MAIN','CUDA_PAIRED_TRANSFER',forecast=seal,device=t.cuda.get_device_name(),
           findings=dict(pred=pred,bound=bound,pairs=pairs))
if __name__=='__main__':run()
