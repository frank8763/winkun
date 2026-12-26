"""Batch CUDA channel accounting and classification head audit, using the registered split only."""
from t1168_io import *
import numpy as np, gzip
from collections import defaultdict
import t1099_value_r2 as q
from t1098_fit import riskbasis

def run():
    out=start('MAIN')
    import torch as t
    def device(x):return t.as_tensor(x,device='cuda',dtype=t.float64)
    f=load(R/'t1168_real_support/TRAIN.json')['findings']
    s=load(R/'t1169_frozen_transfer/MAIN.json')['findings']
    m=load(R/'t1099_value_r2/model4.json')
    model=load(R/'t1098_readout/risk/MODEL.json')
    tab=load(C/'REGISTRATION.json')['table']
    paths=sorted((C/'physical').glob('slot*/*/ticks.jsonl.gz'))
    names=[x.parent.name for x in paths]
    def inputs(k):
        return dict(feature=s['pred'][k][0],action_normalized=f['rows'][k][1])
    feat,x,b=q.make([inputs(n+':5') for n in names])
    health()
    eff=((device(x)-device(m['center']))@device(m['beta']))[:,1:]
    raw=device(q.gap(feat,.8))*1000
    adj=raw+device(b)@device(m['corr']).T
    prob=lambda mm:t.sigmoid((-mm.min(1).values*5).clamp(-60,60))
    channels=t.cat((eff,(-12*(prob(adj)-prob(raw)))[:,None]),1)
    six=[n for n in names if n+':6' in f['rows']]
    xx=device(riskbasis([inputs(n+':6') for n in six]))
    w=((xx-device(model['m']))/device(model['s'])).clamp(-6,6)
    o=t.tanh(w@device(model['w0']).T+device(model['b0']))@device(model['w1']).T+device(model['b1'])
    g=xx[:,:2]*1000
    mu=g+50*o[:,:2]
    sd=1+50*t.nn.functional.softplus(o[:,2:4],threshold=80)
    res=o[:,5:7]-o[:,4:5]
    odds=res-g/10
    probs=t.softmax(t.cat((t.zeros_like(res[:,:1]),odds),1),1)
    log=t.logsumexp(odds,1)
    packed=dict(zip(six,zip(g.tolist(),mu.tolist(),sd.tolist(),(mu-sd*2.161338027648744).tolist(),
                      odds.tolist(),res.tolist(),log.tolist(),probs.tolist())))
    data=np.zeros((572,400,10))
    lengths=[]; windows={}; totals={}; starts={}; groups=defaultdict(list)
    for i,path in enumerate(paths):
        if i%16==0:health()
        n=names[i]; base,code=n.split('-B')
        slot=tab[str(int(code)-1000)]
        groups[base+':'+str(slot['t'])].append((int(code),i))
        ref=f['rows'][n+':5']
        with gzip.open(path,'rt') as fp:tt=list(map(json.loads,fp))
        z=tt[-1]
        assert len(tt)==ref[7] and z['status']==ref[6] and all(x['status']=='running' and not x['contact'] for x in tt[:-1])
        assert all(w['step']==j and abs(j*.002-w['time'])<1e-10 for j,w in enumerate(tt,1))
        assert max(abs(sum(w['terms'])-w['reward']) for w in tt)<1e-10
        prefix=[(w['qpos'],w['entered'],w['reward']) for w in tt[:500]]
        assert starts.setdefault(base,prefix)==prefix
        length=len(tt)-500
        data[i,:length]=[w['terms'] for w in tt[500:]]
        lengths.append(length)
        totals[n]=[ref[1],ref[6],z['contact'],len(tt),length,ref[5]]
        if length>100:
            key=n+':6'; r=f['rows'][key]
            ev={'collision':{'real_circle_obs_0':'front','real_circle_obs_1':'rear'}[z['contact'][0]] if z['contact'] else None,
                'timeout':'none'}[z['status']]
            assert ev==r[3] and r[2]==length-100
            geo,means,scales,lower,logs,off,total,p=packed[n]
            kind=0 if p[0]>.5 else 1 if p[1]>=p[2] else 2
            assert kind==s['pred'][key][5] and max(abs(a-b) for a,b in zip(p,s['pred'][key][3]))<=1e-9
            v=[length-100,ev,kind,p,means[1],min(w['gap'][1] for w in tt[600:])*1000]
            if len(tt)==900 and ev=='rear':
                assert z['flags']==[True,False,False,False] and tt[898]['status']=='running'
                v+=[geo,means,scales,lower,logs,off,total,p[0]-.5,
                    [v*1000 for v in tt[898]['gap']],[v*1000 for v in z['gap']],
                    [v*1000 for v in z['surface'][:2]],z['contact'],z['status']]
            windows[n]=v
    health()
    raw=device(data)
    for n,items,parts in zip(names,raw.sum(1).tolist(),channels.tolist(),strict=True):
        u,v=s['pred'][n+':5'][8]
        assert abs(sum(items)-totals[n][5])<1e-9 and abs(u-v-sum(parts))<=1e-9
        totals[n].extend([items,parts])
    links={}
    for key,group in groups.items():
        a,b,c,d=[i for _,i in sorted(group)]
        links[key+':01']=(a,b)
        links[key+':23']=(c,d)
    left,right=map(list,zip(*links.values()))
    diff=raw[right]-raw[left]
    bound=device([min(lengths[i],lengths[j]) for i,j in links.values()])[:,None]
    index=t.arange(400,device='cuda')[None,:]
    mask=t.stack(((index<100)&(index<bound),(index>=100)&(index<bound),index>=bound),1)
    parts=t.bmm(mask.double(),diff)
    diffs=channels[right]-channels[left]
    pairs={}
    for (key,(i,j)),piece,u in zip(links.items(),parts.tolist(),diffs.tolist(),strict=True):
        ns=[names[i],names[j]]
        lo,hi=[f['rows'][n+':5'] for n in ns]
        assert lo[0]==hi[0] and lo[1][0]==hi[1][0] and hi[1][1]>lo[1][1]
        pairs[key]=[ns,s['pairs'][key],piece,u]
    assert len(totals)==572 and len(starts)==72 and len(pairs)==286
    finish(out,'MAIN','CUDA_CHANNELS',device=t.cuda.get_device_name(),findings=dict(arms=totals,windows=windows,
           pairs=pairs,decoded=sum(lengths)+500*572))
if __name__=='__main__':run()
