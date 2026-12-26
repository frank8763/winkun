"""Inference only. No optimizer, policy, gradient, fitting, or held-out data."""
from t1168_io import *
from collections import defaultdict
import t1098_data as data
import t1098_fit as feat
import t1099_value_r2 as q
import numpy as np
def run():
    out=start('MAIN')
    import torch as t
    ref=load(R/'t1168_real_support/TRAIN.json')['findings']['rows']
    model=load(R/'t1098_readout/risk/MODEL.json')
    m=load(R/'t1099_value_r2/model4.json')
    table=load(C/'REGISTRATION.json')['table']
    rows=[]
    names=[]
    sets=defaultdict(list)
    for j,p in enumerate(sorted((C/'physical').glob('slot*/T1097*-B*/decisions.jsonl'))):
        if j%100==0:health()
        steps=list(map(json.loads,p.read_text().splitlines()))
        for k in range(5,len(steps)):
            key=p.parent.name+':'+str(k)
            z=steps[k]
            hist=steps[k-5:k+1]
            assert [v['frame']['step'] for v in hist]==list(range((k-5)*100,k*100+1,100))
            assert max(abs(v['frame']['time']-v['k']/5) for v in hist)<1e-10
            obs=[v['frame']['packet'] for v in hist]
            a=z['command']['a']
            assert data.x.digest(obs)==z['observation_hash']==ref[key][0] and data.x.digest(a)==z['action_hash'] and a==ref[key][1]
            r=dict(feature=data.readout(obs),action_normalized=a)
            rows.append(r)
            names.append(key)
            if k==5:
                fam,idx=p.parent.name.split('-B')
                sets[fam+':'+str(table[str(int(idx)-1000)]['t'])].append((int(idx),key))
    assert len(rows)==len(ref)==2052 and len(sets)==143
    health()
    def gpu(u):return t.as_tensor(u,device='cuda',dtype=t.float64)
    with t.inference_mode():
        X=gpu(feat.riskbasis(rows))
        norm=((X-gpu(model['m']))/gpu(model['s'])).clamp(-6,6)
        h=t.tanh(norm@gpu(model['w0']).T+gpu(model['b0']))
        o=h@gpu(model['w1']).T+gpu(model['b1'])
        mu=1000*X[:,:2]+50*o[:,:2]
        sd=1+50*t.logaddexp(t.zeros_like(mu),o[:,2:4])
        pr=t.softmax(o[:,4:]+t.cat((X[:,:1]*0,-100*X[:,:2]),1),1)
        direct=t.cat([t.ones_like(X[:,:1]),norm],1)@gpu(model['baseline'])
        lower=mu-sd*2.161338027648744
        labels=t.where(1-pr[:,0]>=.5,1+pr[:,1:].argmax(1),0)
        flags=(lower>=50).all(1)
        cover=(gpu([ref[n][4] for n in names])>=lower).all(1)
        five=[r for n,r in zip(names,rows) if n.endswith(':5')]
        state=q.predict_q(m['base'],five)[1]
        f,x,b=q.make(five)
        effect=(gpu(x)-gpu(m['center']))@gpu(m['beta'])
        raw=gpu(q.gap(f,.8))*1000
        final=raw+gpu(b)@gpu(m['corr']).T
        def prob(mm):return t.sigmoid((-mm.amin(1)/.2).clamp(-60,60))
        values=gpu(state)+effect[:,1:].sum(1)-12*(prob(final)-prob(raw))
        qs=dict(zip([n for n in names if n.endswith(':5')],t.stack([values,gpu(state)],1).tolist(),strict=True))
        pred={n:[rows[i]['feature'],*a,qs.get(n,[])] for i,(n,*a) in enumerate(zip(names,mu.tolist(),sd.tolist(),
                         pr.tolist(),direct.tolist(),labels.tolist(),flags.tolist(),cover.tolist(),strict=True))}
        pairs={}
        left,right=np.triu_indices(4,k=1)
        for group,seq in sets.items():
            a=np.array([[ref[k][5],qs[k][0]] for ix,k in sorted(seq)])
            diff=a[right]-a[left]
            dirs=np.where(abs(diff)<=1e-10,0,np.sign(diff)).astype(int).tolist()
            for i,j,v in zip(left,right,dirs):pairs[group+':'+str(i)+str(j)]=v
    finish(out,'MAIN','CUDA_TRANSFER_ONLY',device=t.cuda.get_device_name(),findings=dict(pred=pred,pairs=pairs))
if __name__=='__main__':run()
