"""GPU evaluation of the common-zero hypothesis with all original outputs frozen."""
from t1168_io import *
from t1098_data import readout,x
from t1098_fit import riskbasis
def run():
    out=start('MAIN')
    import torch as t
    def gpu(z):return t.as_tensor(z,device='cuda',dtype=t.float64)
    m=load(R/'t1098_readout/risk/MODEL.json')
    data=[]; keys={}
    for r in read('TRAIN'):
        label=r['label']
        assert r['split']==x.partition(r['layout_family_id']) and r['label_hash']==x.digest(label)
        y=label['cause'] if label['y']==1 else 'none' if label['y']==0 else 'censored'
        keys[r['episode_id']+':'+str(r['decision_index'])]=['original',label['observed_steps'],y,
                                                         [label['front_mm'],label['rear_mm']]]
        data.append(r)
    v=load(R/'t1173_strict_w/TRAIN.json')['findings']['rows']
    for i,path in enumerate(sorted((R/'t1172_train_vertex/physical').glob('slot*/T1097*-B*'))):
        if i%75==0:health()
        rows=list(map(json.loads,(path/'decisions.jsonl').read_text().splitlines()))
        for k in range(5,len(rows)):
            history=rows[k-5:k+1]
            name=path.name+':'+str(k);z=v[name]
            obs=[r['frame']['packet'] for r in history]
            assert all(a['k']==j and abs(a['frame']['time']-.2*j)<1e-10 for j,a in enumerate(history,k-5))
            assert x.digest(obs)==z[0] and x.digest(z[1])==rows[k]['action_hash']
            data.append(dict(feature=readout(obs),action_normalized=z[1]))
            keys[name]=['vertex',*z[2:5]]
    assert len(data)==len(keys)==3446
    health()
    X=gpu(riskbasis(data))
    a=((X-gpu(m['m']))/gpu(m['s'])).clamp(-6,6)
    o=t.tanh(a@gpu(m['w0']).T+gpu(m['b0']))@gpu(m['w1']).T+gpu(m['b1'])
    mu=1000*X[:,:2]+50*o[:,:2]
    sd=1+50*t.logaddexp(t.zeros_like(mu),o[:,2:4])
    pr=t.softmax(o[:,4:]+t.cat((X[:,:1]*0,-100*X[:,:2]),1),1)
    base=t.cat([t.ones_like(X[:,:1]),a],1)@gpu(m['baseline'])
    values=t.cat((mu,sd,base,pr),1)
    gr=load(R/'t1168_real_support/TRAIN.json')['findings']['rows']
    stored=load(R/'t1169_frozen_transfer/MAIN.json')['findings']['pred']
    items=[]
    for n,z in gr.items():
        keys[n]=['grid',*z[2:5]]
        s=stored[n];items.append(s[1]+s[2]+s[4]+s[3])
    values=t.cat([values,gpu(items)])
    def link(y):
        p=t.special.ndtr(y.amax(1,keepdim=True))
        return t.cat((1-p,t.softmax(y,1)*p),1)
    def cls(p):return t.where(1-p[:,0]>=.5,1+p[:,1:].argmax(1),0)
    assert cls(link(gpu([[0,0],[-.1,.1],[-.5,-.2],[1,1]]))).tolist()==[1,2,0,1]
    new=link(-values[:,:2]/values[:,2:4])
    idx=cls(values[:,6:]);lab=cls(new)
    assert t.equal(lab>0,values[:,:2].amin(1)<=0)
    result={n:v+[vec[:2],vec[2:4],vec[4:6],vec[6:],g,a,b] for (n,v),vec,g,a,b in zip(
           keys.items(),values.tolist(),new.tolist(),idx.tolist(),lab.tolist(),strict=True)}
    assert len(result)==5498
    finish(out,'MAIN','CUDA_LINK',device=t.cuda.get_device_name(),findings=result)
if __name__=='__main__':run()
