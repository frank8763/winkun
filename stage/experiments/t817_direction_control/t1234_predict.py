"""No tick readers. Only k5 packet history, current action and previously frozen weights."""
from t1178_control import *
import math,re,numpy as np
Q=1.9238976427636034
FIT=R/'t1202_motion_risk/FIT.json'
BANK=R/'t1215_translation'
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def retrieve(file,cold):
    with (ROOT/file).open('rb') as stream:
        seq=[]
        for j in range(6):
            s=next(stream)
            if cold:
                b,=re.findall(rb'"packet"\s*:\s*(\[[^\]]+\])',s)
            else:b=s.split(b'"packet":',1)[1].split(b']',1)[0]+b']'
            seq.append(json.loads(b))
    if cold:
        act,=re.findall(rb'"command"\s*:\s*\{[^}]*?"a"\s*:\s*(\[[^\]]+\])',s)
    else:act=s.split(b'"command":',1)[1].split(b'"a":',1)[1].split(b']',1)[0]+b']'
    a=json.loads(act);h=np.array(seq,dtype='f8')
    assert h.shape==(6,120) and np.isfinite(h).all() and np.max(abs(h[:,112]-1+np.arange(6)/9))<3e-7
    assert len(a)==2 and max(map(abs,a))<=1
    ids=[digest(seq),digest(a)]
    for z,tag in zip(ids,[b'observation_hash',b'action_hash']):
        assert z.encode()==s.split(b'"'+tag+b'":',1)[1].strip().split(b'"')[1]
    return ids,h,a

def cold_predict(src,m):
    from t1202_cold import predict,measure,gap
    old=load(BANK/'COLD5.json')['pred']['arms']
    ans={}
    for ix,(k,file) in enumerate(src['files'].items()):
        if ix%256==0:health()
        ids,h,a=retrieve(file,True)
        motion=measure(h)
        assert len(motion)==2,k
        def geom(person,j):
            x,y,u,v=person
            return gap(complex(x+u*(j/500)-h[-1,53]*((j-1)/500),y+v*(j/500)))*1000
        g=[geom(person,300) for person in motion]
        z=[ids,a,list(h[-1,53:56])+list(h[-1,113:119]),motion,g]
        _,_,mu,sd,p,early,_,_=predict(z,m)
        vals=[[geom(row,j)+(mu[i]-g[i]) for j in range(301,401)] for i,row in enumerate(motion)]
        first=[next((j for j,y in enumerate(r,301) if y<=0.),0) for r in vals]
        t=min((j for j in first if j),default=0)
        cause=(1+first.index(t)) if t else 0
        later=[min(v) for v in vals]
        permit=[all(c-Q*s>=50 for c,s in zip(row,sd)) for row in (mu,later)]
        ref=None
        if k in old:
            r=old[k];assert ids==r['input']
            ref=[]
            for horizon in (300,400):
                members=[tuple(u if 0<u<=horizon else 999 for u in w) for w in r['members']]
                step=sorted(min(w) for w in members)[4]
                front=sum(a<=b and a<=horizon for a,b in members)
                rear=sum(b<a for a,b in members)
                ref.append([0 if step==999 else 1 if front>=rear else 2,0 if step==999 else step])
        ans[k]=dict(ids=ids,action=a,early=early,p=p,mu=mu,sd=sd,late_mu=later,late=cause,step=t,first=first,permit=permit,ref=ref)
    return ans

def gpu_predict(src,m):
    import t1202_gpu as G
    t=G.t;gpu=G.gpu
    t.set_num_threads(1);t.use_deterministic_algorithms(True)
    old=load(BANK/'MAIN5.json')['pred']['arms']
    items={}
    for i,(k,file) in enumerate(src['files'].items()):
        if i%256==0:health()
        ids,h,a=retrieve(file,False)
        v=G.observe(h);assert len(v)==2,k
        items[k]=[ids,a,np.r_[h[5,53:56],h[5,113:119]].tolist(),v]
    with t.inference_mode():
        v=gpu([row[3] for row in items.values()])
        u=gpu([row[2][0] for row in items.values()])
        clock=t.arange(300,401,dtype=t.float64,device='cuda')
        x=(v[:,:,0,None]+v[:,:,2,None]*(clock/500)-u[:,None,None]*((clock-1)/500)).abs()
        y=(v[:,:,1,None]+v[:,:,3,None]*(clock/500)).abs()
        chassis=t.hypot(t.relu(x-.43),t.relu(y-.27))
        tire=t.hypot(t.relu((x-.30).abs()-.12),t.relu(y-.305))
        g=1000*(t.minimum(chassis,tire)-.22)
        for row,mm in zip(items.values(),g[:,:,0].tolist(),strict=True):row.append(mm)
        X,base,s=G.pack(list(items.values()))
        H=t.tanh(G.fn.linear(((X-gpu(m['mean']))/gpu(m['scale'])).clamp(-6,6),gpu(m['w']),gpu(m['b'])))
        mu,sd,l,who=G.compute(G.fn.linear(H,gpu(m['out']),gpu(m['bias'])),base,s)
        p=l.sigmoid()
        early=t.where(p>=.5,who+1,0)
        segment=g[:,:,1:]+(mu-base)[:,:,None]
        smallest=segment.amin(2)
        event=segment<=0
        first=t.where(event.any(2),301+event.long().argmax(2),0)
        idx,person=t.where(first==0,999,first).min(1)
        step=t.where(idx==999,0,idx)
        cause=t.where(idx==999,0,person+1)
        permit=(t.stack([mu,smallest],1)-Q*sd[:,None,:]>=50).all(2)
        col=[q.tolist() for q in (early,p,mu,sd,smallest,cause,step,first,permit)]
    ans={}
    for k,row in zip(items,zip(*col),strict=True):
        ids,a=items[k][:2]
        ref=None
        if k in old:
            prior=old[k];assert prior['input']==ids
            ref=[[['none','front','rear'].index(prior[j]['event']),prior[j]['first']] for j in ('h300','h400')]
        ans[k]=dict(ids=ids,action=a,ref=ref,**dict(zip(['early','p','mu','sd','late_mu','late','step','first','permit'],row,strict=True)))
    return ans
if __name__=='__main__':
    role=os.environ['STAGE_ROLE']
    out=start(role)
    cold=role=='FORECAST'
    assert cold or role=='MAIN_FORECAST'
    assert not (out/'INDEPENDENT_START.json').exists()
    if cold:assert not (out/'MAIN_FORECAST_START.json').exists()
    src=load(out/'REGISTRATION.json')['source']
    fn=cold_predict if cold else gpu_predict
    rows=fn(src,load(FIT)['data']['model'])
    finish(out,role,'PREDICTED',rows=rows,read_other=False,labels_read=False)
