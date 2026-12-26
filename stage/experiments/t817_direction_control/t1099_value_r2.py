"""Action response model, TRAIN-only fitting with separate native reward channels."""
from t1098_data import D,O as PREV,S,rows,x,pins,Path
from t1098_fit import Device,actionbasis,fit_q
from t1098_score import predict_q
import gzip,json,numpy as np,sys,traceback,time
O=x.RUNS/'t1099_value_r2'
proto=x.DOC/'T1099_INTERACTION_PROTOCOL.md'
def load(split,g):
    out=[]
    for r in rows():
        if r['split']!=split or r['decision_index']!=5:continue
        g.check()
        key=next(p for p in r['source'] if p.endswith('.gz'))
        path=x.ROOT/key
        assert x.sha(path)==r['source'][key]
        with gzip.open(path,'rt') as fp:
            for _ in range(500): next(fp)
            t=list(map(json.loads,fp))
        sums=np.array([a['terms'] for a in t]).sum(0)
        assert abs(sums.sum()-r['label']['rtg'])<1.e-9 and sums[5] in (-12.,0.)
        out.append(dict(r,sums=sums.tolist(),surface=t[-1]['surface'][:2],elapsed=len(t)*.002))
    return out
def gap(f,h):
    res=[]
    for i in [4,10]:
        u,y,v,w=f[:,i:i+4].T
        a=np.abs(u+v*h); b=y-w*h
        base=np.hypot(np.maximum(0,a-.43),np.maximum(0,b-.27))
        wheel=np.hypot(np.maximum(0,np.abs(a-.30)-.12),np.maximum(0,b-.305))
        res.append(np.minimum(base,wheel)-.22)
    return np.stack(res,1)
def make(rs):
    f=np.array([r['feature'] for r in rs])
    a=np.array([r['action_normalized'] for r in rs])
    d,s=a.T
    h=np.full(len(rs),.8)
    for t in np.arange(.80,.19,-.01):
        h=np.where(gap(f,t).min(1)<0,t,h)
    b=actionbasis(a)
    grid=np.array([[i,j] for i in [.12,.34,.55,.72] for j in [-.9,-.55,-.25,0,.25,.55,.9]])
    bumps=np.exp(-.5*(((a[:,None]-grid)/[.155,.23])**2).sum(2))
    z=np.c_[b,s**3,s**4,d*s,d*d,d*s**3,bumps]
    ctx=np.c_[np.ones(len(f)),(h-.8)*3,(h-.8)**2*7,f[:,8]*.25,
              np.clip((f[:,13]-.235)*4,-.5,.5),np.clip(f[:,17]*4,-.5,.5),np.clip((f[:,18]-.064)*60,-.5,.5)]
    X=np.einsum('ij,ik->ijk',ctx,z).reshape(len(f),-1)
    A=np.c_[np.ones(len(f)),f[:,8],f[:,4],f[:,10],f[:,7],f[:,13],f[:,17],f[:,18],b,b*f[:,8,None]]
    return f,X,A
def delta(z):
    i,j=np.triu_indices(9,1)
    m=z.reshape(-1,9,z.shape[1])
    return (m[:,i]-m[:,j]).reshape(-1,z.shape[1])
def fit(rs,dev):
    assert all(r['split']=='TRAIN' for r in rs)
    baseline=fit_q(rs,dev)
    f,X,A=make(rs)
    y=np.array([r['sums'] for r in rs])
    G=y.sum(1)
    Y=np.c_[G,y[:,0],y[:,1],G-y[:,0]-y[:,1]-y[:,5]]
    F=dev.tensor(delta(X)); T=dev.tensor(delta(Y))
    t=dev.t
    weight=t.ones_like(T)
    I=t.eye(X.shape[1],device=dev.dev)*.015
    for _ in range(24):
        dev.check()
        W=F.T.unsqueeze(0)*weight.T[:,None,:]
        beta=t.linalg.solve(W@F+I,(W@T.T.unsqueeze(2))).squeeze(2).T
        weight=.04/t.clamp(abs(F@beta-T),min=.04)
    elapsed=np.array([r['elapsed'] for r in rs])
    errors=1000*(np.array([r['surface'] for r in rs])-gap(f,elapsed))
    co=[]
    for k in range(2):
        if k==0:co.append([0.]*A.shape[1]);continue
        # Learn near-boundary correction only where the terminal surface is observed.
        take=(elapsed>.55)&(abs(gap(f,elapsed)[:,k])<.08)
        assert take.sum()>20
        L=dev.tensor(A[take]); u=dev.tensor(errors[take,k])
        z=t.linalg.solve(L.T@L+.1*t.eye(A.shape[1],device=dev.dev),L.T@u)
        co.append(z.cpu().tolist())
    return dict(base=baseline,beta=beta.cpu().tolist(),corr=co,center=X.mean(0).tolist(),
                families=sorted(set(r['layout_family_id'] for r in rs)))
def predict(m,rs):
    q,v=predict_q(m['base'],rs)
    f,X,A=make(rs)
    eff=(X-m['center'])@m['beta']
    raw=gap(f,.8)*1000
    mm=raw+A@np.array(m['corr']).T
    p=1/(1+np.exp(np.clip(mm.min(1)/.2,-60,60)))
    p0=1/(1+np.exp(np.clip(raw.min(1)/.2,-60,60)))
    # V represents the mean train action. Only the action-dependent risk correction is added.
    q2=v+eff[:,1:].sum(1)-12*(p-p0)
    return [dict(id=r['episode_id'],truth=r['label']['rtg'],end=r['label']['end'],components=r['sums'],
             pred=dict(state=v[i],additive=q[i],direct=v[i]+eff[i,0],split=q2[i]),effect=eff[i].tolist(),p=p[i],mm=mm[i].tolist())
             for i,r in enumerate(rs)]
def run(g):
    assert x.read(S/'cold/RESULT.json')['status']=='PASS'
    files=[proto,x.DOC/'T1099_R2.md',x.HERE/'t1099_value.py',Path(__file__).resolve(),x.HERE/'t1098_fit.py',x.HERE/'t1098_score.py',x.HERE/'t1098_data.py',D/'manifest.jsonl',S/'cold/RESULT.json',S/'split_manifest.json',PREV/'q/MODEL.json']
    assert x.sha(D/'manifest.jsonl')==x.read(PREV/'q/REGISTRATION.json')['files'][str((D/'manifest.jsonl').relative_to(x.ROOT))]
    O.mkdir()
    x.write(O/'REGISTRATION.json',dict(inputs=pins(files),fits=5,actor_updates=0,**x.identity()))
    tr=load('TRAIN',g)
    fs=sorted(set(r['layout_family_id'] for r in tr))
    assert len(fs)==32 and len(tr)==648
    dev=Device(g)
    for i in range(5):
        hold=fs[i::4] if i<4 else []
        train=[r for r in tr if r['layout_family_id'] not in hold]
        m=fit(train,dev)
        x.write(O/f'model{i}.json',m)
        if hold:x.write(O/f'oof{i}.json',predict(m,[r for r in tr if r['layout_family_id'] in hold]))
    assert np.allclose(m['base']['beta'],x.read(PREV/'q/MODEL.json')['beta'],rtol=0,atol=1e-8)
    assert pins(files)==x.read(O/'REGISTRATION.json')['inputs']
    x.write(O/'FROZEN.json',dict(models=pins(sorted(O.glob('model*.json'))),resources=dev.summary(),actor_updates=0,**x.identity()))
    dv=load('DEVELOPMENT',g)
    assert len(dv)==243
    x.write(O/'dev.json',predict(x.read(O/'model4.json'),dv))
    x.write(O/'END.json',dict(resources=dev.summary(),status='SCORED',**x.identity()))
if __name__=='__main__':
    with x.locked():
        try:run(x.Guard())
        except Exception:
            if O.is_dir():x.write(O/f'FAIL_{time.time_ns()}.json',dict(error=traceback.format_exc()))
            raise
