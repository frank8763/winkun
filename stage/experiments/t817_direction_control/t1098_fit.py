"""Two separately registered offline probes. No policy, simulator or held-out input."""
from t1098_data import x,rows,D,O,S,PROTO,pins,sha,Path
import os,sys,math,time,json,itertools,subprocess,numpy as np
from t1093_gpu import UUID,smi

def features(r):
    z=np.array(r['feature'])
    f,b=z[4:10],z[10:16]
    def clearance(person,t):
        px,y,dx,v=person[:4]
        a=abs(px+t*dx)
        lateral=y-v*t
        wheel=math.hypot(max(0,abs(a-.30)-.12),max(0,lateral-.305))-.22
        base=math.hypot(max(0,a-.43),max(0,lateral-.27))-.22
        return min(wheel,base)
    gap=np.array([clearance(person,t) for t in (.6,.8) for person in [f,b]])
    return gap
def statebasis(rs):
    f=np.array([r['feature'] for r in rs])
    gaps=np.array([features(r) for r in rs])
    return np.c_[f[:,[16,17,18]],gaps[:,2:],(gaps[:,2:]<0).astype(float),1/(1+np.exp(gaps[:,2:]/.002)),
                 np.minimum(gaps[:,2:],0),f[:,[4,10]]]
def riskbasis(rs):
    f=np.array([r['feature'] for r in rs])
    g=np.array([features(r)[:2] for r in rs])
    a=np.array([r['action_normalized'] for r in rs])
    drive=(1+a[:,0])**2*.25
    return np.c_[g,f[:,[4,5,6,7,8,10,11,12,13,14,18,20,22,23]],a,drive,a[:,1]*f[:,8],a[:,1]*drive*f[:,8]]
def actionbasis(a):
    d,s=a[:,0],a[:,1]
    u=(1+d)**2/4
    return np.c_[u,s,s*s,u*s,u*s*s,d,d*d*s*s]
def scaler(X):
    return X.mean(0),np.maximum(X.std(0),.005)
def norm(x,m,s):return np.clip((x-m)/s,-6.,6.)
def design(X):return np.c_[np.ones(len(X)),X]
def ridge(X,Y):
    return np.linalg.solve(X.T@X+np.diag([0.]+[1.]*(X.shape[1]-1)),X.T@Y)
def events(rs):
    return np.array([{'front':1,'rear':2,None:0}[r['label']['cause']] for r in rs])
def clear(rs):return np.array([[r['label'][k+'_mm'] for k in ('front','rear')] for r in rs])
def qdata(rs):
    return np.array([r['label']['rtg'] for r in rs])
def numpy_risk(model,rs):
    x0=riskbasis(rs)
    a=norm(x0,model['m'],model['s'])
    hidden=np.tanh(a@np.array(model['w0']).T+model['b0'])
    o=hidden@np.array(model['w1']).T+model['b1']
    mu=x0[:,:2]*1000+50*o[:,:2]
    sigma=1+50*np.logaddexp(0,o[:,2:4])
    logits=o[:,4:]+np.c_[np.zeros(len(rs)),-100*x0[:,:2]]
    p=np.exp(logits-logits.max(1,keepdims=True))
    return mu,sigma,p/p.sum(1,keepdims=True),design(a)@model['baseline']
class Device:
    def __init__(self,g):
        self.g=g
        self.g.check(True)
        self.gpu=False
        self.checks=0
        self.last=0.
        try:
            self.free=int(smi('gpu=memory.free'))
            self.gpu=self.free>=3072 and not smi('compute-apps=pid') and int(smi('gpu=temperature.gpu'))<80
        except Exception:self.free=None
        os.environ['CUDA_VISIBLE_DEVICES']=UUID if self.gpu else ''
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        import torch
        self.t=torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(1098)
        self.gpu=self.gpu and torch.cuda.is_available()
        self.dev='cuda' if self.gpu else 'cpu'
        self.check()
    def tensor(self,z):return self.t.as_tensor(z,dtype=self.t.float64,device=self.dev)
    def check(self):
        self.g.check()
        if self.gpu and time.monotonic()-self.last>.5:
            assert not set(smi('compute-apps=pid').split())-{str(os.getpid())}
            self.last=time.monotonic()
            self.checks+=1
    def summary(self):
        self.check()
        return dict(cpu_guard=self.g.stats(),device=self.dev,other_gpu_checks=self.checks,free_MiB=self.free,
                    gpu_name=self.t.cuda.get_device_name(0) if self.gpu else None,peak_bytes=self.t.cuda.max_memory_allocated() if self.gpu else 0)
def fit_q(rs,dev):
    rs=[r for r in rs if r['decision_index']==5]
    assert all([r['branch'] for r in rs[i:i+9]]==list(range(9)) and len(set(r['observation_hash'] for r in rs[i:i+9]))==1 for i in range(0,len(rs),9))
    G=qdata(rs)
    gm,gs=G.mean(),G.std()
    X=statebasis(rs[::9])
    m,s=scaler(X)
    w=ridge(design(norm(X,m,s)),((G-gm)/gs).reshape(-1,9).mean(1))
    B=actionbasis(np.array([r['action_normalized'] for r in rs]))
    j,k=np.triu_indices(9,1)
    def diff(z):
        Z=z.reshape(-1,9,z.shape[1])
        return (Z[:,j]-Z[:,k]).reshape(-1,z.shape[1])
    F=dev.tensor(diff(B))
    Y=dev.tensor(diff(G[:,None])).ravel()
    t=dev.t
    reg=.0001*.04*len(Y)*t.eye(F.shape[1],device=dev.dev)
    wgt=t.ones_like(Y)
    losses=[]
    for _ in range(24):
        dev.check()
        W=F.T*wgt
        beta=t.linalg.solve(W@F+reg,W@Y)
        r=F@beta-Y
        wgt=.04/t.clamp(abs(r),min=.04)
        losses.append(float(t.nn.functional.smooth_l1_loss(F@beta,Y,beta=.04).cpu()))
    assert np.isfinite(losses).all()
    return dict(m=m.tolist(),s=s.tolist(),gmean=gm,gscale=gs,w=w.tolist(),beta=beta.cpu().tolist(),center=B.mean(0).tolist(),
       train_rows=len(rs),train_pairs=len(Y),loss=losses,irls_steps=24,adam_steps=0)
def fit_risk(rs,dev):
    t=dev.t
    rs=[r for r in rs if r['label']['y'] is not None]
    full=np.array([r['label']['full'] for r in rs])
    X=riskbasis(rs)
    m,s=scaler(X)
    a=norm(X,m,s)
    C=clear(rs)
    y=events(rs)
    assert set(y)=={0,1,2} and full.any()
    baseline=ridge(design(a[full]),C[full])
    groups={}
    for i,r in enumerate(rs):
        if full[i] and r['decision_index']==5:groups.setdefault(r['observation_hash'],[]).append(i)
    pairs=[(i,j) for v in groups.values() for i,j in itertools.combinations(v,2)]
    i,j=t.as_tensor(pairs,dtype=t.long,device=dev.dev).T
    model=t.nn.Sequential(t.nn.Linear(a.shape[1],32),t.nn.Tanh(),t.nn.Linear(32,7)).to(dev.dev)
    opt=t.optim.Adam(model.parameters(),lr=.003,foreach=False)
    v,base,c=map(dev.tensor,[a,X[:,:2]*1000,C])
    mask=t.as_tensor(np.flatnonzero(full),dtype=t.long,device=dev.dev)
    yy=t.as_tensor(y,dtype=t.long,device=dev.dev)
    rank=t.sign(c[i]-c[j])
    history=[]
    for it in range(1000):
        dev.check()
        opt.zero_grad()
        out=model(v)
        mu=base/50+out[:,:2]
        sigma=.02+t.nn.functional.softplus(out[:,2:4])
        logits=out[:,4:]+t.cat([base[:,:1]*0,-base/10],1)
        e=mu[mask]-c[mask]/50
        sd=sigma[mask]
        nl=(sd.log()+.5*(e/sd).square()).mean()
        loss=t.nn.functional.smooth_l1_loss(mu[mask],c[mask]/50)+.5*nl+.2*t.relu(.02-rank*(mu[i]-mu[j])).mean()+t.nn.functional.cross_entropy(logits,yy)
        loss.backward()
        opt.step()
        history.append(loss.detach())
    history=t.stack(history).cpu().numpy()
    assert np.isfinite(history).all()
    return dict(m=m.tolist(),s=s.tolist(),w0=model[0].weight.detach().cpu().tolist(),b0=model[0].bias.detach().cpu().tolist(),
           w1=model[2].weight.detach().cpu().tolist(),b1=model[2].bias.detach().cpu().tolist(),baseline=baseline.tolist(),
           known_rate=float(np.mean(y>0)),full_rate=float(np.mean(y[full]>0)),constant=C[full].mean(0).tolist(),
           train_rows=len(rs),train_complete=int(full.sum()),train_classes=np.bincount(y).tolist(),loss=history.tolist(),adam_steps=1000)
def fit(role,g):
    assert x.read(D/'INDEPENDENT.json')['status']=='PASS'
    for f,h in x.read(D/'RESULT.json')['files'].items():assert sha(x.ROOT/f)==h
    assert role in ('q','risk')
    out=O/role
    files=[D/'INDEPENDENT.json',D/'RESULT.json',D/'manifest.jsonl',PROTO,Path(__file__).resolve(),x.HERE/'t1098_precheck.py',x.HERE/'t1098_data.py']
    if role=='risk':files.append(O/'q/FROZEN.json')
    out.mkdir()
    x.write(out/'REGISTRATION.json',dict(files=pins(files),role=role,actor_updates=0,split='TRAIN',calls=1,**x.identity()))
    rr=[r for r in rows() if r['split']=='TRAIN']
    assert set(r['layout_family_id'] for r in rr)==set(x.read(S/'split_manifest.json')['TRAIN'])
    dev=Device(g)
    model=(fit_q if role=='q' else fit_risk)(rr,dev)
    assert pins(files)==x.read(out/'REGISTRATION.json')['files']
    x.write(out/'MODEL.json',model)
    x.write(out/'FROZEN.json',dict(model=sha(out/'MODEL.json'),resources=dev.summary(),actor_updates=0,
        adam_steps=model['adam_steps'],irls_steps=model.get('irls_steps',0),train_rows=model['train_rows'],**x.identity()))
    print(role,x.read(out/'FROZEN.json'))
def calibrate(g):
    out=O/'risk'
    assert sha(out/'MODEL.json')==x.read(out/'FROZEN.json')['model']
    model=x.read(out/'MODEL.json')
    cal=[r for r in rows() if r['split']=='CALIBRATION' and r['label']['full']]
    mu,sd,_,_=numpy_risk(model,cal)
    scores={}
    for r,z in zip(cal,(mu-clear(cal))/sd):
        f=r['layout_family_id']
        scores[f]=max(scores.get(f,-math.inf),float(max(z)))
    k=math.ceil(.95*(len(scores)+1))
    assert len(scores)==20 and k==20
    q95=max(0.,sorted(scores.values())[k-1])
    x.write(out/'CALIBRATION.json',dict(q95=q95,k=k,scores=scores,rows=len(cal),resources=g.stats(),**x.identity(),
       models=pins([O/'q/MODEL.json',out/'MODEL.json',D/'manifest.jsonl',D/'support_contract.json'])))
    print(k,q95)
if __name__=='__main__':
    with x.locked():
        if sys.argv[1]=='calibrate':calibrate(x.Guard())
        else:fit(sys.argv[1],x.Guard())
