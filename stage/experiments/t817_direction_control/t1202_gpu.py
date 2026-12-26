"""Batched differentiable risk model. Fit only on the original TRAIN partition."""
from t1202_control import *
from t1176_gpu import observe
import torch as t
import torch.nn.functional as fn
def gpu(z):return t.as_tensor(z,dtype=t.float64,device='cuda')
def pack(rows):
    a=gpu([z[1] for z in rows]);v=gpu([z[2] for z in rows]);m=gpu([z[3] for z in rows])
    g=gpu([z[4] for z in rows]);u=(1+a[:,0]).square()*.25;s=a[:,1]
    features=t.stack([u,u*s,u*s.square(),v[:,3:5].mean(1)*u,s*t.sign(m[:,0,1]),m[:,:,3].prod(1),
                     (m[:,:,1]+.6*m[:,:,3]).abs().sum(1)-1.05,(g[:,0]-g[:,1])*.001],1)
    return t.cat((v,a,features,m.flatten(1)),1),g,m[:,:,3].abs().clamp(min=.05)/math.sqrt(3)
def compute(o,g,unit):
    mu=g+o[:,:2];sd=1+50*fn.softplus(o[:,2:])
    logit,idx=(-mu/unit).max(dim=1)
    return mu,sd,logit,idx
def fit():
    cold=result('COLD_TRAIN')
    raw=panel(False,False);truth=labels('TRAIN')
    keys=sorted(k for k,r in truth.items() if r[3]!='censored')
    assert len(keys)==1522 and all(raw[k][:2]==truth[k][:2] for k in keys)
    full=[i for i,k in enumerate(keys) if truth[k][2]==300]
    full5=[i for i in full if keys[i].endswith(':5')]
    pairs=[[i,j] for i,j in itertools.combinations(full5,2) if keys[i].split('-B')[0]==keys[j].split('-B')[0]]
    X,g,unit=pack([raw[k] for k in keys])
    m=X.mean(0);s=X.std(0,unbiased=False).clamp(min=.005)
    checked=same(cold,dict(keys=keys,full=full,pairs=pairs,mean=m.tolist(),scale=s.tolist(),x=X.tolist()))
    x=((X-m)/s).clamp(-6,6)
    y=gpu([int(truth[k][3]!='none') for k in keys])
    c=gpu([truth[k][4] for k in keys])
    ix=t.tensor(full,device='cuda')
    i,j=t.tensor(pairs,device='cuda').T
    sign=t.sign(c[i]-c[j])
    t.manual_seed(1202)
    net=t.nn.Sequential(t.nn.Linear(27,32,dtype=t.float64),t.nn.Tanh(),t.nn.Linear(32,4,dtype=t.float64)).cuda()
    with t.no_grad():
        net[2].weight.zero_();net[2].bias.copy_(gpu([0,0,-5,-5]))
    def weights():
        return dict(w=net[0].weight.tolist(),b=net[0].bias.tolist(),out=net[2].weight.tolist(),bias=net[2].bias.tolist(),
                    mean=m.tolist(),scale=s.tolist())
    initial=weights()
    def terms():
        mu,sd,l,_=compute(net(x),g,unit)
        err=(mu[ix]-c[ix])/50;std=sd[ix]/50
        return t.stack([fn.smooth_l1_loss(err,t.zeros_like(err)),(std.log()+.5*(err/std).square()).mean(),
            t.relu(.02-sign*(mu[i]-mu[j])/50).mean(),fn.binary_cross_entropy_with_logits(l,y)])
    opt=t.optim.Adam(net.parameters(),lr=.003,foreach=False)
    coeff=gpu([1,.5,.2,1]);history=[]
    for step in range(1000):
        if step%100==0:
            health();assert not (O/'STOP').exists()
        opt.zero_grad(set_to_none=True)
        loss=terms()@coeff
        loss.backward()
        assert t.isfinite(loss) and all(t.isfinite(p.grad).all() for p in net.parameters())
        opt.step();history.append(float(loss.detach()))
    final=weights()
    assert final!=initial and all(int(opt.state[p]['step'])==1000 for p in net.parameters())
    return dict(checked=checked,initial=initial,model=final,model_sha=digest(final),history=history,final_terms=terms().tolist(),
                steps=1000,train=len(keys),full=len(full),pairs=len(pairs),device=t.cuda.get_device_name())
def forecast(cal):
    m=result('FIT')['model'];samples={}
    for k,ids,a,h in inputs('CALIBRATION' if cal else 'DEVELOPMENT'):
        motion=observe(h);assert len(motion)==2,k
        samples[k]=[ids,a,np.r_[h[5,53:56],h[5,113:119]].tolist(),motion]
    assert len(samples)==(1386 if cal else 837)
    tr=gpu([r[3] for r in samples.values()])
    x=(tr[:,:,0]+.6*tr[:,:,2]-.598*gpu([z[2][0] for z in samples.values()])[:,None]).abs()
    y=(tr[:,:,1]+.6*tr[:,:,3]).abs()
    base=t.hypot(t.relu(x-.43),t.relu(y-.27))
    tire=t.hypot(t.relu((x-.30).abs()-.12),t.relu(y-.305))
    gap=(t.minimum(base,tire)-.22)*1000
    for v,mm in zip(samples.values(),gap.tolist(),strict=True):v.append(mm)
    def forward(panel0):
        arr=list(panel0.values())
        X,g,u=pack(arr)
        h=t.tanh(fn.linear(((X-gpu(m['mean']))/gpu(m['scale'])).clamp(-6,6),gpu(m['w']),gpu(m['b'])))
        mu,sd,l,idx=compute(fn.linear(h,gpu(m['out']),gpu(m['bias'])),g,u)
        p=l.sigmoid();a=t.where(p>=.5,idx+1,0)
        return {k:[*v[:2],mm,ss,pp,aa,ll,v[4]] for k,v,mm,ss,pp,aa,ll in
                zip(panel0.keys(),arr,mu.tolist(),sd.tolist(),p.tolist(),a.tolist(),l.tolist(),strict=True)}
    if cal:return dict(cal=forward(samples))
    return dict(dev=forward(samples),grid=forward(panel(False,True)))
def score(tag,pr,q):
    rows=sorted(observations(False,tag,pr))
    keys=[k for k,v in rows]
    n=len(keys)
    full=np.array([v[0]==300 for k,v in rows])
    labels0=np.array([{'censored':-1,'none':0,'front':1,'rear':2}[v[1]] for k,v in rows])
    known=labels0>=0;early=np.array([v[5] for k,v in rows],dtype=bool)&known
    y=gpu(labels0).long();cls=gpu([pr[k][5] for k in keys]).long()
    mu=gpu([pr[k][2] for k in keys]);sd=gpu([pr[k][3] for k in keys]);p=gpu([pr[k][4] for k in keys])
    base=gpu([v[3] for k,v in rows]);c=gpu([v[2] for k,v in rows])
    orig=gpu([v[4] for k,v in rows]);p0=1-orig[:,0]
    ac=t.where(p0>=.5,orig[:,1:].argmax(1)+1,0)
    model=load(OLDMODEL)
    def names(mask):return [keys[i] for i in t.where(mask)[0].tolist()]
    def events(arr,rate):
        if not arr.any():return None
        z=t.as_tensor(arr,device='cuda');a=cls[z];b=ac[z];v=y[z];tgt=(v>0).double()
        def cm(out):return t.bincount(3*v+out,minlength=9).reshape(3,3).tolist()
        bin0=(p[z]*10).long().clip(0,9)
        ece=sum(float((p[z][bin0==j]-tgt[bin0==j]).sum().abs()) for j in range(10))/len(v)
        def mse(prob):return float((prob-tgt).square().mean())
        errors={keys[i]:[int(y[i]),int(ac[i]),int(cls[i]),float(mu[i,1]),float(p[i])] for i in t.where(z&(y!=cls))[0].tolist()}
        return dict(n=len(v),matrix=cm(a),old=cm(b),brier=mse(p[z]),constant=mse(rate),previous=mse(p0[z]),
                    ece=ece,errors=errors,newfalse=names(z&(y==0)&(cls>0)&(ac==0)),
                    disagree=int(((mu[z].amin(1)<=0)!=(a>0)).sum()))
    f=t.as_tensor(full,device='cuda');bound=mu-q*sd
    good=(c>=bound).all(1);per=(bound>=50).all(1);safe=(c>=50).all(1)
    count=int(f.sum());hits=int((f&good).sum());a=1.959963984540054**2
    w=(hits+a/2-math.sqrt(a*(hits*(count-hits)/count+a/4)))/(count+a)
    fam=np.array([k.partition('-V')[0] for k in keys])
    families={k:[int((good&t.as_tensor(full&(fam==k),device='cuda')).sum()),int(sum(full&(fam==k)))] for k in sorted(set(fam[full]))}
    def err(est):
        e=(est[f]-c[f]).abs()
        return [[float(v.square().mean().sqrt()),float(v.mean())] for v in [e[:,0],e[:,1],e]]
    return dict(total=n,full=events(full,model['full_rate']),known=events(known,model['known_rate']),
                pre50=events(early,model['known_rate']),early=events(known&~full,model['known_rate']),
                censored=int((~known).sum()),errors_mm=err(mu),direct_mm=err(base),covered=hits,
                wilson=w,coverage=hits/count,families=families,false_permit=names(f&per&~safe),
                permit=int((f&per).sum()),safe=int((f&safe).sum()))
if __name__=='__main__':
    role=os.environ['STAGE_ROLE'];start(role)
    t.set_num_threads(1);t.use_deterministic_algorithms(True)
    if role=='FIT':payload=fit()
    elif role in ('GPU_CAL','GPU_EVAL'):payload=forecast(role=='GPU_CAL')
    elif role=='MAIN':
        q=result('Q95')['q'];payload={k:score(k,p,q) for k,p in result('GPU_EVAL').items()}
    else:raise ValueError(role)
    done(role,payload)
