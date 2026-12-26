"""Single matched local policy-gradient step. No runtime projection or action selector."""
import numpy as np
import t980_effect as old
from t965_policy import make,export,digest,forward
from t979_sampling import counts
N=32
ARMS=('frozen','reward','measured','centered')
BINS={};LOC={}
BINS['test'],LOC['test']=old.slots(128)
SIG=np.array([.40,.31])
def solve(jac,scores,cold):
    # Dimensionless J stacks the two standardized means of each training history.
    n=len(jac)//2;kap=jac@jac.T
    reg=.01*np.trace(kap)/(2*n)
    assert reg>0
    op=kap+reg*np.eye(2*n)
    avg=np.tile(np.eye(2),(1,n))/n
    def inv(x):
        if cold:
            u=np.linalg.cholesky(op)
            return np.linalg.solve(u.T,np.linalg.solve(u,x))
        return np.linalg.solve(op,x)
    short=jac.T@inv(np.column_stack([scores,avg.T]))
    task,risk=short[:,:2].T
    Q=short[:,2:];A=avg@jac
    dual=np.linalg.solve(A@Q,A@risk)
    centered=risk-Q@dual
    assert np.linalg.norm(A@centered)<1.e-10
    if cold:
        # First-order stationarity with the Lagrange multipliers, no matrix inverse.
        for d,b in [(task,scores[:,0]),(risk,scores[:,1]),(centered,scores[:,1]-avg.T@dual)]:
            np.testing.assert_allclose(jac.T@(jac@d-b)+reg*d,0.,rtol=0,atol=1e-9)
    directions=np.stack([task,task+risk,task+centered])
    kl=lambda v:.5*np.square(jac@v).sum()/n
    scale=min(1.,.18/max(np.linalg.norm(v) for v in directions),np.sqrt(.005/max(kl(v) for v in directions)))
    assert 0<scale<=1.
    return directions*scale,dict(scale=float(scale),ridge=float(reg),dual=dual.tolist(),
        first_order_shift_std=[(A@(v*scale)).tolist() for v in (task,risk,centered)],
        step_norm=[float(np.linalg.norm(v*scale)) for v in directions],linear_kl=[float(kl(v*scale)) for v in directions])
def synthetic():
    u=np.random.default_rng(982);j=u.normal(size=(16,32));g=u.normal(size=(16,2))
    a,m=solve(j,g,False);b,_=solve(j,g,True)
    np.testing.assert_allclose(a,b,rtol=0,atol=1.e-11)
    assert np.linalg.norm((j@(a[2]-a[0])).reshape(8,2).mean(0))<1.e-10 and max(m['linear_kl'])<.00500001
    return True
def dataset(source,rows,cold,guard):
    x=[];labels=[];locations=[]
    for i in range(48):
        guard()
        values=[];z=[];hist=None
        for a in range(5):
            j=i+48*a;slot,idx=old.LOC['measure'][j]
            ep=source/'measure'/f'slot{slot}'/str(idx)
            r=rows[j]
            assert r['key']==f'L{i:02d}' and r['arm']==old.ARMS[a] and r['seed']==old.seed(i,a)
            with np.load(ep/'trace.npz',allow_pickle=False) as tr:
                if hist is None:hist=tr['states'][:6].astype('f8')
                assert np.array_equal(hist,tr['states'][:6])
                assert np.array_equal(np.tanh(r['latent']).astype('f4'),tr['actions'][5])
                dist=float(np.linalg.norm(tr['last'][:2]-tr['goal']))
            if not a:continue
            gap=min(r['gap'])
            if cold:
                h=np.load(ep/'geometry.npy',allow_pickle=False,mmap_mode='r')
                gap=0. if r['contact'] is not None else float(h[:,20:23].min())
                assert abs(gap-min(r['gap']))<1.e-10
            cost=min(1.,max(0.,1.-gap/.1))
            assert cost==max(r['costs'])
            reward=2.*r['goal']-float(r['outcome'] in ('collision','boundary'))-.35*dist-.2*r['steps']/8400
            values.append([reward,-cost]);z.append(r['latent'])
        v=np.array(values);z=np.array(z)
        features=[]
        for a in (0,2):
            if cold:
                sample=np.stack([np.random.default_rng(980000+4*i+a+t).normal(size=2) for t in (0,1)])
                features.append(np.outer(sample[0]-sample[1],v[a]-v[a+1])/2.)
            else:features.append(np.outer((z[a]-z[a+1])/SIG,v[a]-v[a+1])/2.)
        labels.append(np.mean(features,0));x.append(hist);locations.append(r['mu'])
    return np.stack(x,1),np.vstack(labels),np.array(locations)
def fit(T,params,source,rows,cold,guard):
    T.use_deterministic_algorithms(True);T.set_num_threads(1)
    actor=make(T,params);initial=export(actor);assert digest(initial)==old.STATE
    x,y,mu=dataset(source,rows,cold,guard)
    h=T.from_numpy(x);m=forward(T,actor,h)[-1]
    np.testing.assert_allclose(m.detach().numpy(),mu,atol=1.e-11,rtol=0)
    jac=[]
    for i in range(48):
        guard()
        mm=forward(T,actor,h[:,i:i+1])[-1][0] if cold else m[i]
        for k in range(2):
            blocks=T.autograd.grad(mm[k],tuple(actor.parameters()),retain_graph=True)
            jac.append(T.cat([q.flatten() for q in blocks]).numpy()/SIG[k])
    jac=np.stack(jac);assert jac.shape==(96,6146) and np.isfinite(jac).all()
    delta,details=solve(jac,y,cold)
    models={};actual=[]
    origin=T.nn.utils.parameters_to_vector(actor.parameters()).detach()
    for arm,step in zip(ARMS[1:],delta):
        guard();net=make(T,params)
        with T.no_grad():
            T.nn.utils.vector_to_parameters(origin+T.tensor(step),net.parameters())
            realized=(forward(T,net,h)[-1].numpy()-mu)/SIG;actual.append(realized)
        state=export(net)
        kl=.5*(realized**2).sum(1)
        assert np.isfinite(kl).all() and kl.mean()<.02 and kl.max()<.10
        assert all(initial[k]!=state[k] for k in initial)
        models[arm]=dict(sha=digest(state),state=state,kl=float(kl.mean()),max_kl=float(kl.max()),
                         changed_tensors=len(state),mean_shift_std=realized.mean(0).tolist(),updates=1)
    assert len({m['sha'] for m in models.values()})==3 and export(actor)==initial
    details['realized_risk_shift_std']=[(v-actual[0]).mean(0).tolist() for v in actual[1:]]
    return dict(models=models,details=details,contrasts=y.tolist(),changes=delta.tolist(),first_mu=mu.tolist())
def analyze(rows,cold):
    assert len(rows)==128
    data={a:[r for r in rows if r['arm']==a] for a in ARMS}
    keys=[f'V{i:02d}' for i in range(32)]
    assert all([v['key'] for v in q]==keys for q in data.values())
    totals={k:counts(v) for k,v in data.items()}
    sides={k:{name:counts([r for i,r in enumerate(v) if i%4//2==z]) for z,name in enumerate(['front','rear'])} for k,v in data.items()}
    u=np.random.default_rng(982);ix=np.arange(32)
    bs=np.hstack([u.choice(ix[ix%4//2==i],(10000,16)) for i in (0,1)])
    pair={};gate=dict(boundary_zero=all(v['boundary']==0 for v in totals.values()))
    for arm in ARMS[:-1]:
        comp={};a,b=data[ARMS[-1]],data[arm]
        for field in ['clear','goal']:
            dz=np.asarray([int(r[field])-int(v[field]) for r,v in zip(a,b)])
            gain=[k for k,j in zip(keys,dz) if j>0];lost=[k for k,j in zip(keys,dz) if j<0]
            dif=dz[bs].sum(1)
            if cold:
                assert np.array_equal(dif,np.isin(bs,np.where(dz>0)).sum(1)-np.isin(bs,np.where(dz<0)).sum(1))
            comp[field]=dict(new=gain,lost=lost,retained=sum(x[field] and y[field] for x,y in zip(a,b)),
                             net=int(dz.sum()),ci_pp=np.percentile(dif*100/32,[2.5,97.5]).tolist())
        pair[arm]=comp
        gate[arm+'_retain']=all(not comp[k]['lost'] for k in ['clear','goal'])
        gate[arm+'_harm']=all(totals['centered'][k]<=totals[arm][k] for k in ['front','rear','collision','timeout','boundary','stopped'])
        gate[arm+'_gain']=comp['clear']['net']>0 and comp['goal']['net']>=0
        if arm!='frozen':gate[arm+'_interval']=comp['clear']['ci_pp'][0]>0
    gate['rear_gain']=sides['centered']['rear']['clear']>sides['measured']['rear']['clear']
    gate['front_preserved']=sides['centered']['front']['clear']>=sides['measured']['front']['clear']
    return dict(totals=totals,sides=sides,pairs=pair,gate=gate,passed=all(gate.values()))
