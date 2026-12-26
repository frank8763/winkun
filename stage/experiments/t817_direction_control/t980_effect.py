"""Independent one-decision perturbations about a frozen recurrent policy."""
import math, hashlib
import numpy as np
from t979_sampling import counts
N=48
K=5
CAP=8400
ARMS=('center','a','b','c','d')
SCALE=(.40,.31)
STATE='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
def slots(n):
    bins=[[] for _ in range(16)]
    for j in range(n):
        b,k=divmod(j,16)
        bins[(k-b)%16].append(j)
    for h in (1,3,5,8,10,12,15)[:n//32]:
        bins[h].append(bins[6].pop())
    loc={j:(i,k) for i,block in enumerate(bins) for k,j in enumerate(block)}
    assert sorted(loc)==list(range(n))
    return bins,loc
BINS={};LOC={}
BINS['measure'],LOC['measure']=slots(N*len(ARMS))
def seed(i,j):
    return None if not j else 980000+4*i+j-1
def perturb(cfg):
    eps=np.zeros((84,2))
    if cfg['seed'] is not None:
        eps[K]=np.random.default_rng(cfg['seed']).normal(size=2)*SCALE
    return eps
def digest(*arrays):
    h=hashlib.sha256()
    for x in arrays:h.update(x.tobytes())
    return h.hexdigest()
def row(k,arm,cfg,r,mu,latent,z,a,g,gap,contact,cold):
    assert len(mu)>K and len(a)>100*K
    assert len(mu)==len(z['actions']) and np.array_equal(np.tanh(latent).astype('f4'),z['actions'])
    expected=np.zeros_like(mu)
    if cfg['seed'] is not None:
        rng=np.random.default_rng(cfg['seed'])
        expected[K]=[rng.standard_normal()*v for v in SCALE]
    np.testing.assert_allclose(latent-mu,expected,atol=1.e-14,rtol=0)
    assert np.array_equal(latent[:K],mu[:K]) and np.array_equal(latent[K+1:],mu[K+1:])
    b=100*K
    pre=digest(z['states'][:K+1],z['ids'][:K+1],z['actions'][:K],z['poses'][:K+1],mu[:K+1],
               a[:b],g[:b+1],z['initial'],z['goal'])
    goal=r['outcome']=='arrival'
    return dict(key=k,arm=arm,goal=goal,clear=bool(goal and min(gap)>=.05),outcome=r['outcome'],
      gap=gap,steps=len(a),decisions=len(mu),contact=contact,stopped=r['stopped_hit'],prefix=pre,
      costs=[min(1.,max(0.,1.-v/.1)) for v in gap[:2]],mu=mu[K].tolist(),latent=latent[K].tolist(),
      action=z['actions'][K].tolist(),seed=cfg['seed'],prior_gap=float(g[:b+1,20:23].min()),
      echo=[int((z['ids'][:K+1]==j).any(axis=1).sum()) for j in (0,1)],
      peak_at=[int(g[:,20+j].argmin()) for j in (0,1)])
def analyze(rows,cold):
    assert len(rows)==N*5
    data={}
    for i in range(N):
        key=f'L{i:02d}';q=[r for r in rows if r['key']==key]
        assert [r['arm'] for r in q]==list(ARMS)
        assert len({r['prefix'] for r in q})==1 and len({tuple(r['action']) for r in q})==5
        assert all(r['seed']==seed(i,j) and r['mu']==q[0]['mu'] for j,r in enumerate(q))
        assert len({r['prior_gap'] for r in q})==1
        pairs=[]
        for a,b in [(q[1],q[2]),(q[3],q[4])]:
            diff=min(a['gap'])-min(b['gap'])
            cost=max(a['costs'])-max(b['costs'])
            dz=np.array(a['latent'])-b['latent']
            grad=cost*dz/(2*np.square(SCALE))
            if cold:
                for j,s in enumerate(SCALE):
                    u=(a['latent'][j]-a['mu'][j])/s**2
                    v=(b['latent'][j]-b['mu'][j])/s**2
                    assert abs(grad[j]-.5*cost*(u-v))<1.e-12
            pairs.append(dict(switch=a['clear']!=b['clear'],goal=a['goal']!=b['goal'],
                        contact=(a['contact'] is None)!=(b['contact'] is None),
                        cm=diff*100,cost=cost,grad=grad.tolist()))
        data[key]=dict(side='front' if i%4<2 else 'rear',pairs=pairs,
            switches=sum(v['switch'] for v in pairs),swing_cm=100*(max(min(v['gap']) for v in q[1:])-min(min(v['gap']) for v in q[1:])),
            mixed=len(set(v['clear'] for v in q[1:]))>1,
            new=not q[0]['clear'] and any(v['clear'] for v in q[1:]),
            lost=q[0]['clear'] and any(not v['clear'] for v in q[1:]))
    sums={};gate={}
    for side in ('front','rear','all'):
        roots=[r for r in data.values() if side=='all' or r['side']==side]
        pairs=[p for r in roots for p in r['pairs']]
        count=dict(roots=len(roots),pairs=len(pairs),switches=sum(p['switch'] for p in pairs),
          goal=sum(p['goal'] for p in pairs),contact=sum(p['contact'] for p in pairs),
          mixed=sum(r['mixed'] for r in roots),any_pair=sum(r['switches']>0 for r in roots),
          both=sum(r['switches']==2 for r in roots),rescued=sum(r['new'] for r in roots),
          lost=sum(r['lost'] for r in roots),cm_median=float(np.median([abs(p['cm']) for p in pairs])),
          over1cm=sum(abs(p['cm'])>=1 for p in pairs),active_cost=sum(abs(p['cost'])>1e-10 for p in pairs))
        sums[side]=count
        if side!='all':
            gate[side+'_any']=count['any_pair']>=4
            gate[side+'_repeat']=count['both']>=2
            gate[side+'_rescue']=count['rescued']>=2
    gate['no_boundary']=all(r['outcome']!='boundary' for r in rows)
    gate['no_prior_violation']=all(r['prior_gap']>=.05 for r in rows)
    return dict(roots=data,totals=sums,center=counts(rows[:N]),draws=counts(rows[N:]),gate=gate,passed=all(gate.values()))
