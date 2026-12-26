"""H: 80 independent layouts, no outcome-conditioned or model-conditioned actions."""
import numpy as np
import t988_pairs as codec
from t988_pairs import balanced,load,loc,store,view,counts,STATE,SCALE,BINS,LOC,configure,prefix
from t952_trial import fixed,base,guard,read
import t990_confirm as check
OUT=codec.OUT=fixed.RUNS/'t1027_intervention'
N=codec.N=80
BINS['center'],LOC['center']=balanced(N)
ALT='379cfb85e47e5ecf3d074302b096f8dee7044bcdefe806f5ebead58791b600e1'
AXES=('drive','steer')
SPEC={'drive_a':(5,-.40,0.),'drive_b':(5,.40,0.),'early':(4,.40,0.),
      'left_minus':(4,0.,-.31),'left_plus':(4,0.,.31),'joint_minus':(4,.40,-.31),'joint_plus':(4,.40,.31)}
def policy(i):return (STATE,ALT)[(i//2)%2]
def centers():return [(f'L{i:02d}','center',dict(seed=None,sha=policy(i),fork=None)) for i in range(N)]
def perturb(cfg):
    eps=np.zeros((84,2))
    if cfg['fork'] is not None:eps[cfg['fork']]=cfg['delta']
    return eps
def schedule(d,cold=False):
    pred=OUT/'PREDICTIONS.json';p=read(pred)
    assert p['center_sha']==fixed.sha(OUT/'center/RESULT.json') and len(p['scores'])==N
    forks={};items=[]
    for i,(key,_,_) in enumerate(centers()):
        guard()
        z,a,g=load(loc('center',i))
        assert (len(a)>500 if cold else len(z['states'])>=6)
        forks[key]={}
        for arm,(k,u,w) in SPEC.items():
            forks[key][arm]=k
            items.append([key,arm,dict(seed=None,sha=policy(i),fork=k,delta=[u,w])])
    return dict(items=items,forks=forks,bins=balanced(len(items))[0],predictions=fixed.sha(pred),center_sha=p['center_sha'])
def row(key,arm,cfg,r,mu,latent,z,a,g,gap,contact,cold,q,source):
    j=cfg['fork'];goal=r['outcome']=='arrival'
    out=dict(key=key,arm=arm,goal=goal,clear=bool(goal and min(gap)>=.05),outcome=r['outcome'],
        gap=gap,steps=len(a),decisions=len(mu),contact=contact,stopped=r['stopped_hit'],source=base.pin(source))
    if j is None:
        assert arm=='center' and np.array_equal(latent,mu)
        return dict(**out,prefix={str(k):prefix(z,a,g,mu,k) for k in (4,5)},reference=mu[4:6].tolist())
    k,u,w=SPEC[arm];assert j==k==q['forks'][key][arm] and [u,w]==cfg['delta']
    expect=mu.copy();expect[k]+=[u,w]
    assert np.array_equal(expect,latent) and k<len(mu)
    ref=np.tanh(mu[k]).astype('f4')
    assert np.array_equal(np.sign(z['actions'][k]-ref),np.sign([u,w]))
    b=j*100
    before=min(float(min(g[:b+1,col])) for col in (20,21,22)) if cold else float(g[:b+1,20:23].min())
    return dict(**out,k=j,reference=ref.tolist(),mu=mu[j].tolist(),action=z['actions'][j].tolist(),
        prefix=prefix(z,a,g,mu,j),prefix_min=before)
def analyze(rows,q,cold):
    assert len(rows)==8*N
    for i,(key,_,_) in enumerate(centers()):
        c=rows[i];assert (c['key'],c['arm'])==(key,'center')
        for j,(arm,(k,u,w)) in enumerate(SPEC.items()):
            r=rows[N+7*i+j]
            assert (r['key'],r['arm'])==(key,arm) and r['k']==k
            assert r['prefix']==c['prefix'][str(k)] and r['mu']==c['reference'][k-4]
    by={a:counts([r for r in rows if r['arm']==a]) for a in ('center',*SPEC)}
    assert all(v['n']==N for v in by.values())
    return dict(totals=counts(rows),by_arm=by,support=dict(passed=True,paired=N))
def synthetic():
    assert N==80 and len(SPEC)==7
    for a,(k,u,w) in SPEC.items():
        x=perturb(dict(fork=k,delta=[u,w]))
        assert np.count_nonzero(x)==int(u!=0)+int(w!=0) and list(x[k])==[u,w]
    assert len(set(tuple(q) for q in SPEC.values()))==7
    assert set(map(len,balanced(560)[0]))=={35}
    return True
