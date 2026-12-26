"""Training-only timing. The event calculation accepts only current and previous range packets."""
import math
import numpy as np
import t980_effect as old
from t917_risk import UV
from t952_trial import fixed,base,read,guard
from t980_effect import STATE,SCALE,counts
ROOT=fixed.RUNS/'t980_local'
N=48
LOC={};BINS={}
GROUP=('fixed','yoked','event')
def original(i,a=0):
    slot,j=old.LOC['measure'][i+48*a]
    return ROOT/'measure'/f'slot{slot}'/str(j)
def detect(ranges,cold=False):
    if cold:
        ds=[]
        for i,r in enumerate(ranges):
            d=min(math.hypot(max(0,abs(.48+6*float(w)*u)-.43),max(0,abs(6*float(w)*v)-.305)) for w,(u,v) in zip(r,UV,strict=True))
            ds.append(d)
            if i>=2 and d<=.43 and ds[i-2]-d>=.02 and d-(ds[i-2]-d)/.4<=.10:return i
        return None
    pts=ranges.astype('f8')[:,:,None]*6*UV+[.48,0.]
    d=np.linalg.norm(np.maximum(0,abs(pts)-[.43,.305]),axis=2).min(1)
    drop=d[:-2]-d[2:]
    hit=np.flatnonzero((d[2:]<=.43)&(drop>=.02)&(d[2:]-2.5*drop<=.10))
    return int(hit[0]+2) if hit.size else None
def synthetic():
    rays=np.ones((8,48));rays[:,23]=np.linspace(.68,.05,8)/6
    for q in (rays,rays[::-1],np.ones_like(rays)):
        k=detect(q);assert k==detect(q,True)
        if k is not None:
            assert detect(q[:k]) is None and detect(q[:k+1])==k
    assert detect(rays) is not None and detect(rays[::-1]) is None
    return True
def schedule(cold=False):
    events=[];lens=[]
    for i in range(48):
        with np.load(original(i)/'trace.npz',allow_pickle=False) as tr:rays=tr['states'][:,:48]
        k=detect(rays,cold);events.append(k);lens.append(len(rays))
        if k is not None:assert detect(rays[:k+1],not cold)==k and detect(rays[:k],not cold) is None
    items=[];table=[]
    for i,k in enumerate(events):
        slots={};seen={5:'fixed'}
        for group,t in zip(GROUP,[5,events[(i+4)%48],k]):
            state='absent' if t is None else 'ended' if t>=lens[i] else 'observed'
            if state=='observed' and t not in seen:
                seen[t]=len(items)
                for a in (1,2):
                    items.append([f'L{i:02d}',old.ARMS[a],dict(sha=STATE,seed=old.seed(i,a),fork=t)])
            slots[group]=dict(k=t,status=state,source=seen.get(t))
        table.append(slots)
    bins,loc=old.slots(len(items))
    return dict(items=items,table=table,slots={'measure':bins})
def configure(q):
    global N
    N=len(set(k for k,a,c in q['items']))
    BINS.update(q['slots']);LOC['measure']={j:(i,k) for i,b in enumerate(BINS['measure']) for k,j in enumerate(b)}
    assert len(LOC['measure'])==len(q['items'])<=192
def perturb(cfg):
    eps=np.zeros((84,2))
    if cfg['seed'] is not None:eps[cfg['fork']]=np.random.default_rng(cfg['seed']).normal(size=2)*SCALE
    return eps
def row(k,arm,cfg,r,mu,latent,z,a,g,gap,contact,cold):
    i=int(k[1:]);j=cfg['fork'];b=100*j;root=original(i)
    assert j>=2 and j!=5 and j<len(mu)
    assert cfg['seed']==old.seed(i,old.ARMS.index(arm))
    target=np.zeros_like(mu)
    target[j]=np.random.default_rng(cfg['seed']).standard_normal(2)*SCALE
    np.testing.assert_allclose(latent-mu,target,atol=1e-14,rtol=0)
    with np.load(root/'trace.npz',allow_pickle=False) as c:
        for name in ('states','ids','poses','actions'):
            n=j+int(name!='actions')
            assert np.array_equal(z[name][:n],c[name][:n])
        assert np.array_equal(np.tanh(mu[j]).astype('f4'),c['actions'][j])
        assert np.array_equal(z['initial'],c['initial']) and np.array_equal(z['goal'],c['goal'])
    assert np.array_equal(np.fromfile(root/'physics.f64','<f8',count=b*17).reshape(b,17),a[:b])
    assert np.array_equal(np.load(root/'geometry.npy',mmap_mode='r',allow_pickle=False)[:b+1],g[:b+1])
    goal=r['outcome']=='arrival'
    return dict(key=k,arm=arm,goal=goal,clear=bool(goal and min(gap)>=.05),outcome=r['outcome'],
        gap=gap,steps=len(a),decisions=len(mu),contact=contact,stopped=r['stopped_hit'],fork=j,
        costs=[min(1.,max(0.,1.-v/.1)) for v in gap[:2]],mu=mu[j].tolist(),latent=latent[j].tolist(),
        action=z['actions'][j].tolist(),seed=cfg['seed'],prior_gap=float(g[:b+1,20:23].min()))
def evidence(q,rows,cold):
    hist=read(ROOT/'score/RESULT.json')['rows'];groups={}
    for group in GROUP:
        by=[]
        for i,rec in enumerate(q['table']):
            guard();c=hist[i];sel=rec[group];j=sel['k'];src=sel['source']
            r=dict(**sel,key=c['key'],side='front' if i%4<2 else 'rear',center=c['clear'],rescue=False,harm=False,
                   switch=False,active=False,late=False,alarm='none',early_contact=False)
            if src is None:
                r['early_contact']=c['contact'] is not None
            else:
                u,v=[hist[48*l+i] for l in (1,2)] if src=='fixed' else rows[src:src+2]
                assert u['key']==v['key']==c['key'] and u['arm']=='a' and v['arm']=='b' and u['mu']==v['mu']
                assert u.get('fork',5)==v.get('fork',5)==j and u['prior_gap']==v['prior_gap']
                r.update(rescue=not c['clear'] and (u['clear'] or v['clear']),harm=c['clear'] and not (u['clear'] and v['clear']),
                    switch=u['clear']!=v['clear'],active=abs(max(u['costs'])-max(v['costs']))>1e-10,
                    late=u['prior_gap']<.05,clear_count=int(u['clear'])+int(v['clear']),both_actions=[u['outcome'],v['outcome']])
                g=np.load(original(i)/'geometry.npy',allow_pickle=False,mmap_mode='r')
                dist=g[100*j:100*j+501,20:23].min(1)
                hit=(any(x<=.10 for x in dist) if cold else dist.min()<=.10) or (len(dist)<501 and c['contact'] is not None)
                r['alarm']='inside' if dist[0]<=.10 else 'hit' if hit else 'short' if len(dist)<501 else 'false'
            by.append(r)
        def stats(records):
            return dict(n=len(records),**{k:sum(x[k] for x in records) for k in ('rescue','harm','switch','active','late','early_contact')},
                 **{k:sum(x['status']==k for x in records) for k in ('absent','ended','observed')},
                 **{k:sum(x['alarm']==k for x in records) for k in ('inside','hit','short','false')})
        groups[group]=dict(rows=by,all=stats(by),front=stats([r for r in by if r['side']=='front']),rear=stats([r for r in by if r['side']=='rear']))
    x=groups['event']
    verdict=all(x['all']['rescue']>groups[g]['all']['rescue'] and x['all']['harm']<=groups[g]['all']['harm'] for g in GROUP[:2])
    support=all(v[k]['observed']>=12 and v[k]['active']>=1 for v in groups.values() for k in ('front','rear'))
    return dict(groups=groups,passed=verdict and all(x[k]['rescue'] for k in ('front','rear')),
        fit_eligible=support and not counts(rows)['boundary'] and not any(r['outcome']=='boundary' for r in hist[:144]))
