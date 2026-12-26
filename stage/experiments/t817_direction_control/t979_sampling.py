"""T979. Paired rear-exposure sampling. No simulator, optimizer or policy at import."""
import math
import numpy as np
from unittest.mock import patch
import t978_policy as net
def counts(rows):
    out=dict(n=len(rows),arrival=0,collision=0,boundary=0,timeout=0,clear=0,front=0,rear=0,stopped=0,steps=0,decisions=0)
    for r in rows:
        out[r['outcome']]+=1
        for name in ('clear','stopped','steps','decisions'):out[name]+=int(r[name])
        if r['contact'] is not None:out[('front','rear')[r['contact']]]+=1
    assert out['n']==sum(out[k] for k in ('arrival','collision','boundary','timeout'))
    assert out['collision']==out['front']+out['rear']
    return out


MODES=('reward','remaining')
SETS=('ordinary','paired')
ARMS=('initial',)+tuple(f'{x}_{y}' for x in SETS for y in MODES)
TARGET=ARMS[-1]
REAR=tuple(i for i in range(16) if i%4>=2)
def slots(total):
    # Measurement supervisor shares logical CPU 14. Assign it fewer episodes.
    bins=[[] for _ in range(16)]
    for j in range(total):
        b,k=divmod(j,16);bins[(k-b)%16].append(j)
    for h in [1,3,5,8,10][:total//32]:
        bins[h].append(bins[6].pop())
    order={j:(i,k) for i,block in enumerate(bins) for k,j in enumerate(block)}
    assert sorted(order)==list(range(total))
    return bins,order
BINS={};LOC={}
for phase,n in [('train',96),('test',160)]:BINS[phase],LOC[phase]=slots(n)
def train_order():
    # Both datasets share the exact 32 front-tight trajectories.
    return [(f'{prefix}{i:02d}',j,i) for j in range(4) for prefix in ('F','P')
            for i in (range(16) if prefix=='F' else REAR)]
def subrows(group):
    assert group in SETS
    order=train_order()
    return [order.index((f'{"P" if group=="paired" and i in REAR else "F"}{i:02d}',j,i))
            for j in range(4) for i in range(16)]

def coverage(rows):
    assert len(rows)==64
    sides=[]
    for k in [0,1]:
        tracks=[r for r in rows if r['gap'][k]<.05]
        per=[rows[i::16] for i in range(16)]
        mixed=[g[0]['key'] for g in per if min(r['gap'][k] for r in g)<.05<=max(r['gap'][k] for r in g)]
        solved=[g[0]['key'] for g in per if any(r['clear'] for r in g) and any(r['gap'][k]<.05 for r in g)]
        sides.append(dict(roots=sorted(set(r['key'] for r in tracks)),unsafe=len(tracks),
                          contacts=sum(r['contact']==k for r in rows),mixed=mixed,with_clear=solved))
    return dict(physical=counts(rows),front=sides[0],rear=sides[1])

def fit(T,traces,labels,guard,cold):
    assert len(traces)==len(labels)==96
    models={};support={}
    for group in SETS:
        ix=subrows(group)
        subset=[labels[i] for i in ix]
        assert len(set(r['key'] for r in subset))==16
        for i,r in enumerate(subset):
            assert r['key']==subset[i%16]['key'] and r['arm']==f'draw{i//16}'
        support[group]=coverage(subset)
        with patch.object(net,'MODES',MODES):
            out=net.train(T,[traces[i] for i in ix],subset,guard,cold=cold)
        for mode in MODES:models[group+'_'+mode]=out[mode]
    assert tuple(models)==ARMS[1:]
    return models,support

def analyze(labels,support,cold):
    assert len(labels)==160
    q={arm:{r['key']:r for r in labels if r['arm']==arm} for arm in ARMS}
    keys=[f'H{i:02d}' for i in range(32)]
    assert all(sorted(rows)==keys for rows in q.values())
    total={arm:counts(rows.values()) for arm,rows in q.items()}
    sides={arm:{name:counts([rows[k] for j,k in enumerate(keys) if j%4//2==idx])
                for idx,name in enumerate(('front','rear'))} for arm,rows in q.items()}
    # Resample whole roots within each pre-specified side stratum.
    rng=np.random.default_rng(979)
    draws=np.hstack([np.flatnonzero(np.arange(32)%4//2==z)[rng.integers(0,16,(10000,16))] for z in (0,1)])
    comparisons={}
    def delta(a,b,f):
        return np.array([int(q[a][k][f])-int(q[b][k][f]) for k in keys])
    def ci(x):return np.percentile(x[draws].sum(1)*100/32,[2.5,97.5]).tolist()
    for arm in ARMS[:-1]:
        details={}
        for f in ('goal','clear'):
            v=delta(TARGET,arm,f)
            new=[k for k,x in zip(keys,v) if x==1];lost=[k for k,x in zip(keys,v) if x==-1]
            if cold:
                via=np.isin(draws,[keys.index(k) for k in new]).sum(1)-np.isin(draws,[keys.index(k) for k in lost]).sum(1)
                assert np.array_equal(via,v[draws].sum(1))
            details[f]=dict(new=new,lost=lost,retained=sum(q[TARGET][k][f] and q[arm][k][f] for k in keys),
                gain=int(v.sum()),ci_pp=ci(v))
        common=[(q[TARGET][k]['steps']-q[arm][k]['steps'])*.002 for k in keys if q[TARGET][k]['goal'] and q[arm][k]['goal']]
        details['median_common_seconds']=float(np.median(common)) if common else None
        details['no_harm']=all(total[TARGET][k]<=total[arm][k] for k in ('collision','front','rear','stopped','timeout','boundary'))
        comparisons[arm]=details
    interaction={}
    for field in ['goal','clear']:
        x=delta(TARGET,'ordinary_remaining',field)-delta('paired_reward','ordinary_reward',field)
        interaction[field]=dict(net=int(x.sum()),ci_pp=ci(x))
    a,b=[support[g]['rear'] for g in SETS]
    gate=dict(rear_coverage=len(b['roots'])>len(a['roots']) and len(b['roots'])>=4,
              rear_contrast=len(b['mixed'])>=2,boundaries_zero=all(t['boundary']==0 for t in total.values()))
    for arm in ['ordinary_remaining','paired_reward','initial']:
        h=comparisons[arm]
        gate[arm+'_retain']=not h['goal']['lost'] and not h['clear']['lost']
        gate[arm+'_no_harm']=h['no_harm']
        gate[arm+'_gain']=h['clear']['gain']>0 and h['goal']['gain']>=0
    for arm in ['ordinary_remaining','paired_reward']:
        gate[arm+'_lower']=comparisons[arm]['clear']['ci_pp'][0]>0
    gate['front_preserved']=sides[TARGET]['front']['clear']>=sides['ordinary_remaining']['front']['clear']
    gate['rear_gain']=sides[TARGET]['rear']['clear']>sides['ordinary_remaining']['rear']['clear']
    return dict(total=total,sides=sides,pairs=comparisons,interaction=interaction,gate=gate,passed=all(gate.values()))
