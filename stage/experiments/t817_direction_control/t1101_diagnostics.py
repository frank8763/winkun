"""Descriptive support and timing sensitivity. No additional policy ranking or fitting."""
from pathlib import Path
import json,math,itertools,collections,gzip
import numpy as np
import t1091_r1_exporter as x
S=x.RUNS/'t1100_timing'
O=x.RUNS/'t1101_contrast'
P=x.RUNS/'t1098_readout/preflight'
def sign(v):return 0 if abs(v)<=1.e-10 else int(math.copysign(1,v))
def main(g):
    cases=x.read(O/'CASES.json');aud=x.read(O/'INDEPENDENT.json')
    assert x.sha(O/'CASES.json')==aud['inputs']['CASES.json']
    names=sorted(x.read(S/'REGISTRATION.json')['cards'])
    contract=x.read(P/'support_contract.json')
    tr=[r for r in map(json.loads,(P/'manifest.jsonl').open()) if r['split']=='TRAIN' and r['label']['full']]
    aa=sorted({tuple(r['action_normalized']) for r in tr})
    near=sorted(min(math.dist(a,b) for b in aa if b!=a) for a in aa)
    bound=near[math.ceil(len(aa)*.95)-1]
    assert abs(bound-contract['d_max'])<1.e-12
    def case(n,b):return cases[f'{n}-B{b}']
    def arm(b):return [case(n,b) for n in names]
    actions=[]
    for b in range(1,5):
        a=arm(b)[0]['action']
        assert all(r['action']==a for r in arm(b)+arm(b+4))
        d=min(math.dist(a,t) for t in aa)
        actions.append(dict(command=a,distance=d,in_range=d<=bound))
    obs={}
    for b in [1,5]:
        ar=arm(b)
        z=np.array([r['feature'] for r in ar])
        train=np.array([r['feature'] for r in tr if r['decision_index']==5])
        known=np.array([r['feature'] for r in map(json.loads,(P/'manifest.jsonl').open()) if r['split']=='TRAIN' and r['decision_index']==5])
        obs[b]={}
        for i in [4,7,10,13,15]:
            low,high=known[:,i].min(),known[:,i].max()
            obs[b][int(i)]=dict(train_range=[low,high],new_range=[z[:,i].min(),z[:,i].max()],
                         outside=int(np.sum((z[:,i]<low)|(z[:,i]>high))))
        obs[b]['rear_speed_both_ordered']=sum(float(u)<float(v) for u,v in zip(z[::2,13],z[1::2,13]))
        obs[b]['no_two_ray_contact_last']=sum(r['rear_rays'][-1]<2 for r in ar)
        obs[b]['has_prior_two_ray']=sum(any(k>=2 for k in r['rear_rays'][:-1]) for r in ar)
    contrasts={}; attributes={}
    for a,b in [(1,5),(2,6),(3,7),(4,8),(9,12),(10,13),(11,14)]:
        z=collections.Counter()
        for n in names:
            u,v=case(n,a),case(n,b)
            z[v['outcome']+'->'+u['outcome']]+=1
            if u['outcome']==v['outcome']=='timeout':
                z['early_higher_min']+=int(min(u['min_mm'])>min(v['min_mm']))
                z['early_rear_higher']+=int(u['min_mm'][1]>v['min_mm'][1])
        contrasts[f'{a}-{b}']=dict(z)
    for i in range(15):
        coll=[r for r in arm(i) if r['outcome']!='timeout']
        saved=[r for r in arm(i) if r['outcome']=='timeout' and case(r['name'],0)['outcome']=='rear']
        near=[r for r in arm(i) if r['outcome']=='timeout' and not r['safe']]
        attrs=dict(before_or_at_900=sum(r['steps']<=900 for r in coll),after_900=sum(r['steps']>900 for r in coll),
          posterior_front=sum(r['steps']>900 and r['outcome']=='front' for r in coll),
          posterior_rear=sum(r['steps']>900 and r['outcome']=='rear' for r in coll),under_50=len(near),
          saved_range_mm=([min(min(r['min_mm']) for r in saved),max(min(r['min_mm']) for r in saved)] if saved else None),
          saved_median_mm=(float(np.median([min(r['min_mm']) for r in saved])) if saved else None))
        attributes[i]=attrs
    extremes={}
    for b,what in [(1,'one_early'),(5,'one_late'),(9,'five_early'),(12,'five_late')]:
        ids=list(range(b,b+(4 if b<9 else 3)))
        z=collections.Counter()
        for n in names:
            c0=case(n,0);r=[case(n,i) for i in ids]
            if c0['outcome']=='rear':
                z['base_rear']+=1
                z['any_timeout']+=int(any(t['outcome']=='timeout' for t in r))
                z['any_50']+=int(any(t['safe'] for t in r))
                z['any_passed']+=int(any(t['clear'] for t in r))
            z['any_50_all']+=int(any(t['safe'] for t in r))
            z['any_50_including_B0']+=int(any(t['safe'] for t in r+[c0]))
        for n in names[::2]:
            for k,test in [('safe','safe'),('survive','clear')]:
                sets=[set(i for i in ids if case(t,i)[test]) for t in [n,n[:-1]+'1']]
                z[k+'_unique_exchange']+=int(all(len(v)==1 for v in sets) and sets[0]!=sets[1])
                z[k+'_set_changed']+=int(sets[0]!=sets[1])
        extremes[what]=dict(z)
    # Compare the same fixed actions under both speeds, including the minimum-margin trade-off.
    flips={}
    for first in (1,5):
        z=collections.Counter()
        for n in names[::2]:
            for i,j in itertools.combinations(range(first,first+4),2):
                pairs=[[case(k,b) for b in [i,j]] for k in [n,n[:-1]+'1']]
                short=[sign(u['short']-v['short']) for u,v in pairs]
                full=[sign(u['full_return']-v['full_return']) for u,v in pairs]
                k=('short_flip' if short[0]*short[1]<0 else 'short_same')+('_long_flip' if full[0]*full[1]<0 else '_long_same')
                z[k]+=1
                if full[0]*full[1]<0:
                    for model in ('additive','direct','split'):
                        z['short_pred_matches_long_flip_'+model]+=int(all(sign(u['pred'][model]-v['pred'][model])==d for (u,v),d in zip(pairs,full)))
        flips[first]=dict(z)
    x.write(O/'DIAGNOSTICS.json',dict(support=dict(bound=bound,unique=len(aa),actions=actions),observability=obs,early_vs_late=contrasts,
         endpoints=attributes,oracle=extremes,horizon=flips,source=x.sha(Path(__file__).resolve()),resources=g.stats(),actor_updates=0))
if __name__=='__main__':
    with x.locked():main(x.Guard())
