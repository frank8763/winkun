"""Paired denominators and whole-layout uncertainty; no fitted thresholds."""
from collections import Counter
import math
import numpy as np
from t1005_signal import SIDE,NAMES,EPS


def quant(v,p,cold):
    if not len(v):return None
    if not cold:return float(np.quantile(v,p))
    a=sorted(v);i=p*(len(a)-1);lo=int(i)
    return float(a[lo]+(i-lo)*(a[math.ceil(i)]-a[lo]))


def scores(rows,cold):
    n=len(rows)
    def med(v):return quant(v,.5,cold)
    def total(key):return sum(int(x[key]) for x in rows)
    d=dict(n=n,layouts=len({r['family'] for r in rows}),ids=[r['edge'] for r in rows])
    if not n:return d
    for k in ['now_both','past_both','outside_now','near_outside','near_seen','switched','trade','wide_time',
              'limiter_switch','target_always_limits']:
        d[k]=total(k)
    d.update(median_hits=med([v[-1] for r in rows for v in r['hits']]),
             near_time=med([v for r in rows for v in r['near_seconds']]),
             timing=med([abs(r['timing']) for r in rows]),
             truth=med([abs(r['target']) for r in rows]),
             target_hit_frames=Counter(sum(t>0 for t in v) for r in rows for v in r['hits']))
    d['target_hit_frames']={str(k):v for k,v in d['target_hit_frames'].items()}
    for k in ('common_med_m','common_max_m','history_max_m','now_max_m'):
        d[k]=med([r[k] for r in rows if r[k] is not None])
    d['layers']={k:med([r['layer'][k] for r in rows]) for k in rows[0]['layer']}
    d['parts']={k:med([abs(r['parts'][k]) for r in rows]) for k in rows[0]['parts']}
    d['interaction']=med([abs(r['components'][1]) for r in rows])
    d['others']=med([abs(math.fsum(r['components'][i] for i in (0,2,3))) for r in rows])
    d['shrunk_last']=sum(r['layer']['history_h']<r['layer']['h08'] for r in rows)
    d['retention']=med([r['layer']['history_h']/r['layer']['h08'] for r in rows if r['layer']['h08']>EPS])
    for name in ('head','bounded'):
        y=[r['target'] for r in rows];v=[r[name]['pred'] for r in rows]
        err=[abs(x-t) for x,t in zip(v,y)]
        h=Counter()
        for t,r in zip(err,rows):h[r['family']]+=t*t
        d[name]=dict(both=sum(x[name]['both'] for x in rows),direction=sum(x[name]['correct'] for x in rows),
            weak=sum(x[name]['near_zero'] is True for x in rows),not_defined=sum(x[name]['near_zero'] is None for x in rows),
            med=med(list(map(abs,v))),offset=med([abs(x[name]['bias']) for x in rows]),
            bias_larger=sum(abs(x[name]['bias'])>abs(x[name]['pred']) for x in rows),
            mae=math.fsum(err)/n,mederr=med(err),p95=quant(err,.95,cold),maximum=max(err),
            max_share=max(h.values())/math.fsum(h.values()) if sum(h.values())>EPS else None,
            median_fraction=med(list(map(abs,v)))/d['truth'] if d['truth']>EPS else None,
            energy=math.fsum(z*z for z in v))
    for k,u,v in [('kept',1,1),('lost',1,0),('gained',0,1)]:
        d[k]=[x['edge'] for x in rows if x['head']['both']==u and x['bounded']['both']==v]
    return d


def interval(rows,delta,draws,cold):
    if not rows:return None
    ids=np.array([x['family'] for x in rows])
    if cold:
        count=np.array([sum(ids==j) for j in range(48)])
        sums=np.array([math.fsum(z for r,z in zip(rows,delta) if r['family']==j) for j in range(48)])
        hits=np.stack([np.bincount(draw,minlength=48) for draw in draws])
        a=hits@sums;b=hits@count
    else:
        a=np.bincount(ids,weights=delta,minlength=48)[draws].sum(1)
        b=np.bincount(ids,minlength=48)[draws].sum(1)
    vals=a[b>0]/b[b>0]
    return [quant(vals,p,cold) for p in (.025,.975)]


def probes(rows,cold,draws):
    result={}
    for task in ('timing','risk'):
        for name in (*NAMES,*(('mean','geometry') if task=='timing' else ('head','bounded'))):
            key=task+'_'+name
            sub=[r for r in rows if name!='geometry' or r['geometry'] is not None]
            if not sub:
                result[key]={'n':0};continue
            truth=[r['timing' if task=='timing' else 'target'] for r in sub]
            ref=[r['timing_probe']['mean'] if task=='timing' else r['head']['pred'] for r in sub]
            vals=[(r[name]['pred'] if name in ('head','bounded') else r['geometry'] if name=='geometry'
                   else r[task+'_probe'][name]) for r in sub]
            dif=[abs(y-z) for y,z in zip(truth,vals)]
            base=[abs(y-z) for y,z in zip(truth,ref)]
            delta=np.subtract(dif,base)
            n=len(sub);sse=Counter()
            for x,r in zip(dif,sub):sse[r['family']]+=x*x
            med=quant(list(map(abs,truth)),.5,cold)
            result[key]=dict(n=n,layouts=len(sse),correct=sum(v*y>0 and abs(v)>EPS for y,v in zip(truth,vals)),
                         median_abs=quant(list(map(abs,vals)),.5,cold),truth=med,
                         mae=math.fsum(dif)/n,ref_mae=math.fsum(base)/n,median_error=quant(dif,.5,cold),
                         p95=quant(dif,.95,cold),maximum=max(dif),rmse=math.sqrt(math.fsum(x*x for x in dif)/n),
                         max_share=max(sse.values())/math.fsum(sse.values()) if math.fsum(sse.values())>EPS else None,
                         ci=interval(sub,delta,draws,cold))
    return result


def summarize(rows,cold,guard):
    assert [x['edge'] for x in rows]==list(range(192))
    draws=np.random.default_rng(2026121606).integers(0,48,size=(2000,48))
    result={}
    for side in SIDE:
        selection=[x for x in rows if x['side']==side]
        assert len(selection)==96
        groups={'all':selection}
        for group in ('reverse','same','weak'):
            groups[group]=[r for r in selection if r['group']==group]
        result[side]={}
        for group,sub in groups.items():
            guard()
            data={'all':scores(sub,cold)}
            if group!='weak':data['probes']=probes(sub,cold,draws)
            if group in ('reverse','same'):
                for k,vs in [('vis',('wide','sparse','lost','unseen')),('trade',(True,False)),
                             ('wide_time',(True,False)),('switched',(True,False)),('limiter_switch',(True,False))]:
                    for v in vs:
                        data[k+'_'+str(v)]=scores([r for r in sub if r[k]==v],cold)
                for value in (True,False):
                    for trade in (True,False):
                        data[f'switch_{value}_trade_{trade}']=scores([r for r in sub if r['switched']==value and r['trade']==trade],cold)
                for value in (True,False):
                    q=[r for r in sub if r['head']['near_zero'] is value]
                    data['tiny_'+str(value)]=scores(q,cold)
                data['unswitched_probes']=probes([r for r in sub if not r['switched']],cold,draws)
            result[side][group]=data
    return result
