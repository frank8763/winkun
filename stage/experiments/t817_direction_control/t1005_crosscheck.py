"""Report-only cross-check from sealed slot outputs, not a predictor or simulator."""
import json, math, statistics as stat
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve()
ROOT=HERE.parents[3]
R=ROOT/'stage/runs/t817_direction_control'
OUT=R/'t1005_signal'


def load(f):return json.loads(f.read_bytes())


def check():
    earlier=load(R/'t1004_risk_readout/estimate/RESULT.json')
    data=load(OUT/'estimate/RESULT.json')['rows']
    stats=load(OUT/'audit/RESULT.json')['summary']
    slot={role:{q['key']:q for j in range(16) for q in load(OUT/role/f'slot{j}/RESULT.json')['rows']}
          for role in ('raw','cold')}
    starts=slot['cold']
    assert len(starts)==len(data)==192
    actual=[]
    for key,x in starts.items():
        g=x['gaps']
        assert g==slot['raw'][key]['gaps']
        actual.append((key,1000*(g[0][0]-g[1][0]),1000*(g[0][1]-g[1][1])))
    out=dict(starts=len(starts),larger_front_and_smaller_rear=sum(a>0>b for k,a,b in actual),
             exceptions=[k for k,a,b in actual if not a>0>b],
             front_gap_mm=stat.median(a for k,a,b in actual),rear_gap_mm=stat.median(b for k,a,b in actual))
    for j,name in enumerate(('front','rear')):
        out[name]={}
        for cat in ('reverse','same','weak'):
            pack=[]
            for family in range(48):
                for other in range(2):
                    slow=4*family+other*(1+j)
                    fast=slow+2-j
                    ix=4*family+2*j+other
                    a,b=[starts[f'L{k:02d}'] for k in [slow,fast]]
                    dl,dr=[x['cost'][0]-x['cost'][1] for x in (a,b)]
                    group=('weak' if min(a['prefix'],b['prefix'])<.05 or min(abs(dl),abs(dr))<.01 else
                           'same' if (dl>0)==(dr>0) else 'reverse')
                    if group!=cat:continue
                    row=data[ix]
                    assert row['edge']==ix and row['keys']==[a['key'],b['key']] and row['group']==cat
                    n=[[frame.count(j) for frame in x['ids']] for x in (a,b)]
                    assert row['hits']==n and all(min(u)>0 for u in n)
                    keys=[{(k,t) for k in range(1,5) for t,v in enumerate(x['ids'][k]) if v==j} for x in (a,b)]
                    switched=bool(keys[0].symmetric_difference(keys[1]))
                    assert switched==row['switched']
                    for m,prev in [('head','history'),('bounded','bounded')]:
                        v,w=[earlier['values'][name][prev][k] for k in [slow,fast]]
                        assert math.isclose((w-v)/2,row[m]['pred'],abs_tol=1e-11)
                        assert row[m]['both']==(v*dl>0 and w*dr>0)
                        if cat=='reverse':assert row[m]['near_zero']==(abs(w-v)<.01*abs(dr-dl))
                    assert math.isclose(sum(row['parts'].values()),row['head']['pred'],abs_tol=1e-11)
                    assert math.isclose(sum(row['components']),row['head']['pred'],abs_tol=1e-11)
                    if cat=='reverse':assert dl<0<dr
                    pack.append(row)
            q=stats[name][cat]['all']
            assert q['ids']==[r['edge'] for r in pack] and len(pack)==q['n']
            assert sum(x['head']['both'] for x in pack)==q['head']['both']
            assert sum(x['bounded']['both'] for x in pack)==q['bounded']['both']
            assert sum(x['near_outside'] for x in pack)==2*j*len(pack)
            assert q['limiter_switch']==sum(sum(x['limiter'][0])!=sum(x['limiter'][1]) for x in pack)
            ratios={}
            for w in (False,True):
                u=[x for x in pack if x['switched']==w]
                if not u or cat=='weak':continue
                g=stats[name][cat]['switched_'+str(w)]
                assert len(u)==g['n'] and sum(x['head']['near_zero'] for x in u)==g['head']['weak']
                assert sum(x['head']['both'] for x in u)==g['head']['both']
                energy=sum(x['head']['pred']**2 for x in u)/sum(x['head']['pred']**2 for x in pack)
                assert abs(energy-g['head']['energy']/q['head']['energy'])<1e-9
                ratios[str(w)]=dict(n=len(u),share=energy,median_ratio=stat.median(abs(x['head']['pred']/x['target']) for x in u))
            out[name][cat]=dict(n=len(pack),registered=ratios,hit_count=dict(Counter(v[-1] for x in pack for v in x['hits'])),
                positive=sum(x['target']>0 for x in pack),negative=sum(x['target']<0 for x in pack))
    return out


if __name__=='__main__':print(json.dumps(check(),indent=2))
