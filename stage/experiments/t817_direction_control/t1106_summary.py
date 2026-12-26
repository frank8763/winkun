"""Summarize certified paired outcomes, preserving group and baseline denominators."""
import t1091_r1_exporter as x
import numpy as np,collections,math
from pathlib import Path
O=x.RUNS/'t1106_audit'
def stats(rows):
    return dict(n=len(rows),rear=sum(r['outcome']=='rear' for r in rows),front=sum(r['outcome']=='front' for r in rows),
        survived=sum(r['outcome']=='timeout' for r in rows),safe=sum(r['safe'] for r in rows),passed=sum(r['crossed'] for r in rows),
        past900=sum(r['outcome']!='timeout' and r['steps']>900 for r in rows),
        median_mm=float(np.median([min(r['min_mm']) for r in rows])),worst_mm=min(min(r['min_mm']) for r in rows))
def main(g):
    old,new=[x.read(O/f'{k}.json')['rows'] for k in ['multi','release']]
    src=x.read(x.RUNS/'t1105_release/score/RESULT.json')
    names=sorted({l.split('-B')[0] for l in old});assert len(names)==48
    base=[old[f'{n}-B0'] for n in names]
    arms={'0':dict(total=stats(base))}
    geom={}
    for key in ['one','multi','release']:
        data=x.read(O/f'{key}.json')['rows']
        rows=[q for q in data.values() if q['group']=='conflict']
        relevant=[q for q in rows if q['evaluated']]
        bound=[q['upper'] for q in relevant if q['upper'] is not None]
        geom[key]=dict(n=len(rows),at_crossing=len(relevant),certified=len(bound),below50=sum(v<50 for v in bound),
          range_mm=[min(bound),max(bound)],no_contact=sum(q['outcome']=='timeout' for q in rows),
          no_contact_certified=sum(q['outcome']=='timeout' and q['upper'] is not None and q['upper']<50 for q in rows),safe=sum(q['safe'] for q in rows))
    for b in range(1,9):
        curr=[new[f'{n}-B{b}'] for n in names]
        comp=([old[f'{n}-B{[0,3,4,7,8][b]}'] for n in names] if b<=4 else [new[f'{n}-B{b-2}'] for n in names] if b>=7 else base)
        def mask(a,k):return a['outcome']==k
        def diffs(pre):
            return dict(transition=dict(collections.Counter(q['outcome']+'->'+r['outcome'] for q,r in zip(pre,curr))),
                 gain=sum(not q['safe'] and r['safe'] for q,r in zip(pre,curr)),
                 loss=sum(q['safe'] and not r['safe'] for q,r in zip(pre,curr)),
                 rear_to_safe=[n for n,q,r in zip(names,pre,curr) if mask(q,'rear') and r['safe']],
                 front_to_timeout=sum(mask(q,'front') and mask(r,'timeout') for q,r in zip(pre,curr)),
                 new_collision=sum(mask(q,'timeout') and not mask(r,'timeout') for q,r in zip(pre,curr)))
        d=diffs(base);a=stats(curr);check=src['arms'][str(b)]
        assert a['safe']==check['safe'] and a['survived']==check['outcomes']['timeout'] and a['rear']==check['outcomes'].get('rear',0) and a['front']==check['outcomes'].get('front',0)
        assert a['median_mm']==check['median_min'] and d['loss']==src['vs_b0'][str(b)]['safe_loss']
        arms[str(b)]=dict(total=a,vs_base=d,paired=diffs(comp),pass_engineering=bool(not d['new_collision'] and not d['loss'] and d['rear_to_safe'] and not a['front']),
           by_group={k:stats([r for r in curr if r['group']==k]) for k in ['conflict','rear','buffer']},
           by_speed={k:stats([r for n,r in zip(names,curr) if n.endswith(k)]) for k in ['V0','V1']})
    x.write(O/'INDEPENDENT.json',dict(status='PASS_RECOMPUTATION',arms=arms,conflict=geom,
        errors={k:x.read(O/f'{k}.json')['error'] for k in ['one','multi']},source=x.sha(Path(__file__).resolve()),
        control_reuse=48,decision='NO-GO',resources=g.stats(),**x.identity(),**x.BASE))
if __name__=='__main__':
    with x.locked():main(x.Guard())
