"""Read-only stress test of the horizon interpretation. No change to the 0.6 s endpoint."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip,json,math
import t1091_r1_exporter as x
O=x.RUNS/'t1098_readout'
def main(g):
    rows=[json.loads(l) for l in (O/'preflight/manifest.jsonl').open()]
    r={v['row_hash']:v for v in rows}
    p=x.read(O/'score/PREDICTIONS.json')
    z=x.read(O/'risk/CALIBRATION.json')['q95']
    surface={}
    for i,k in enumerate(p['riskkeys']):
        mu,sd=[v[i] for v in p['risk'][:2]]
        surface[k]=min(a-z*b for a,b in zip(mu,sd))
    report={}
    for key in ['TRAIN','CALIBRATION','DEVELOPMENT']:
        counts=Counter()
        roots=defaultdict(dict)
        detail=[]
        for v in rows:
            if v['split']!=key or v['decision_index']!=5:continue
            g.check()
            path=next(x.ROOT/k for k in v['source'] if k.endswith('.gz'))
            assert x.sha(path)==v['source'][str(path.relative_to(x.ROOT))]
            with gzip.open(path,'rt') as f:
                ticks=[json.loads(l) for i,l in enumerate(f) if i>=500]
            label=v['label']
            assert ticks[-1]['status']==label['end'] and len(ticks)+500==label['end_step']
            first=next((t['step'] for t in ticks if min(t['gap'])<.05),None)
            full=label['full']
            ok=full and min(label['front_mm'],label['rear_mm'])>=50
            assert ok==(first is None or first>800)
            assert (label['y']==1)==(ticks[-1]['status']=='collision' and ticks[-1]['step']<=800)
            endok=first is None and len(ticks)==400
            late=ticks[-1]['status']=='collision' and not label['y']
            counts['starts_x_actions']+=1
            counts['at_least_50mm_for_300_ticks']+=int(ok)
            counts['at_least_50mm_for_400_ticks']+=int(endok)
            counts['contacts_after_300']+=int(late)
            counts['late_contacts_who_were_above_line']+=int(ok and late)
            roots[v['start_id']][v['branch']]=[ok,endok,ticks[-1]['status']=='collision']
            if key=='DEVELOPMENT':
                allow=surface[v['row_hash']]>=50.
                counts['permitted']+=int(allow)
                counts['permitted_but_breach_300']+=int(allow and not ok)
                counts['permitted_but_breach_by_400']+=int(allow and not endok)
                counts['permitted_but_collision_by_400']+=int(allow and ticks[-1]['status']=='collision')
                if allow and not endok:detail.append(dict(episode=v['episode_id'],first_below=first,lower_mm=surface[v['row_hash']],end=ticks[-1]['status']))
        for k,txt in enumerate(['50mm_300','50mm_400','collision_terminal']):
            counts['mixed_'+txt]=sum(len(set(a[k] for a in d.values()))>1 for d in roots.values())
        assert all(len(v)==9 for v in roots.values())
        report[key]=dict(starts=len(roots),counts=counts,development_only_cases=detail)
    x.write(O/'HORIZON.json',dict(post_hoc=True,description='From step 500. 300 vs 400 observed ticks, not a goal. No event-free truncation extrapolated beyond step 900.',
            rows=report,source=x.sha(Path(__file__)),score=x.sha(O/'score/PREDICTIONS.json'),resources=g.stats(),**x.BASE))
    for k,d in report.items():print(k,d['counts'])
if __name__=='__main__':
    with x.locked():main(x.Guard())
