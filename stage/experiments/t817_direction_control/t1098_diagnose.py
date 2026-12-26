"""Post-hoc localization only. Do not retrain, reclassify a timeout or change a gate."""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import json,math,gzip,hashlib,statistics
import t1091_r1_exporter as x
O=x.RUNS/'t1098_readout'
S=x.RUNS/'t1097_returns'
def run(g):
    audit=x.read(O/'INDEPENDENT.json')
    assert audit['status']=='PASS_RECOMPUTATION'
    data=[json.loads(line) for line in (O/'preflight/manifest.jsonl').open()]
    T={r['row_hash']:r for r in data}
    pred=x.read(O/'score/PREDICTIONS.json')
    q=dict(zip(pred['qkeys'],pred['q']))
    p={T[k]['episode_id']:1-a[0] for k,a in zip(pred['riskkeys'],pred['risk'][2]) if T[k]['decision_index']==6}
    support=x.read(O/'preflight/support_contract.json')
    result={}
    joined={}
    for split in ['TRAIN','CALIBRATION','DEVELOPMENT']:
        roots=defaultdict(list)
        for r in data:
            if r['split']==split and r['decision_index']==5:roots[r['start_id']].append(r)
        mixed={};duplicates=defaultdict(Counter);stats=Counter();cross=Counter();local=Counter()
        for name,arms in roots.items():
            g.check()
            assert len(arms)==9
            mixed_now=len({r['label']['end'] for r in arms})>1
            assert len({r['label']['cause'] for r in arms})==1
            for r in arms:
                r['inside']=min(math.dist(a,r['action_normalized']) for a in support['train_actions'])<=support['d_max']
                stats['outside_B'+str(r['branch'])]+=int(not r['inside'])
            if mixed_now:
                mixed[name]=Counter(r['label']['end'] for r in arms)
                if split=='DEVELOPMENT':
                    for r in arms:
                        f=next(x.ROOT/k for k in r['source'] if k.endswith('.gz'))
                        with gzip.open(f,'rt') as fp:t=list(map(json.loads,fp))
                        end=t[-1]
                        assert r['label']['rtg']-math.fsum(a['reward'] for a in t[500:])<1.e-9
                        joined[r['episode_id']]=dict(action=r['action_normalized'],inside=r['inside'],G=r['label']['rtg'],predicted=q[r['row_hash']],
                          terminal=end['status'],step=end['step'],contact=end['contact'],gap_t800_mm=1000*t[799]['gap'][1],
                          rear_min_t501_800_mm=1000*min(z['gap'][1] for z in t[500:800]),final_rear_mm=end['gap'][1]*1000,
                          min_to_end_mm=min(min(z['gap']) for z in t[500:])*1000,first_below_rear_step=next((z['step'] for z in t if z['gap'][1]<.05),None),
                          prob_from_t600=p[r['episode_id']],penalty=math.fsum(a['terms'][5] for a in t[500:]))
            for a,b in combinations(arms,2):
                delta=a['label']['rtg']-b['label']['rtg']
                if abs(delta)<=1e-10:continue
                u,v=tuple(a['action_normalized']),tuple(b['action_normalized'])
                duplicates[tuple(sorted([u,v]))][(u>v)==(delta>0)]+=1
                diff=a['label']['end']!=b['label']['end']
                stats['all']+=1
                stats['different_terminal']+=int(diff)
                if split!='DEVELOPMENT':continue
                order=q[a['row_hash']]-q[b['row_hash']]
                ok=int(order*delta>0)
                for label in ['in' if a['inside'] and b['inside'] else 'out','different_terminal' if diff else 'same_terminal']:
                    stats[label+'_pairs']+=1
                    stats[label+'_correct']+=ok
                if diff:
                    x0,y0=joined[a['episode_id']],joined[b['episode_id']]
                    score_no_penalty=delta-(x0['penalty']-y0['penalty'])
                    stats['mixed_without_penalty_correct']+=int(score_no_penalty*order>0)
                    stats['mixed_flips_due_to_penalty']+=int(score_no_penalty*delta<0)
                if a['speed_variant_id']==0 and max(a['branch'],b['branch'])<=4 and min(a['branch'],b['branch'])>=1:
                    va,vb=[roots[name[:-1]+'1'][r['branch']] for r in [a,b]]
                    assert va['action_normalized']==list(u) and vb['action_normalized']==list(v)
                    d2=va['label']['rtg']-vb['label']['rtg']
                    k='reversed' if d2*delta<0 else 'same' if d2*delta>0 else 'tie'
                    target=(q[va['row_hash']]-q[vb['row_hash']])
                    assert abs(target-order)<1.e-10
                    cross[k]+=1
                    cross[k+'_both_right']+=int(target*d2>0 and ok)
                    if k=='reversed':local[name[:-3]]+=1
        impossible=sum(min(v[True],v[False]) for v in duplicates.values())
        result[split]=dict(starts=len(roots),mixed_starts=mixed,zero_mixed_at_06s=True,counts=stats,
           shared_action_order_min_errors=impossible,shared_action_order_upper_bound=1-impossible/stats['all'],
           rear_speed_change_fixed_wide_pairs=cross,reversal_families=local)
    assert sum(v['counts']['all'] for v in result.values())==144*36
    assert sum(1 for r in joined.values() if r['terminal']=='timeout')==4
    assert all(r['min_to_end_mm']<50 for r in joined.values())
    assert set(audit['posthoc']['mixed_starts'])==set(result['DEVELOPMENT']['mixed_starts'])
    body=dict(status='POST_HOC_ONLY',split=result,mixed_development=joined,raw_source=x.sha(S/'cold/AUTH.json'),
        independent_sha=x.sha(O/'INDEPENDENT.json'),source=x.sha(Path(__file__)),resources=g.stats(),**x.BASE)
    x.write(O/'DIAGNOSIS.json',body)
    print(json.dumps(result,indent=1))
    for k,r in joined.items():print(k,r['inside'],r['terminal'],r['step'],round(r['rear_min_t501_800_mm'],3),round(r['final_rear_mm'],4),r['first_below_rear_step'],round(r['predicted'],4),round(r['G'],4))
if __name__=='__main__':
    with x.locked():run(x.Guard())
