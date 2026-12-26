"""Compare every cell and audit the consequences of removing signed errors offline."""
from t1194_sources import *
from t1165_compare import match
import math
COLS='H1 H2 P1 P2 P3 P4 P5 P6 X U heading rest collision K D'.split()
MASK={k:[i] for i,k in enumerate(COLS)}
MASK.update(H=[0,1],P=list(range(2,8)),early=[2,3],late=list(range(4,8)),XU=[8,9],
            C=list(range(2,10)),HC=list(range(10)),O=[10,11,12])
def compare(x,y):
    s=dict(numeric=0,exact=0,max_error=0.)
    match(x,y,s)
    return s
def sign(v):return int(v>1e-10)-int(v< -1e-10)
def branch(k):return k.rsplit(':',1)[0]
def tally(data,groups,tests,model,j):
    pairs=data['pairs'];blocks=data['blocks']
    rev=sorted(k for k,v in blocks.items() if v['orientation'])
    blocked=sorted(k for k in rev if 2e-10-blocks[k]['orientation']*blocks[k]['q'][j+1]>1e-9)
    assert len(rev)==23 and blocked==sorted(tests[model]['blocked'])
    def ok(k,v):return sign(pairs[k]['q'][0])*sign(v)==1
    baseline={k for k,p in pairs.items() if ok(k,p['q'][j+1])}
    assert len(baseline)==[238,247][j]
    def both(s,k):return k+':01' in s and k+':23' in s
    prior={k for k in blocks if both(baseline,k)}
    assert len(prior.intersection(rev))==tests[model]['both']
    def stat(before,after,keys):
        g=set(keys)
        return [len(g),len(g&before),len(g&after),len((g&after)-before),len((g&before)-after)]
    sub={k:sorted(set(map(branch,v))) for k,v in groups.items()}
    sub.update(reversal=rev,blocked=blocked)
    changes={};details={}
    for label,index in MASK.items():
        def remove(v):return v['q'][j+1]-math.fsum(v['errors'][j][i] for i in index)
        adjusted={k:remove(p) for k,p in pairs.items()}
        correct={k for k,v in adjusted.items() if ok(k,v)}
        joint={k for k in blocks if both(correct,k)}
        fake=[];margins={};side={}
        for k,v in blocks.items():
            a=adjusted[k+':01'];b=adjusted[k+':23']
            assert abs(b-a-remove(v))<=1e-9
            side[k]=[a,b]
            sg=v['orientation']
            if sg:
                margins[k]=sg*(b-a)-2e-10
                if k in joint:assert margins[k]>0
            elif sign(a)*sign(b)<0:fake.append(k)
        clean=[k for k in blocked if margins[k]>1e-9]
        boundary=[k for k in rev if abs(margins[k])<=1e-9]
        changes[label]=dict(pair_groups={k:stat(baseline,correct,g) for k,g in groups.items()},
            block_groups={k:stat(prior,joint,g) for k,g in sub.items()},clear=clean,
            necessary_only=[k for k in clean if k not in joint],boundary=boundary,
            blocked_both=sorted(joint.intersection(blocked)),damaged_reversal=sorted((prior-joint)&set(rev)),
            fixed=sorted(correct-baseline),lost=sorted(baseline-correct),false_reversals=sorted(fake))
        details[label]=dict(remaining_margin=margins,posthoc_pair_deltas=side)
    return dict(baseline_correct=sorted(baseline),both=sorted(prior),blocked=blocked,changes=changes,
                before_margin={k:blocks[k]['orientation']*blocks[k]['q'][j+1]-2e-10 for k in rev},details=details)
def summarize(data,p):
    g=p['groups'];tests=p['summary']['tests']
    assert set(g['all'])==set(data['pairs'])
    assert [len(g[k]) for k in ('current_wrong','correct','focus','focus_persistent','prior_correct','lost','fixed','harmed','excluded')]==[48,238,19,9,247,29,20,12,6]
    for i in range(5):
        assert sorted(g['fold'+str(i)])==sorted(k for k in g['all'] if data['arms'][data['blocks'][branch(k)]['arms'][0]]['fold']==i)
    res={v:tally(data,g,tests,v,j) for j,v in enumerate(['base','equal'])}
    sets=dict(all=sorted(data['blocks']),reversal=p['summary']['reversal_keys'],base_blocked=res['base']['blocked'],
              equal_blocked=res['equal']['blocked'],persistent=sorted(set(map(branch,g['focus_persistent']))),
              harmed=sorted(set(map(branch,g['harmed']))))
    def clocks(keys):
        a=[data['blocks'][k] for k in keys]
        ns=[n for b in a for n in b['arms']]
        t=[data['arms'][n]['clock'] for n in ns]
        return dict(groups=len(keys),arms=len(ns),complete=sum(b['m']==400 for b in a),
               earliest=min(b['m'] for b in a),common_ticks=sum(b['m'] for b in a),
               differing_stops=sum(len({data['arms'][n]['clock'][0] for n in b['arms']})>1 for b in a),
               any_time_error=sum(any(data['arms'][n]['clock'][0]!=data['arms'][n]['clock'][1] for n in b['arms']) for b in a),
               early=sum(v[1]<v[0] for v in t),late=sum(v[1]>v[0] for v in t),
               paired_extra_ticks=sum(v[4] for v in t),unmatched_actual=sum(v[5] for v in t),unmatched_forecast=sum(v[6] for v in t),
               coverage_by_half=[sum(data['arms'][b['arms'][0]]['coverage'][i] for b in a) for i in range(8)])
    res['clocks']={k:clocks(v) for k,v in sets.items()}
    return res
def run():
    out=start('RESULT')
    roles=['COLD5','MAIN5','CHECK','INDEPENDENT','MAIN']
    docs={k:load(out/(k+'.json')) for k in roles}
    for tag,nxt in zip(roles,roles[1:]+['RESULT']):
        assert docs[tag]['wall_ns']<load(out/(nxt+'_START.json'))['wall_ns']
    assert docs['INDEPENDENT']['read_main'] is False
    a,b=[docs[k]['findings'] for k in roles[-2:]]
    comparison=compare(a,b)
    p=load(PARENT/'RESULT.json')
    left=summarize(a,p);right=summarize(b,p);aggregate=compare(left,right)
    previous=load(PARENT/'MAIN.json')['findings']
    watched=['T1097-F0035-V0:0','T1097-F0062-V1:31']
    watched=sorted(set(watched+[branch(v['pair']) for v in p['tracked'].values()]))
    cases={}
    for k in watched:
        v=b['blocks'][k]
        cases[k]=dict(block=v,arms={n:b['arms'][n] for n in v['arms']},
              pairs={s:b['pairs'][k+s] for s in [':01',':23']},
              archived_motion={s:previous['pairs'][k+s]['motion'][:9] for s in [':01',':23']})
    finish(out,'RESULT','TRAIN_POSTHOC_CLOCK_DIAGNOSTIC',comparison=comparison,aggregate=aggregate,
           columns=COLS,rows=['observed','base','equal'],error_convention='forecast minus observed',
           clock_columns='T L u m X actual_only forecast_only'.split(),group_columns='n before after fixed lost'.split(),
           index=MASK,groups=p['groups'],summary=right,tracked=p['tracked'],cases=cases,
           evidence={k:sha(out/(k+'.json')) for k in roles},train_only=True,actor_training_allowed=False,
           no_label_replacement_for_prediction=True,new_Q_scores=0,new_risk_predictions=0,
           direction='UNRESOLVED',unseen_layouts='NOT_TESTED',whole_run_50mm='NOT_PASSED',development_decoded=0)
if __name__=='__main__':run()
