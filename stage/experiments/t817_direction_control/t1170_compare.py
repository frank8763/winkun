"""Compare every reconstructed value before classifying diagnostic reversals."""
from t1168_io import *
from t1165_compare import match
from collections import Counter
from statistics import median
import math
def sign(x):return int(x>1e-10)-int(x< -1e-10)
def run():
    out=start('RESULT')
    a,b=[load(out/(tag+'.json')) for tag in ('MAIN','INDEPENDENT')]
    assert b['read_main'] is False and b['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    stat=dict(numeric=0,exact=0,max_error=0.,main=sha(out/'MAIN.json'),independent=sha(out/'INDEPENDENT.json'))
    match(a['findings'],b['findings'],stat)
    f=b['findings']
    terms='progress heading_motion distance step success collision proximity smoothness near_goal_speed stalled'.split()
    tags=['progress','heading_motion','rest','collision']
    rows={}
    def biggest(values,names):return names[max(range(len(values)),key=lambda i:abs(values[i]))]
    for key,(ns,order,pieces,forecast) in f['pairs'].items():
        lo,hi=[f['arms'][n] for n in ns]
        actual=[y-x for x,y in zip(lo[6],hi[6])]
        assert all(abs(sum(p)-d)<1e-9 for p,d in zip(zip(*pieces),actual))
        hold,common,tail=map(math.fsum,pieces)
        dg=hi[5]-lo[5]
        dq=math.fsum(forecast)
        assert abs(sum(actual)-dg)<1e-9 and [sign(dg),sign(dq)]==order
        truth4=[actual[0],actual[1],sum(actual[2:5]+actual[6:]),actual[5]]
        errors=[e-g for g,e in zip(truth4,forecast)]
        assert abs(sum(errors)-(dq-dg))<1e-9
        other=key[:-2]+('23' if key.endswith('01') else '01')
        common_net=hold+common-pieces[0][5]-pieces[1][5]
        tail_net=tail-pieces[2][5]
        rows[key]=dict(arms=ns,wrong=order[0]!=order[1],steps=[lo[3],hi[3]],delta_ms=2*(hi[3]-lo[3]),
            endings=[lo[1],hi[1]],delta_G=dg,delta_Q=dq,delta_terms=actual,by_time=pieces,hold=hold,
            shared_continuation=common,tail=tail,shared_net=common_net,tail_net=tail_net,net=dg-actual[5],
            direction=order,without_term=[sign(dg-d) for d in actual],without_tail=sign(hold+common),
            net_without_tail=sign(common_net),drive_flip=order[0]!=f['pairs'][other][1][0],
            largest=biggest(actual,terms),pred4=forecast,truth4=truth4,error4=errors,
            largest_error=biggest(errors,tags),replace_one=[sign(dq-v) for v in errors])
    def summarize(wrong):
        group=[r for r in rows.values() if r['wrong']==wrong]
        def counts(field):return dict(Counter(r[field] for r in group))
        def tally(fn):return sum(fn(r) for r in group)
        def change(fn):return [tally(lambda r:fn(r)*r['direction'][0]<0),tally(lambda r:fn(r)==0)]
        return dict(n=len(group),endings=dict(Counter('/'.join(r['endings']) for r in group)),
          different_step=tally(lambda r:r['delta_ms']!=0),drive_flip=counts('drive_flip'),
          abs_G_median=median(abs(r['delta_G']) for r in group),abs_Q_median=median(abs(r['delta_Q']) for r in group),
          largest=counts('largest'),largest_error=counts('largest_error'),
          no_tail=change(lambda r:r['without_tail']),no_tail_net=[tally(lambda r:sign(r['net'])*r['net_without_tail']<0),
              tally(lambda r:r['net_without_tail']==0)],hold_only=change(lambda r:sign(r['hold'])),
          remove={k:change(lambda r:r['without_term'][i]) for i,k in enumerate(terms)},
          corrected={k:tally(lambda r:r['replace_one'][i]==r['direction'][0]) for i,k in enumerate(tags)},
          same_length_wrong_hold=tally(lambda r:r['delta_ms']==0 and sign(r['hold'])!=r['direction'][0]),
          unequal_ms=dict(Counter(str(r['delta_ms']) for r in group if r['delta_ms'])),
          terminal_by_time=dict(Counter('/'.join(r['endings'])+('/equal' if not r['delta_ms'] else '/different') for r in group)))
    w=f['windows']; missed={}; groups={}
    for n,v in w.items():
        k,event,cls,p,mu,y=v[:6]
        cat=('full_' if k==300 else 'early_')+event
        groups.setdefault(cat,[]).append(v)
        if event!='rear' or k!=300:continue
        geo,means,sd,lo,odds,offset,total,short,prev,last,surface,contact,status=v[6:]
        assert cls==0 and short>0 and last[1]==0 and y==0 and status=='collision'
        raw=sum(math.exp(-x/10) for x in geo)
        missed[n]=dict(geometry_mm=geo,mu_mm=means,sigma_mm=sd,lower_mm=lo,prob=p,log_odds=odds,
             residual=offset,collision_log_odds=total,shortfall=short,prior_gap_mm=prev,last_gap_mm=last,
             post_surface_mm=surface,contact=contact,geometric_collision_p=raw/(1+raw),
             geometric_rear=raw>=1 and geo[1]<geo[0],rear_wins=p[2]>p[1],
             same_start={k:gg[:6] for k,gg in w.items() if k.split('-B')[0]==n.split('-B')[0] and k!=n})
    risk={k:dict(count=len(v),predicted=dict(Counter(x[2] for x in v)),negative_mu=sum(x[4]<0 for x in v),
               last_steps=dict(Counter(x[0] for x in v if x[0]>=290)),rear_dominates=sum(x[3][2]>x[3][1] for x in v)) for k,v in groups.items()}
    wrong=summarize(True); correct=summarize(False)
    assert wrong['n']==91 and correct['n']==195 and len(missed)==5 and f['decoded']==482808
    finish(out,'RESULT','AUDITED_DECOMPOSITION_NO_GO',comparison=stat,terms=terms,channels=tags,decoded_per_route=f['decoded'],
        wrong=wrong,correct=correct,wrong_pairs={k:v for k,v in rows.items() if v['wrong']},misses=missed,k6=risk,
        direction_conflict='UNRESOLVED',development=0,training_authorized=False)
if __name__=='__main__':run()
