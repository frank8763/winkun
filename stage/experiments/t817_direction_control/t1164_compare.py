"""No reopen of samples. All discrete fields and all numeric fields compared."""
from collections import Counter
from math import isfinite
from t1162_control import start,load,sha,finish

def concordance(x,y,stat,name='root'):
    assert type(x) is type(y),(name,type(x),type(y))
    if type(x)==dict:
        assert x.keys()==y.keys(),(name,x.keys()^y.keys())
        for key in x:concordance(x[key],y[key],stat,name+'/'+key)
    elif type(x)==list:
        assert len(x)==len(y),name
        for i,(a,b) in enumerate(zip(x,y,strict=True)):concordance(a,b,stat,name+'/'+str(i))
    elif type(x)==float:
        d=abs(x-y)
        assert isfinite(x) and isfinite(y) and d<=1.e-9,(name,x,y)
        stat['floats']+=1
        if d>stat['max_gap']:stat.update(max_gap=d,max_key=name)
    else:
        assert x==y,(name,x,y)
        stat['exact']+=1

def run():
    out=start('RESULT')
    a=load(out/'MAIN.json')
    b=load(out/'INDEPENDENT.json')
    assert b['wall_ns']<load(out/'MAIN_START.json')['wall_ns'] and b['read_main'] is False
    assert b['status']=='TRAIN_COLD_COMPLETE' and a['status']=='TRAIN_TRANSFER_COMPLETE'
    assert a['pid']!=b['pid']
    for r in [a,b]:
        assert r['cards']==72 and r['train_rows']==2214 and r['fixtures']==5 and r['score_after_predictions']
    stat=dict(max_gap=0.,max_key=None,floats=0,exact=0,cold_before_main=True,
              main=sha(out/'MAIN.json'),independent=sha(out/'INDEPENDENT.json'))
    x=a['findings']
    concordance(x,b['findings'],stat)
    hist=x['history']
    assert len(hist)<=720 and sum(v['k']==5 for v in hist.values())==72
    detail={}
    for group,counts in x['counts'].items():
        n,valid,six,strict,pos,vel,both,disagreement,tail=counts
        use={k:v for k,v in hist.items() if v['role']+str(v['k'])==group}
        assert len(use)==n and 0<=strict<=six<=valid<=n
        assert strict<=pos<=valid and both<=pos and vel<=valid and both+disagreement<=valid
        max_error=max((v['error'] for v in use.values() if v['error'] is not None),default=None)
        fast=[v for v in use.values() if v['fast']]
        j=int(group.startswith('edge'))
        detail[group]=dict(n=n,valid=valid,missing=n-valid,six=six,strict=strict,
            position_correct=pos,speed_correct=vel,both_position_correct=both,
            disagree=disagreement,tail=tail,max_error_m=max_error,
            fast_n=len(fast),fast_position_correct=sum(v['position'][j]==1 for v in fast),
            fast_speed_correct=sum(v['speed'][j]==1 for v in fast),
            speed_tie=sum(v['speed'][j]==0 for v in use.values()),
            position_tie=sum(v['position'][j]==0 for v in use.values()),
            full_error_condition=n>0 and strict==n)
    assert set(detail)=={'main5','edge5','main6','edge6'}
    tail={k:v for k,v in hist.items() if v['tail'] is not None}
    assert Counter(v['tail'] for v in tail.values())=={299:2,300:3}
    assert len(x['pairs'])==192 and len({k.split(':')[0] for k in x['pairs']})==32
    groups={'all':[],'reverse':[],'same':[],'tie':[]}
    for name,(direction,p,q,cert) in x['pairs'].items():
        assert len(direction)==2 and len(p)==len(q)==3
        assert all(not v or u for u,v in zip(p,q,strict=True))
        assert all(not z[2] or (z[0] and z[1]) for z in (p,q))
        label={0:'tie',1:'same',-1:'reverse'}[direction[0]*direction[1]]
        for g in (label,'all'):groups[g].append((name,p,q,cert))
    metrics={}
    for k,s in groups.items():
        metrics[k]=dict(n=len(s),families=len(set(t[0].split(':')[0] for t in s)),
            endpoints=sum(all(p[:2]) for _,p,q,c in s),segments=sum(p[2] for _,p,q,c in s),
            external_endpoints=sum(all(q[:2]) for _,p,q,c in s),
            external_segments=sum(q[2] for _,p,q,c in s),
            endpoint_loss=sum(all(p[:2]) and not all(q[:2]) for _,p,q,c in s),
            segment_loss=sum(p[2] and not q[2] for _,p,q,c in s),
            strict_histories=sum(c for _,p,q,c in s),
            strict_and_external_segment=sum(c and q[2] for _,p,q,c in s))
    totals=dict(n=len(hist),strict=sum(r['strict'] for r in hist.values()),
                five_tail_strict=sum(v['strict'] for v in tail.values()),
                unique_histories_W3=72,branch_histories_W4=len(hist)-72)
    finish(out,'RESULT','PASS_INDEPENDENT_TRANSFER_DIAGNOSIS_ACTOR_NO_GO',comparison=stat,
           counts=totals,by_cell=detail,tail=tail,q_truth_and_support=metrics,
           train_only=True,training_authorized=False,raw_trajectory_reads=0,calibration_samples=0,
           development_samples=0,actual_per_ray_error='NOT_MEASURED',B_sensor_transfer='NOT_TESTED',
           q_model_score='UNCHANGED',risk_head_score='UNCHANGED',all_behavior_gate='FAILED_UNCHANGED',
           reward_direction='UNRESOLVED',whole_run_50mm='NOT_PASSED')
if __name__=='__main__':run()
