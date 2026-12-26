"""Reconcile forecasts and evidence. Nothing here changes any arm score."""
from t1193_sources import *
from t1165_compare import match
def s(v):return int(v>1e-10)-int(v< -1e-10)
def compare(x,y):
    stat=dict(max_error=0.,numeric=0,exact=0)
    match(x,y,stat)
    return stat
def labels(x):
    m=x['motion']
    result={}
    for k,idx,j in [('first',0,11),('second',3,12),('whole',6,13)]:
        result[k]=[s(m[idx]),s(m[j]) if not x.get('sat',False) else 0,s(m[idx+1]),s(m[idx+2])]
    result['whole'].append(s(m[14]))
    return result
def count(table,keys):
    d={}
    for part in ('first','second','whole'):
        v={k:table[k][part] for k in keys}
        def hits(j):return sorted(k for k,r in v.items() if r[0]*r[j]>0)
        good=hits(1)
        item=dict(n=len(keys),nonzero=sum(bool(r[0]) for r in v.values()),hits=len(good),
             flat_predictions=sum(r[1]==0 for r in v.values()),miss=sorted(set(keys)-set(good)),
             travel=len(hits(2)),negative_slip=len(hits(3)))
        if part=='whole':
            old=hits(4)
            item.update(baseline=len(old),lost=sorted(set(old)-set(good)),fixed=sorted(set(good)-set(old)))
        d[part]=item
    return d
def summarize(data,g):
    pairs=data['pairs'];blocks=data['blocks']
    table={k:labels(p) for k,p in pairs.items()}
    inter={k:labels(dict(motion=x['motion'],sat=any(pairs[k+u]['sat'] for u in (':01',':23')))) for k,x in blocks.items()}
    groups={name:count(table,ks) for name,ks in g.items()}
    flip=sorted(k for k,v in blocks.items() if v['orientation'][0])
    assert len(flip)==23
    conflict=sorted(k for k in blocks if table[k+':01']['whole'][0]*table[k+':23']['whole'][0]<0)
    test={};inc={}
    for j,name in enumerate(('base','equal')):
        def ok(k):return s(pairs[k]['q'][0])*s(pairs[k]['q'][j+1])>0
        def blocked(k,col):return blocks[k]['deficit'][j][col]>1e-9
        def boundary(k,col):return abs(blocks[k]['deficit'][j][col])<=1e-9
        relevant=[k for k,b in blocks.items() if b['orientation'][1]]
        excluded=[k for k in flip if blocked(k,0)]
        ranked=sorted(k for k in relevant if blocked(k,1))
        assert set(excluded)<=set(ranked)
        def hits(k):return sum(ok(k+side) for side in [':01',':23'])
        assert all(hits(k)<2 for k in excluded)
        assert sum(ok(k) for k in pairs)==[238,247][j]
        test[name]=dict(reversals=len(flip),both=sum(hits(k)==2 for k in flip),blocked=excluded,
            one_correct=[k for k in excluded if hits(k)==1],both_wrong=[k for k in excluded if hits(k)==0],
            boundary=[k for k in flip if boundary(k,0)],full_order_restricted=len(relevant),
            full_order_blocked=ranked,full_order_boundary=sorted(k for k in relevant if boundary(k,1)),
            max_reversal_groups=len(flip)-len(excluded),upper_steer=286-len(excluded),
            max_complete_groups=143-len(ranked),upper_all=858-len(ranked))
        contribution={}
        for k in excluded:
            row=blocks[k]
            sg=row['orientation'][0];a=row['errors'][j]
            other=row['interaction'][j+1]
            hurdle=row['deficit'][j][0]
            contribution[k]=dict(gap=hurdle,dominant=['H','C','O'][max(range(3),key=lambda i:abs(a[i]))],
               signed_errors=[sg*v for v in a],required_interaction_sign=sg,
               observed_interaction=other,correct_ends=hits(k))
        inc[name]=contribution
    gates={key:groups[key]['whole']['hits']>groups[key]['whole']['baseline'] for key in ['all','low','high']+['fold'+str(i) for i in range(5)]}
    gates.update(nine=groups['focus_persistent']['whole']['hits']==9,protected=not groups['correct']['whole']['lost'])
    return dict(groups=groups,gates=gates,eligible_sign_only=all(gates.values()),pairs=table,interactions=inter,
        interaction_metrics=count(inter,sorted(inter)),opposite_first_sign=conflict,sign_cap_if_drive_ignored=286-len(conflict),
        reversal_keys=flip,tests=test,blocked_details=inc)
def run():
    out=start('RESULT')
    roles=['COLD5','MAIN5','CHECK','INDEPENDENT','MAIN']
    stages={k:load(out/(k+'.json')) for k in roles}
    for role,nxt in zip(roles,roles[1:]+['RESULT']):
        assert stages[role]['wall_ns']<load(out/(nxt+'_START.json'))['wall_ns']
    assert not stages['INDEPENDENT']['read_main']
    left,right=[stages[r]['findings'] for r in roles[-2:]]
    stat=compare(left,right)
    prev=load(PARENT/'RESULT.json')
    g=prev['groups'].copy();base=prev['stats']['groups']['all']
    g.update(harmed=base['main']['lost'],excluded=base['excluded'],
             low=sorted(k for k in g['all'] if k.endswith('01')),high=sorted(k for k in g['all'] if k.endswith('23')))
    assert [len(g[k]) for k in ['current_wrong','correct','focus','focus_persistent','lost','fixed','prior_correct','harmed','excluded','low','high']]==[48,238,19,9,29,20,247,12,6,143,143]
    assert all(sorted(g['fold'+str(j)])==sorted(k for k,x in right['pairs'].items() if x['fold']==j) for j in range(5))
    a=summarize(left,g);b=summarize(right,g);agg=compare(a,b)
    assert b['groups']['all']['whole']['baseline']==base['motion_pairs']['H']['aligned']
    selected=['T1097-F0062-V1-B1107','T1097-F0062-V1-B1128','T1097-F0023-V1-B1151','T1097-F0023-V1-B1172','T1097-F0023-V1-B1021']
    risk=load(V/'RESULT.json')['changed_rear']
    track={}
    for n in selected:
        ks=[k for k,p in right['pairs'].items() if n in p['arms']]
        assert len(ks)==1
        track[n]=dict(pair=ks[0],prior_k6=risk[n],k5_signed=b['pairs'][ks[0]]['whole'])
    finish(out,'RESULT','TRAIN_DIRECTION_DIAGNOSTIC_ONLY',comparison=stat,aggregate=agg,
       prediction_comparison=stages['CHECK']['comparison'],groups=g,summary=b,
       tracked=track,saturated=stages['CHECK']['saturated'],evidence={k:sha(out/(k+'.json')) for k in roles},
       motion_columns='early_X early_W early_negativeS late_X late_W late_negativeS X W negativeS proxy_left proxy_right proxy_early proxy_late proxy_full equal_estimate'.split(),
       sign_columns=['true_error','predicted','wheel_travel','negative_slip','equal_estimate_full_only'],
       Q_columns=['actual','original','equal_weight'],interaction_deficit=['steer_flip','all_six'],
       train_only=True,actor_training_allowed=False,new_Q_scores=0,new_risk_predictions=0,gradient='NOT_TESTED',
       direction='UNRESOLVED',development_decoded=0,unseen_layouts='NOT_TESTED',whole_run_50mm='NOT_PASSED')
if __name__=='__main__':run()
