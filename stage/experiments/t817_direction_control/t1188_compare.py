"""Only compare, reconcile predefined named cohorts and enforce simultaneous gates."""
from t1178_control import *
from t1165_compare import match
import math,numpy as np
P=R/'t1187_segment_geometry'
def subset(records,keys):
    tab=np.asarray([records[k][1] for k in sorted(keys)])
    axes=[]
    for j in range(3):
        x,y=tab[:,j],tab[:,j+3];z=x-y
        def sign(a):return np.where(abs(a)>1e-10,np.sign(a),0.)
        def dist(a):return [float(np.abs(a).mean()),float(np.sqrt(np.mean(a*a)))]
        d=sign(abs(x)-abs(z));ok=sign(x)!=0
        axes.append(dict(base=dist(x),new=dist(z),eligible=int(ok.sum()),movable=int((sign(y)!=0).sum()),
                       hit=int(((sign(x)==sign(y))&ok).sum()),changes=[int((d==v).sum()) for v in (1,-1,0)]))
    return dict(n=len(keys),axes=axes)
def run():
    out=start('RESULT')
    roles=['COLD5','MAIN5','COLD6','MAIN6','INDEPENDENT','MAIN']
    info={role:load(out/(role+'.json')) for role in roles}
    for x,y in zip(roles,roles[1:]+['RESULT']):
        assert info[x]['wall_ns']<load(out/(y+'_START.json'))['wall_ns']
    stat=dict(exact=0,numeric=0,max_error=0.)
    hashes={x:sha(out/(x+'.json')) for x in roles}
    archive={}
    for k in ('5','6'):
        a,b=[info[tag+k] for tag in ('COLD','MAIN')]
        match(a['findings'],b['findings'],stat)
        arr=[]
        for item in (a,b):
            assert item['steps']==57200 and not item['labels_read'] and not item['read_other']
            verify(item['arrays'])
            arr.append(np.load(ROOT/next(iter(item['arrays'])),allow_pickle=False))
        diff=np.abs(arr[0]-arr[1])
        assert diff.shape==(572,100,6) and np.isfinite(diff).all() and diff.max()<=1e-9
        archive[k]=dict(elements=diff.size,maximum=float(diff.max()),per_axis=diff.max((0,1)).tolist(),
                        histories=len({v[0][0] for v in a['findings'].values()}))
    assert archive['5']['histories']==72
    assert info['INDEPENDENT']['read_main'] is False
    a,b=[info[z]['findings'] for z in roles[-2:]]
    match(a,b,stat)
    ref=load(P/'RESULT.json')
    membership=b['members']
    assert [len(membership[t]) for t in ['arms','pairs','inter']]==[572,286,143]
    assert set(ref['groups']['all'])==set(membership['pairs'])
    assert set(ref['blocks']['all'])==set(membership['inter'])
    for names in membership['inter'].values():
        assert len({info['COLD5']['findings'][n][0][0] for n in names})==1
    groups={tag:set(ref['groups'][tag]) for tag in ['focus','focus_persistent','lost','current_wrong','fixed']}
    groups['correct']=set(membership['pairs'])-groups['current_wrong']
    groups['prior_correct']=(groups['correct']-groups['fixed'])|groups['lost']
    groups['reversals']=set(ref['blocks']['true'])
    assert [len(g) for g in groups.values()]==[19,9,29,48,20,238,247,23]
    stats=b['stats'];extra={};failed=[];checks={}
    def gate(path,summary,strict):
        for j,row in enumerate(summary['axes']):
            ident=path+'/'+['x','y','yaw'][j]
            assert sum(row['changes'])==summary['n'] and row['hit']<=row['eligible']<=summary['n']
            hard=strict and j!=1
            tests={name: (v<u if hard else v<=u) for name,u,v in zip(['mae','rmse'],row['base'],row['new'])}
            if hard:tests['direction']=row['hit']*2>row['eligible']
            checks[ident]=tests
            failed.extend(ident+'/'+name for name,ok in tests.items() if not ok)
    for k in ('5','6'):
        extra[k]={}
        for kind in ('arms','pairs','inter'):
            s=stats[k][kind];t=b['records'][k][kind]
            match(s['end'],subset(t,t),stat)
            for label,v in s.items():gate(k+'/'+kind+'/'+label,v,label=='end')
        for label,ids in groups.items():
            kind='inter' if label=='reversals' else 'pairs'
            left,right=[subset(d['records'][k][kind],ids) for d in (a,b)]
            match(left,right,stat);extra[k][label]=right
            if label not in ('fixed','current_wrong'):gate(k+'/'+label,right,False)
    cases={}
    for n,prior in ref['cases'].items():
        cases[n]=dict(pair=prior['pair'],event=prior['event'],steps=prior['steps'],
            rear=[u[1][0] for u in prior['near']],front=[u[0][0] for u in prior['near']],
            rows={k:b['records'][k]['arms'][n] for k in ('5','6')})
    assert all(n in cases for n in ref['summary']['risk']['rear']['failures'][2])
    finish(out,'RESULT','MOTION_RULE_REJECTED' if failed else 'MOTION_ONLY_NO_ACTOR',physics=0,policy_queries=0,
        comparison=stat,archive=archive,hashes=hashes,stats=stats,groups={k:sorted(v) for k,v in groups.items()},
        subset=extra,checks=checks,failed=failed,cases=cases,lines=b['lines'],decoded=b['decoded'],
        train_only=True,training_authorized=False,development_decoded=0,original_score_unchanged=True,
        unseen_layouts='NOT_TESTED',direction='UNRESOLVED',whole_run_50mm='NOT_PASSED',prior_eligibility=ref['prior_eligibility'])
if __name__=='__main__':run()
