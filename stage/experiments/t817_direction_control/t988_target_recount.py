"""Compare the two measured labels and check direction/coverage. No fitting or simulation."""
import json, math, fcntl
from statistics import median
from t988_readback import OUT,REPORT,R,D,E,s,read,write,t,fixed
ROOT=R/'t988_evidence'
def summarize():
    s.guard()
    assert fixed.base.service.startticks(1020318)!='38448852'
    for root in (OUT,REPORT):t.check_receipt(root/'LOCAL_READBACK.json')
    a=read(OUT/'audit/RESULT.json')
    b=read(OUT/'score/RESULT.json')
    spec=read(s.AUTH)
    assert a['state']=='AUDIT_PASS' and b['analysis']==a['analysis']
    assert a['score_sha']==fixed.sha(OUT/'score/RESULT.json')
    rows={(v['key'],v['arm']):v for v in b['rows']}
    assert len(rows)==len(b['rows'])
    pairs=[];inactive=[];seen=[]
    for i in range(96):
        key='L%02d'%i;card=spec['cards'][key];side=card['layout']
        s.guard()
        center=rows[key,'center']
        if (key,'drive_a') not in rows:
            inactive.append(key)
            assert not any((key,k) in rows for k in ('drive_b','steer_a','steer_b'))
            continue
        seen.append(key)
        for axis in ('drive','steer'):
            low,high=[rows[key,axis+'_'+z] for z in ('a','b')]
            assert low['k']==high['k'] and low['prefix']==high['prefix']==center['prefix'][axis]
            col=int(axis=='steer')
            assert low['action'][col]<high['action'][col] and low['action'][1-col]==high['action'][1-col]
            gap=[max(0.,min(v['future_min'],1.)) for v in (low,high)]
            cost=[max(0.,1.-z/.1) for z in gap]
            assert all(math.isclose(v['cost'],c,abs_tol=1.e-13) for v,c in zip((low,high),cost))
            whole=[v['outcome']=='arrival' and min(v['gap'])>=.05 for v in (low,high)]
            assert whole==[low['clear'],high['clear']]
            diff=cost[0]-cost[1];d=gap[1]-gap[0]
            assert diff*d>=0
            valid=low['prefix_min']>=.05
            active=valid and abs(diff)>=.01
            pairs.append(dict(key=key,axis=axis,side=side,period='early' if low['k']==5 else 'late',
                 k=low['k'],gap=gap,delta_mm=d*1000,delta_cost=diff,valid=valid,active=active,
                 higher_command_lower_cost=diff>0,safe_switch=sum(whole)==1,both_zero=cost==[0,0],
                 both_one=cost==[1,1],clear=whole,center=center['clear']))
    assert len(pairs)==2*len(seen) and 2*len(pairs)+96==a['totals']['n']
    metrics={}
    for ax in ('drive','steer','both'):
        for side in ('front','rear','all'):
            q=[z for z in pairs if (ax=='both' or z['axis']==ax) and (side=='all' or z['side']==side)]
            def nums(name):return sum(int(x[name]) for x in q)
            low_risk=sum(x['active'] and x['higher_command_lower_cost'] for x in q)
            if ax!='both':
                p=a['analysis']['support']['arms'][ax][side]
                assert (p['observed'],p['valid'],p['active'],p['lower'],p['switches'],p['saturated_zero'],p['saturated_one'])==(
                    len(q),nums('valid'),nums('active'),low_risk,nums('safe_switch'),nums('both_zero'),nums('both_one'))
            dg=[abs(z['delta_mm']) for z in q if z['both_zero']]
            metrics[ax+'_'+side]=dict(pairs=len(q),zero=nums('both_zero'),one=nums('both_one'),
                zero_cost_median_span_mm=median(dg) if dg else None,zero_cost_distinct=sum(v>0 for v in dg),
                zero_cost_switches=sum(z['safe_switch'] and z['both_zero'] for z in q),
                safe_switch=nums('safe_switch'),active=nums('active'),lower=low_risk,
                switch_keys=[z['key'] for z in q if z['safe_switch']])
    f,r=metrics['drive_front'],metrics['drive_rear']
    assert (2*r['lower']-r['active']-2*f['lower']+f['active'])/48==a['analysis']['support']['difference']
    unique=set(metrics['both_all']['switch_keys'])
    rescued={v['key'] for v in pairs if not v['center'] and any(v['clear'])}
    harmed={v['key'] for v in pairs if v['center'] and not all(v['clear'])}
    assert not (rescued&harmed)
    return dict(descriptive_only=True,actor_updates=0,physical=0,model_fits=0,roots=96,observed=len(seen),
         no_opportunity=inactive,metrics=metrics,rows=pairs,unique_switch_roots=sorted(unique),
         any_axis_rescue=sorted(rescued),any_axis_harm=sorted(harmed),
         score_sha=a['score_sha'],source_receipt=fixed.sha(OUT/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not s.cal.resource()['overlap'] and not ROOT.exists()
        x=summarize()
        ROOT.mkdir()
        write(ROOT/'LABELS.json',x)
        for k,v in x['metrics'].items():
            if k.endswith('all'):print(k,{s:q for s,q in v.items() if s!='switch_keys'})
        print('switches, rescue, harm',*[len(x[k]) for k in ('unique_switch_roots','any_axis_rescue','any_axis_harm')])
