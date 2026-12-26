"""Synthetic cases only. Legacy k=5 flags and k=6 advance warning are separate."""
from t1312_adapter import *
from copy import deepcopy

def fixtures(n,case,past):
    cols={'front':[0],'rear':[1],'both':[0,1],'other':[2]}
    sample=dict(status='running',gap=[.05,.05],flags=[False]*4,contact=[])
    trace=[dict(sample,step=i,time=i/500,terms=[(i+j)/1e6 for j in range(10)]) for i in range(1,601+n)]
    if past:trace[599]['gap']=[.05,.049]
    trace[-1].update(status='collision' if case in cols else case,flags=[case in cols,case=='arrival',case=='timeout',case=='offroad'],
                      contact=['real_circle_obs_'+str(j) for j in cols.get(case,[])],
                      gap=[0. if j in cols.get(case,[]) else .05 for j in [0,1]])
    return trace

def guarded_rows(job,ticks,decisions,rows,cold):
    n=len(ticks)
    assert 600<n<=900 and len(decisions)==(n+99)//100
    assert all(t['step']==i+1 and abs(t['time']-(i+1)*.002)<=1e-10 and len(t['terms'])==10 for i,t in enumerate(ticks))
    assert all(t['status']=='running' for t in ticks[:-1])
    assert ticks[-1]['status'] in ('collision','offroad','arrival','timeout')
    assert ticks[-1]['status']!='timeout' or n==900
    assert [r['k'] for r in rows]==list(range(5,len(decisions)))
    for k,d in enumerate(decisions):
        assert d['k']==k and d['frame']['step']==k*100
        if cold:
            expected=(dict(a=job['a'],source='TRAIN_K6',proposal=job['id']) if k==6 else dict(a=d['query'],source='frozen'))
            assert d['command']==expected
            if k==6:assert d['observation_hash']==job['hist']
        else:assert issue(job,k,d['frame'],d['query'],d['observation_hash'])==d['command']
    if cold:
        r,=[v for v in rows if v['k']==6]
        total=math.fsum(math.fsum(z['terms'][j] for z in ticks[600:]) for j in range(10))
    else:
        r=rows[1];assert r['k']==6
        total=sum(sum(v['terms']) for v in reversed(ticks[600:]))
    assert r['full']==(n==900) and abs(total-r['rtg'])<1e-9
    return total

def schedule(job,tt):
    ds=[];rows=[]
    for k in range((len(tt)+99)//100):
        q=[-.5,.125] if k<7 else SENTINELS[k-7]
        cmd=dict(a=job['a'],source='TRAIN_K6',proposal=job['id']) if k==6 else dict(a=q,source='frozen')
        ds.append(dict(k=k,frame=dict(step=k*100,time=.2*k),query=q,command=cmd,observation_hash=job['hist'] if k==6 else 'sentinel'))
        if k>=5:rows.append(dict(k=k,rtg=math.fsum(sum(z['terms']) for z in tt[100*k:]),full=len(tt)>=100*k+300))
    return ds,rows

def bad_inputs(job,cold):
    base=fixtures(299,'rear',False);ds0,rr0=schedule(job,base)
    rejected=[]
    for reason in ['k5','action','identity','history','handoff','clock','after_stop','missing_row','duplicate','missing','full','wrong_G']:
        tt=base.copy();ds=deepcopy(ds0);rr=deepcopy(rr0)
        if reason=='k5':ds[5]['command']=ds[6]['command']
        elif reason=='action':ds[6]['command']['a']=[-1.,0.]
        elif reason=='identity':ds[6]['command']['proposal']+=1
        elif reason=='history':ds[6]['observation_hash']='sentinel'
        elif reason=='handoff':ds[7]['command']=ds[6]['command']
        elif reason=='clock':tt[600]=dict(tt[600],step=602)
        elif reason=='after_stop':tt[698]=dict(tt[698],status='arrival')
        elif reason=='missing_row':rr.pop(1)
        elif reason=='duplicate':rr.append(rr[1])
        elif reason=='missing':tt[-1]=dict(tt[-1],status='missing')
        elif reason=='full':rr[1]['full']=True
        else:rr[1]['rtg']=rr[0]['rtg']
        try:guarded_rows(job,tt,ds,rr,cold)
        except AssertionError:rejected.append(reason)
    assert len(rejected)==12
    return rejected

def verify_case(key,job,cold):
    n,kind,past=key
    tt=fixtures(n,kind,past);ds,rows=schedule(job,tt)
    if kind=='missing':
        try:guarded_rows(job,tt,ds,rows,cold)
        except AssertionError:return [n,kind,past,'reject']
        raise AssertionError('invalid evidence accepted')
    rt=guarded_rows(job,tt,ds,rows,cold)
    if cold:
        from t1095_gate_cold_v2 import events
        ws=events(tt,6)
        for w in ws:
            w['rear_advance6']=bool(w['cause']=='rear' and not any(w['prior_below']) and w['hit_step']>=100)
    else:
        from t1095_gate_v2 import label
        from t1091_r1_exporter import labels
        ws=[label(tt,600,h) for h in (100,200,300)]
        for w in ws:w['rear_advance6']=bool(w['cause']=='rear' and 100<=w['n']<=300 and w['prior_below']==[False,False])
        r=labels(dict(physics_step_index=600,decision_time_s=1.2),tt[600:])
        assert r['eligible_regression']==r['eligible_brier']==ws[-1]['full'] and r['y_collision']==ws[-1]['y']
    for w in ws:
        hit=kind in ('rear','front','both','other') and n<=w['h']
        assert w['full']==(n>=w['h']) and w['y']==(1 if hit else 0 if n>=w['h'] else None)
        assert not w['warning'] and w['rear_advance6']==(kind=='rear' and 100<=n<=w['h'] and not past)
        assert w['hazard']==(w['y'] if n>w['h']-100 else None)
    return [n,kind,past,'accepted',rt,ws]

def verify_all(out,cold):
    seal=load(out/'SEAL.json');verify(seal['files'])
    prep=load(out/('COLD_IO.json' if cold else 'MAIN_IO.json'))['data']
    keys=[(n,c,p) for n in [1,99,100,101,199,200,201,299,300] for c in ['front','rear','both','other','arrival','offroad','missing']+(['timeout'] if n==300 else []) for p in (False,True)]
    assert len(keys)==128
    checks=poolmap(list(enumerate(keys)),lambda v:verify_case(v[1],prep['jobs'][v[0]],cold),out)
    accepted=[v for v in checks if v[3]=='accepted']
    count=dict(synthetic=len(checks),accepted=len(accepted),missing=len(checks)-len(accepted),
               complete=sum(v[-1][2]['full'] for v in accepted),short_collision=sum(v[0]<300 and v[-1][2]['y']==1 for v in accepted),
               new_warning=sum(v[-1][2]['rear_advance6'] for v in accepted),legacy_warning=sum(v[-1][2]['warning'] for v in accepted))
    return dict(checks=checks,count=count,negative=bad_inputs(prep['jobs'][0],cold),seal=sha(out/'SEAL.json'))
