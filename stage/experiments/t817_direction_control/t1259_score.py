"""Only after the forecast seal. Native pose is never supplied to either predictor."""
from t1178_control import *
from t1240_response import resource
from t1243_geometry import hit,first,yaw
from t1243_score import cards,decode as native
from t1253_shape import sources,path,mmap
from t1257_score import order,changes
from t1252_score import risk,ranking
import numpy as np,math
P=R/'t1252_scan_clock'
T=R/'t1257b_array_acceptance'
Z=R/'t1257a_score_continuation'
U=R/'t1258_steer_bound'
def decode(jobs,cold,out):
    assert (out/'SEAL.json').exists()
    rows={}
    for j,job in enumerate(jobs):
        if j%4==0:resource(out)
        i,n,N,evt,q,*_=native(job,cold)
        assert len(q)==N+1
        rows[n]=(N,evt,q[:-1])
    return rows
def errors(q,r,cold):
    if cold:
        from t1179_cold import ang
        a=np.asarray([math.remainder(ang(u)-ang(v),math.tau) for u,v in zip(q,r)])
    else:
        d=yaw(q)-yaw(r);a=np.arctan2(np.sin(d),np.cos(d))
    return 1000*np.column_stack((q[:,:2]-r[:,:2],a,q[:,[7,9]]-r[:,[7,9]]))
def arm(n,pr,new,old,tr,geom,truth,real,base,points,cold):
    p,z=pr['case'],new['case']
    N,evt,r=real
    assert N==old['actual']==len(truth) and evt==old['event']
    assert np.max(abs(truth[:,4:6]-r[:,[7,9]]))<=1e-9
    ends=[p['stop'],z['stop'],N];events=[p['event'],z['event'],evt]
    L=min(ends);m=min(L,200)
    g=[geom[:ends[0]],tr[:ends[1],13:15],truth[:,:2]]
    clocks=[first(a<50,cold) for a in g]
    assert clocks[:2]==[p['first50'],z['first50']]
    for a,t,e in zip(g,ends,events):assert len(a)==t and hit(a,cold)==[e,t if e!='none' else 0]
    common=[first(a[:L]<50,cold) for a in g]
    common_hit=[hit(a[:L],cold) for a in g]
    err=np.stack([errors(q[:m],r[:m],cold) for q in (base,tr)])
    by=[]
    for i in (0,100):
        a=abs(err[:,i:i+100])
        t=[[math.fsum(x) for x in v.T] for v in a] if cold else a.sum(1).tolist()
        by.append(dict(count=a.shape[1],sae=t))
    probes=[]
    for a in points:
        j=a['step'];c=a['person'];b=a['boundary']
        reachable=j<=L
        vals=[float(x[j-1,c]) if j<=len(x) else None for x in g]
        assert abs(vals[0]-a['mm'][0])<1e-9 and abs(vals[2]-a['mm'][4])<1e-9
        ok=None
        if reachable:
            sig=[v<50 if b else v<=0 for v in vals]
            assert sig[0]!=sig[2];ok=sig[1]==sig[2]
        probes.append(dict(step=j,person=c,boundary=b,reachable=reachable,restored=ok,mm=vals,
                           motion_errors=err[:,j-1].tolist() if j<=m else None))
    return dict(valid=True,k=new['k'],ends=ends,events=events,first50=clocks,common_first=common,common_events=common_hit,
        safe=[p['safe'],z['safe'],old['safe']],G=[p['G'],z['G']],L=L,motion=by,probes=probes,
        mm=[p['mm'],z['mm'],old['mm']],contact_error=[e!=evt for e in events[:2]])
def collect(data,cold):
    arms={n:v for n,v in data['arms'].items() if v['valid']}
    metrics={}
    for name,op in [('role',lambda r,i:r['events'][i]),('exact',lambda r,i:(r['events'][i],r['ends'][i])),
        ('safe',lambda r,i:r['safe'][i]),('common_event',lambda r,i:r['common_events'][i])]:
        metrics[name]=changes(arms,lambda r,i:op(r,i)==op(r,2),cold)
    for j,side in enumerate(['front','rear']):
        for key in ['first50','common_first']:
            for nm,fn in [('clock',int),('state',bool)]:
                metrics[key+'_'+side+'_'+nm]=changes(arms,lambda v,i:fn(v[key][i][j])==fn(v[key][2][j]),cold)
    harm={}
    for nm,fn in [('permit',lambda r,i:r['safe'][i] and not r['safe'][2]),
                  ('reject',lambda r,i:not r['safe'][i] and r['safe'][2]),
                  ('conversion',lambda r,i:r['events'][i]=='front' and r['events'][2]=='rear'),
                  ('prior_rear_to_front',lambda r,i:r['events'][i]=='front' and r['events'][0]=='rear')]:
        harm[nm]=[sorted(n for n,r in arms.items() if fn(r,i)) for i in range(2)]
    censored={side:[sum(r['events'][i]!='none' and r['ends'][i]<100*(18-r['k']) and not r['first50'][i][j] for r in arms.values()) for i in range(3)] for j,side in enumerate(['front','rear'])}
    motion={}
    for nm,indices in [('first',[0]),('second',[1]),('full',[0,1])]:
        rows=[r['motion'][j] for r in arms.values() for j in indices]
        count=sum(v['count'] for v in rows)
        if cold:
            v=[[math.fsum(row['sae'][j][i] for row in rows)/count for i in range(5)] for j in (0,1)]
        else:v=(np.sum([row['sae'] for row in rows],axis=0)/count).tolist()
        motion[nm]=dict(n=count,mae=v)
    probes=[p for r in arms.values() for p in r['probes']]
    assert len(probes)==487
    obs={}
    for key,cut,person in [('contact',0,None),('front50',50,0),('rear50',50,1)]:
        sub=[a for a in probes if a['boundary']==cut and (person is None or a['person']==person)]
        obs[key]=dict(n=len(sub),restored=sum(p['restored'] is True for p in sub),censored=sum(not p['reachable'] for p in sub))
    old=load(U/'RESULT.json')['summary']
    focus={}
    for k,z in old['focus'].items():
        n=z['name'];r=arms[n];j=int(not z['front']);clock=[a[j] for a in r['first50']]
        p=next(a for a in r['probes'] if a['person']==j and a['boundary']==50)
        focus[k]=dict(name=n,front=z['front'],clock=clock,fixed=clock[1]==clock[2],point=p)
    track={key:{n:{j:arms[n][j] for j in ('events','ends','first50','safe')} for n in pool} for key,pool in old['track'].items()}
    reg=data['registered'];primary={k:v for k,v in data['pairs'].items() if v['complete']}
    full={k:v for k,v in reg.items() if v['complete'] and min(v['length'])>=100}
    inter={k:v for k,v in data['squares'].items() if v['valid']}
    assert (len(primary),len(full),len(inter))==(170,404,58)
    ranks={k:ranking(g) for k,g in [('primary',primary),('registered',full),('interaction',inter)]}
    risks={k:risk(g) for k,g in [('primary',primary),('registered',reg)]+[(typ,{key:r for key,r in reg.items() if r.get('kind')==typ}) for typ in ['loss','gain','collision']]}
    keys={k:{f:primary[k][f] for f in ('names','G','truth','right','event_error')} for k in ('133','12','120')}
    ordered=[r for r in reg.values() if r['valid'] and r['target']]
    assert len(ordered)==58
    mae=[math.fsum(abs(v['ends'][j]-v['ends'][2]) for v in arms.values())/len(arms) for j in (0,1)]
    keep=all(not v['lost'] for k,v in metrics.items() if not k.startswith('common'))
    protect=risks['loss']['right'][1]==4 and risks['gain']['right'][1]==9
    safety=not any(v['lost'] for v in risks.values())
    pre,post=motion['full']['mae']
    local=dict(targets=all(v['fixed'] for v in focus.values() if v['front']),motion=all(b<a for a,b in zip(pre,post)),
        preserve=keep,protect=protect,no_permit=not harm['permit'][1],no_conversion=not (harm['conversion'][1] or harm['prior_rear_to_front'][1]),
        keep_rank=not any(v['lost'] for v in ranks.values()),keep_direction=safety)
    a,b,c=[ranks[k] for k in ('primary','registered','interaction')]
    orig=dict(mechanism=all(keys[k]['right'][1] and not keys[k]['event_error'][1] for k in ('12','133')) and
       metrics['role']['correct'][1]>metrics['role']['correct'][0] and not metrics['role']['lost'] and mae[1]<mae[0],
       primary=a['correct'][1]*100>=95*170 and not a['lost'] and a['mae'][1]<=a['mae'][0],
       registered=not b['lost'] and b['mae'][1]<=b['mae'][0],
       interaction=c['n']==64 and c['correct'][1]*100>=95*64 and not c['lost'],protected=protect,
       safety=risks['primary']['right'][1]==26 and risks['registered']['right'][1]==58,
       zero_permits=not harm['permit'][1],alarms=all(not val[1][field] for k in ('primary','registered') for val in risks[k]['alarms'].values() for field in ('lost','false','wrong_side')))
    return dict(n=len(arms),missing=len(data['arms'])-len(arms),metrics=metrics,harm=harm,censored=censored,
         motion=motion,probes=obs,focus=focus,track=track,rank=ranks,risk=risks,keys=keys,stop_mae_steps=mae,
         conflict=sum(bool(v['actual']['conflict']) for v in ordered),predicted_conflict=[sum(bool(v['conflict'][j]) for v in ordered) for j in (0,1)],support=sum(bool(v['supported']) for v in ordered),
         ordered_change=sum(v['s'][0]!=v['s'][1] for v in ordered),gates=local,prior_gates=orig,
         hypothesis=all(local.values()),actor_authorized=False)
def score(src,out,role,parallel):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    fc=load(out/(tag+'.json'));rec=fc['records'];book=cards(src)
    hist=load(P/(role+'.json'))['data'];prior=load(P/(tag+'.json'))['records']
    idx=load(T/(role+'.json'))['data']['arms'];probe=load(U/(role+'.json'))['data']['arms']
    real=mmap((Z if cold else T)/(role+'_MEASURED.npy'))
    trace=mmap(out/(tag+'_TRACE.npy'));banks=sources(tag)
    jobs=[(rec[n]['i'],n,k,f,book[n],(18-k)*100) for n,(k,f) in sorted(src['tasks'].items()) if rec[n]['valid']]
    rows={n:v for d in parallel(out,role,cold,jobs,True) for n,v in d.items()}
    arms={};ticks=0;count=0
    for n,v in rec.items():
        if not v['valid']:arms[n]=dict(valid=False);continue
        if count%30==0:resource(out)
        u=prior[n];i=v['i'];assert u['i']==i==count
        y=rows.pop(n);N=y[0];ticks+=100*v['k']+N
        j=idx[n]['start'];pos=v['start'];T0=u['case']['stop']
        base=path(banks,i,u['index'],T0,cold)
        arms[n]=arm(n,u,v,hist['arms'][n],trace[pos:pos+v['length']],banks[2][i,:T0,:,0],
                      real[j:j+N],y,base,probe[n]['points'],cold)
        count+=1
    assert not rows and count==610 and ticks==907121
    d=dict(arms=arms,ticks=ticks,units=['x_mm','y_mm','yaw_mrad','left_mrad','right_mrad'],versions=['P','I','R'])
    for name,col in [('pairs','orders'),('registered','registered'),('squares','squares')]:
        group=d[name]={}
        for k,t in hist[name].items():
            v=fc[col][k];assert v['names']==t['names'] and v['valid']==t['valid']
            r=group[k]=order(t,arms,cold,name=='squares')
            if not v['valid']:continue
            value=v['new'] if name=='squares' else v['new']['G']
            assert abs(value-r['G'][1])<=1e-9
            r['event_error']=[any(arms[n]['contact_error'][i] for n in v['names']) for i in (0,1)]
            if name!='squares':
                r['actual']=t['actual']
                assert v['new']['s']==r['s'][1]
                for field in ('clock','near','conflict'):r[field]=[t[field][1],v['new'][field]]
    return d,collect(d,cold)
