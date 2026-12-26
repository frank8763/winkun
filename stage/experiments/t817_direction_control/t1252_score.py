"""T1252. Native prefix labels can be decoded only after dual forecast seal."""
from t1178_control import *
from t1240_response import M,resource
from t1243_geometry import geometry,hit
from t1243_score import cards,decode as native
from t1252_scan import boundary,B,X
import math,numpy as np
def sg(x):return 1 if x>1.e-10 else -1 if x< -1.e-10 else 0
def decode(jobs,cold,out):
    assert (out/'SEAL.json').is_file()
    model=load(M);rows={}
    for j,job in enumerate(jobs):
        if j%5==0:resource(out)
        i,n,N,event,q,u,surface,gaps,mm=native(job,cold)
        rows[n]=(N,event,q,surface,gaps,geometry(q[:-1],u,model,None) if cold else u)
    return rows
def gpu_truth(rows,out):
    from t1179_main import Device
    dev=Device();model=load(M);names=sorted(rows)
    for start in range(0,len(names),16):
        resource(out);keys=names[start:start+16]
        poses=np.concatenate([rows[n][2][:-1] for n in keys])
        persons=np.concatenate([rows[n][-1] for n in keys])
        g=geometry(poses,persons,model,dev)
        j=0
        for n in keys:
            m=j+len(rows[n][-1]);rows[n]=(*rows[n][:-1],g[j:m]);j=m
        assert j==len(g)
def wheels(q,model,cold):
    w,x,y,z=q[3:7]
    parts=[29,31,25,27];angles=[]
    if cold:
        for i,part in enumerate(parts):
            r,s,_,_=model['geom_quat'][part];t=2*math.atan2(s,r)
            spin=q[[11,12,8,10][i]]
            a=complex(math.sin(spin)*math.cos(t),-math.sin(t))
            if i>=2:a*=complex(math.cos(q[2*i+3]),math.sin(q[2*i+3]))
            b=np.array([a.real,a.imag,math.cos(spin)*math.cos(t)])
            c=np.array([x,y,z])
            u=b+2*np.cross(c,w*b+np.cross(c,b))
            angles.append(1000*math.atan2(float(u[2]),math.hypot(*u[:2])))
    else:
        h,g=np.asarray(model['geom_quat'])[parts,:2].T
        spin=q[[11,12,8,10]]
        sn=-2*h*g;cs=1.-2*g*g
        steers=np.array([0.,0.,q[7],q[9]])
        a=cs*np.sin(spin);b=cs*np.cos(spin)
        vx=a*np.cos(steers)-sn*np.sin(steers)
        vy=sn*np.cos(steers)+a*np.sin(steers)
        az=2*(x*z-w*y)*vx+2*(y*z+w*x)*vy+(1-2*(x*x+y*y))*b
        angles=(1000*np.arcsin(az)).tolist()
    return dict(steer_mrad=(1000*q[[7,9]]).tolist(),tilt_mrad=angles)
def detail(v,t,row,forecast,path,model,cold):
    N,event,real,surface,gaps,g=row
    assert t['actual']==N and t['event']==event
    z=v['case'];T=z['stop'];L=min(T,N)
    assert len(g)==L and real.shape==(L+1,13)
    obs=boundary(g,cold);pp=forecast[:L]
    end=L if event!='none' or z['event']!='none' else int(np.argmin(pp[:,:,0].min(1)))+1
    role=z['event'] if z['event']!='none' else event
    who=0 if role=='front' else 1 if role=='rear' else int(pp[end-1,:,0].argmin())
    sel={}
    for j in (0,1,10,50,100):
        ix=end-1-j
        if ix<0:continue
        d=pp[ix];u=obs[ix]
        sel[str(j)]=dict(step=ix+1,pred=d.tolist(),native_projection=u.tolist(),speed_valid=ix>0,
            post_surface_mm=surface[ix].tolist(),native_gap_mm=gaps[ix].tolist(),
            car_pred=wheels(path[ix],model,cold),car_native=wheels(real[ix],model,cold),
            error_mm=float(d[who,0]-u[who,0]),same_part=bool(d[who,1]==u[who,1]),
            same_direction=bool(ix>0 and sg(d[who,2])==sg(u[who,2])))
    a=sel['0'];b=sel.get('10');bias=None
    if b:
        bias=bool(a['same_part'] and b['same_part'] and a['pred'][who][1]==b['pred'][who][1] and
                  sg(a['error_mm'])*sg(b['error_mm'])==1 and abs(b['error_mm'])>=.5*abs(a['error_mm']))
    clock=[t['stop']-N,T-N]
    expected=[event,N] if event!='none' and L==N else ['none',0]
    projected=hit(g[:,:,0],cold)
    status=dict(valid=True,actual=N,event=event,safe=t['safe'],mm=t['mm'],stop=[t['stop'],T],error_steps=clock,
       predicted=[t['pred_event'],z['event']],contact_error=[t['contact_error'],event!=z['event']],
       permit=[t['permit'],z['safe'] and not t['safe']],reject=[t['reject'],not z['safe'] and t['safe']],
       previous_fixed=t['previous_fixed'],previous_lost=t['previous_lost'],prior_added=t['prior_added'],
       projection=projected,native_common=expected,projection_agrees=expected==projected,
       active=v['active'],command=v['first_command'],before=0<v['active']<min(N,t['stop']),
       early_command=0<v['first_command']<L,role=who,offset20=bias,common=L,anchor=end,windows=sel)
    return status
def score(src,out,cold,parallel):
    role='INDEPENDENT' if cold else 'MAIN'
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    verify(load(out/'SEAL.json')['files'])
    fc=load(out/(tag+'.json'));rec=fc['records']
    old=load(X/(role+'.json'))['data'];book=cards(src)
    jobs=[(rec[n]['i'],n,k,f,book[n],rec[n]['case']['stop']) for n,(k,f) in sorted(src['tasks'].items()) if rec[n]['valid']]
    rows={n:r for part in parallel(out,role,cold,jobs,True) for n,r in part.items()}
    if not cold:gpu_truth(rows,out)
    bd,mod,base=[np.load(p,mmap_mode='r',allow_pickle=False) for p in
                 (out/(tag+'_BOUNDARY.npy'),out/(tag+'_TRAJECTORY.npy'),B/(tag+'.npy'))]
    model=load(M);arms={}
    for j,(n,v) in enumerate(rec.items()):
        if j%30==0:resource(out)
        t=old['arms'][n];assert v['valid']==t['valid']
        if not v['valid']:
            arms[n]={k:t[k] for k in ('valid','event','actual','safe','mm')};continue
        q=base[v['i']] if v['index'] is None else mod[v['index']]
        arms[n]=detail(v,t,rows.pop(n),bd[v['i']],q,model,cold)
    assert len(jobs)==610 and not rows
    def one(k,v,group):
        a=old[group][k];square=group=='squares'
        assert a['names']==v['names'] and a['valid']==v['valid']
        u=dict(**v,truth=a['truth'])
        if not square:
            assert a['complete']==v['complete']
            u['actual']=a['actual']
            for field in ['kind','supported','confirmed','protection']:
                if field in a:u[field]=a[field]
        if v['valid']:
            g=v['new'] if square else v['new']['G']
            u['G']=[a['G'][1],g]
            u['right']=[sg(y)*sg(a['truth'])==1 for y in u['G']]
            assert u['right'][0]==a['right'][1]
            u['prior_loss']=a['right'][0] and not a['right'][1]
            u['event_error']=[any(arms[n]['contact_error'][j] for n in v['names']) for j in (0,1)]
            if not square:
                u['s']=[a['s'],v['new']['s']]
                for field in ['clock','near','conflict']:
                    u[field]=[a[field][1],v['new'][field]]
        return u
    data=dict(arms=arms,counts=fc['counts'],projection_steps=sum(r.get('common',0) for r in arms.values()),
        ticks=sum(100*rec[n]['k']+arms[n]['actual'] for _,n,*_ in jobs),wheel_order=['RL','RR','FL','FR'])
    for group,col in [('pairs','orders'),('registered','registered'),('squares','squares')]:
        data[group]={i:one(i,v,group) for i,v in fc[col].items()}
    assert data['ticks']<=672*1800 and data['projection_steps']<=610*1300
    return data
def ranking(g):
    ok=[{k for k,v in g.items() if v['right'][j]} for j in (0,1)]
    mae=[math.fsum(abs(v['G'][j]-v['truth']) for v in g.values())/len(g) for j in (0,1)]
    return dict(n=len(g),correct=list(map(len,ok)),fixed=sorted(ok[1]-ok[0]),lost=sorted(ok[0]-ok[1]),
        wrong=sorted(set(g)-ok[1]),mae=mae,prior_lost={k:v['right'][1] for k,v in g.items() if v['prior_loss']},
        changed=sum(abs(v['G'][1]-v['G'][0])>1e-10 for v in g.values()))
def risk(g):
    valid={k:v for k,v in g.items() if v['valid']}
    ordered={k:v for k,v in valid.items() if v['actual']['s']}
    good=[{k for k,v in ordered.items() if v['s'][j]==v['actual']['s']} for j in (0,1)]
    alarms={}
    for kind in ['clock','near','conflict']:
        truth={k for k,v in valid.items() if v['actual'][kind]}
        alarms[kind]=[]
        for j in (0,1):
            got={k for k,v in valid.items() if v[kind][j]}
            alarms[kind].append(dict(tp=len(got&truth),lost=sorted(truth-got),false=sorted(got-truth),
                wrong_side=sorted(k for k in got&truth if valid[k]['s'][j]!=valid[k]['actual']['s'])))
    return dict(ordered=len(ordered),right=list(map(len,good)),lost=sorted(good[0]-good[1]),fixed=sorted(good[1]-good[0]),
         unresolved=sorted(set(ordered)-good[1]),alarms=alarms)
def collect(d):
    arms={k:v for k,v in d['arms'].items() if v['valid']}
    primary={k:v for k,v in d['pairs'].items() if v['complete']}
    reg=d['registered'];extended={k:v for k,v in reg.items() if v['complete'] and min(v['actual']['length'])>=100}
    inter={k:v for k,v in d['squares'].items() if v['valid']}
    a,b,c=[ranking(g) for g in (primary,extended,inter)]
    r,t=risk(primary),risk(reg)
    strata={typ:risk({k:v for k,v in reg.items() if v['kind']==typ}) for typ in ('loss','gain','collision')}
    tracking={}
    for attr in ['permit','reject','contact_error']:
        x,y=[{k for k,v in arms.items() if v[attr][j]} for j in (0,1)]
        tracking[attr]=dict(before=len(x),after=len(y),fixed=sorted(x-y),added=sorted(y-x),remaining=sorted(y))
    for field in ['previous_fixed','previous_lost','prior_added']:
        tracking[field]={n:v['contact_error'][1] for n,v in arms.items() if v[field]}
    mae=[math.fsum(abs(v['error_steps'][i]) for v in arms.values())/len(arms) for i in (0,1)]
    events=tracking['contact_error']
    focus={k:dict(right=primary[k]['right'],event_error=primary[k]['event_error'],G=primary[k]['G'],truth=primary[k]['truth']) for k in ['133','12']}
    mechanism=all(v['right'][1] and not v['event_error'][1] for v in focus.values()) and events['after']<events['before'] and not events['added'] and mae[1]<mae[0]
    clean=all(not y[1][field] for z in (r,t) for y in z['alarms'].values() for field in ('lost','false','wrong_side'))
    gates=dict(mechanism=mechanism,primary=100*a['correct'][1]>=95*170 and not a['lost'] and a['mae'][1]<=a['mae'][0],
        registered=not b['lost'] and b['mae'][1]<=b['mae'][0],interaction=c['n']==64 and 100*c['correct'][1]>=95*64 and not c['lost'],
        safety=r['right'][1]==26 and t['right'][1]==58,protected=strata['loss']['right'][1]==4 and strata['gain']['right'][1]==9,
        zero_permits=not tracking['permit']['after'],alarms=clean)
    pool=[arms[n] for n in events['remaining']]
    diagnostics={field:sum(v[field] is True for v in pool) for field in ['before','early_command','offset20']}
    diagnostics.update({field:sum(v['windows']['0'][field] for v in pool) for field in ['same_part','same_direction']})
    return dict(primary=a,registered=b,interactions=c,risk=r,registered_risk=t,strata=strata,focus=focus,
       stop_mae_steps=mae,tracking=tracking,diagnostics=diagnostics,missing=len(d['arms'])-len(arms),
       same_support=sum(v['supported'] for v in reg.values() if v['valid'] and v['actual']['s']),
       projection_disagrees=sorted(k for k,v in arms.items() if not v['projection_agrees']),
       stop_improved=sum(abs(v['error_steps'][1])<abs(v['error_steps'][0]) for v in arms.values()),
       stop_worse=sum(abs(v['error_steps'][1])>abs(v['error_steps'][0]) for v in arms.values()),
       gates=gates,passed=all(gates.values()),actor_authorized=False)
def audit(d,s):
    assert not s['passed'] and not s['actor_authorized']
    assert len(d['arms'])==672 and s['missing']==62
    for src,dst,count,correct in [('pairs','primary',170,157),('registered','registered',404,394),('squares','interactions',58,51)]:
        rows=[r for r in d[src].values() if r['valid'] and (src=='squares' or (r['complete'] and (src=='pairs' or min(r['actual']['length'])>=100)))]
        y=s[dst];assert y['n']==len(rows)==count
        g=np.array([r['G'] for r in rows]);t=np.array([r['truth'] for r in rows])[:,None]
        right=(abs(g)>1.e-10)&(abs(t)>1.e-10)&(g*t>0)
        assert right.sum(0).tolist()==y['correct'] and y['correct'][0]==correct
        assert np.max(abs(abs(g-t).mean(0)-y['mae']))<1.e-9
        assert int((right[:,0]&~right[:,1]).sum())==len(y['lost'])
        assert int((~right[:,0]&right[:,1]).sum())==len(y['fixed'])
    for src,dst,num in [('pairs','risk',26),('registered','registered_risk',58)]:
        rows=[r for r in d[src].values() if r['valid'] and (src=='registered' or r['complete'])]
        z=s[dst];assert sum(bool(r['actual']['s']) for r in rows)==num==z['ordered']
        for i in (0,1):
            assert sum(r['s'][i]==r['actual']['s']!=0 for r in rows)==z['right'][i]
            for typ,a in z['alarms'].items():
                assert sum(r[typ][i] and r['actual'][typ] for r in rows)==a[i]['tp']
                assert sum(r[typ][i] and not r['actual'][typ] for r in rows)==len(a[i]['false'])
                assert sum(not r[typ][i] and r['actual'][typ] for r in rows)==len(a[i]['lost'])
    arms=[v for v in d['arms'].values() if v['valid']]
    assert np.max(abs(np.mean([np.abs(v['error_steps']) for v in arms],0)-s['stop_mae_steps']))<1.e-9
    assert s['tracking']['contact_error']['before']==7
    for j,key in enumerate(['before','after']):
        assert sum(v['predicted'][j]!=v['event'] for v in arms)==s['tracking']['contact_error'][key]
    assert not s['tracking']['contact_error']['added'] or not s['gates']['mechanism']
