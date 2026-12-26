"""Contrasts with commands held fixed. No scientific label file is opened until score()."""
from t1178_control import *
from t1247_state import route,read,bases,parents,motion,intervals,bound,X,B
from t1240_response import resource
import numpy as np,math
O=R/'t1241_separate_constraint'
EPS=1e-10
def effects(matrix,cold):
    if cold:
        by=[]
        for u in (0,1):
            a,b,c,d=matrix[u::2]
            by.append(np.stack([((b-a)+(d-c))/2,((c-a)+(d-b))/2,(d-c)-(b-a)]))
        v=np.stack(by)
    else:
        kernel=np.array([[-.5,.5,-.5,.5],[-.5,-.5,.5,.5],[1.,-1.,-1.,1.]])
        v=kernel@matrix.reshape(4,2,-1).transpose(1,0,2)
    assert np.max(abs(v[:,:2].sum(1)-(matrix[6:]-matrix[:2])))<=1e-9
    return v
def direction(z):
    return 1 if z[0]>EPS else -1 if z[1]<-EPS else 0
def safety(mm,full):
    return 'breach' if min(mm)<50. else 'pass' if full else 'unknown'
def fixture(cold):
    m=np.array([0.,1.,3.,5.,2.,4.,6.,12.])[:,None]
    v=effects(m,cold)
    assert v[:,:,0].tolist()==[[3.5,2.5,1.],[6.,5.,4.]]
    z=bound(np.array([[[50.,50.],[1.,1.]],[[49.,50.],[49.,50.]]]),[1,2],2,cold)
    assert z['D']==[[0.,50.],[1.,1.]]
    assert safety(z['mm'][0],False)=='unknown' and safety(z['mm'][1],True)=='breach'
    assert [direction(t) for t in intervals(z['D'],[[1.,1.],[0.,0.]],cold)]==[0,1]
    return dict(example=v.tolist(),bounds=z)
def score(src,out,cold,parallel):
    name='INDEPENDENT' if cold else 'MAIN'
    tag=route(cold)
    fc=load(out/(tag+'.json'));g=read(out/(tag+'_GAP.npy'));m=read(out/(tag+'_MOTION.npy'))
    saved=bases(cold)
    prev=load(X/(name+'.json'))['data']
    label=load(B/(name+'.json'))['data']['arms']
    orig=load(O/(name+'.json'))['rows']
    arms={};pairs={}
    for n,r in fc['records'].items():
        i=r['index']
        if i%54==0:resource(out)
        base=prev['arms'][n];y=label[n]
        assert y['event']==base['native'][0] and y['contact']==base['native'][1]
        size=r['L'];T=base['j'];j=min(T,min(r['stops']))
        assert 1<=j<=T<=size
        pts={};ref=parents(saved,i,j)
        steps=sorted({z for z in (101,j,j-50,j-100) if 0<z<=j})
        idx=np.array([0]+[t-1 for t in steps])
        first=np.stack([motion(a[idx],cold)[1:] for a in ref])
        for ix,t in enumerate(steps):
            q=np.concatenate([first[:2,ix],m[i,:,t-1],first[2:,ix]])
            table=np.column_stack([q,g[i,:,t-1]])
            v=effects(table,cold)
            delta=table[6:]-table[:2]
            if t==T:
                spot=next(a for a in base['points'] if a['t']==t)
                assert np.max(abs(table[[0,1,6,7],4:]-spot['cells']))<=1e-9
                assert np.max(abs(delta[:,4:].mean(0)-np.asarray(spot['effects'])[:,0]))<=1e-9
            if t==101:
                assert np.max(abs(table[::2]-table[1::2]))<=1e-9
            pts[str(t)]=dict(values=table.tolist(),by_command=v.tolist())
        stop=r['stops'][3];complete=stop==r['horizon'];pred=r['clocks'][3][0]
        if pred=='none' and not complete:pred='unknown'
        prediction=safety(r['mm'][3],complete)
        real='breach' if y['first'] is not None else 'pass'
        near=int(np.argmin(g[i,[0,1,6,7],j-1].min(0)))
        arms[n]=dict(points=pts,reference=T,j=j,near=near,rates=r['rates'],old_error=base['old_error'],
           new_error=base['new_error'],native=base['native'],current=base['current'],candidate=pred,
           candidate_t=r['clocks'][3][1],candidate_stop=stop,actual_safety=real,candidate_safety=prediction,
           distance=r['mm'][3],bounds=r['D'][3],shorter=j<T,
           contact_check='unknown' if pred=='unknown' else 'correct' if pred==y['event'] else 'wrong')
    for n,(a,b) in src['pairs'].items():
        z=prev['pairs'][n];q=orig[n];w=fc['orders'][n]
        assert (w is not None)==z['valid']==q['valid'] and z['s']==q['s'] and z['kind']==q['kind']
        p=pairs[n]=dict(valid=z['valid'],s=z['s'],kind=z['kind'],supported=z['supported'])
        if w is None:continue
        d=[direction(c) for c in w]
        p.update(interval=w[3],directions=d,original=z['new'])
        if z['s']:
            p.update(before=z['now'],candidate=d[3]==z['s'],all_eight=all(k==z['s'] for k in d),
                    opposed=d[3]==-z['s'],unresolved=d[3]==0)
        if z['kind']=='loss':
            assert abs(math.fsum(q['terms'].values())-q['U'])<=1e-9
            p.update(legacy=q['terms'],U=q['U'],deficit300=q['deficit'],
               candidate_mm=[arms[t]['distance'] for t in (a,b)],
               status=[arms[t]['candidate_safety'] for t in (a,b)],
               native_status=[arms[t]['actual_safety'] for t in (a,b)])
    return dict(arms=arms,pairs=pairs,missing=fc['missing'])
def part(rec,t,c):
    if str(t) not in rec['points']:return None
    z=rec['points'][str(t)]
    out=[]
    for u,m in enumerate(z['by_command']):
        r,h,i=(v[c] for v in m)
        a,b,y,d=(row[c] for row in z['values'][u::2])
        tag='rear' if abs(r)>abs(h)+EPS else 'other' if abs(h)>abs(r)+EPS else 'tie'
        oppose=((b-a)>EPS and (d-y)<-EPS) or ((b-a)<-EPS and (d-y)>EPS)
        out.append(dict(R=r,H=h,I=i,total=d-a,dominant=tag,flip=oppose,passes=tag=='rear' and r*(d-a)>0))
    return out
def collect(data):
    arms=data['arms'];pairs=data['pairs']
    focus={}
    for task,end,h in [('t1109_fork','F0010-W0-V1-B1',0),('t1109_fork','F0010-W0-V1-B2',0),
                        ('t1110_natural','F0003-W0-V1-B4',1),('t1110_natural','F0004-W1-V0-B0',1)]:
        n,=[n for n in arms if n.startswith('6|') and '/'+task+'/' in n and n.endswith(end)]
        v=arms[n];gs=part(v,v['reference'],4+h);fs=part(v,101,0)
        ok=not v['shorter'] and gs is not None and all(z['passes'] for z in gs)
        if not h:ok=ok and fs is not None and all(z['passes'] for z in fs)
        focus[n]=dict(reference=v['reference'],j=v['j'],side=h,first_x=fs,at_reference=gs,
                   at_j=part(v,v['j'],4+h),ok=ok,candidate=v['candidate'],check=v['contact_check'])
    def group(keys,first):
        values=[part(arms[n],101,0) if first else part(arms[n],arms[n]['j'],4+arms[n]['near']) for n in keys]
        good=[v for v in values if v is not None]
        return dict(n=len(values),available=len(good),shorter=sum(arms[n]['shorter'] for n in keys),
             rear_both=sum(all(x['dominant']=='rear' for x in v) for v in good),
             other_both=sum(all(x['dominant']=='other' for x in v) for v in good),
             by_command=[dict(dominance={k:sum(v[u]['dominant']==k for v in good) for k in ('rear','other','tie')},
                   flip=sum(v[u]['flip'] for v in good)) for u in (0,1)])
    def ordered(k):
        z={n:p for n,p in pairs.items() if p['s'] and k in ('all',p['kind'])}
        g={n:p for n,p in z.items() if p['valid']}
        return dict(n=len(z),valid=len(g),before=sum(v['before'] for v in g.values()),
             retained=sum(v['before'] and v['candidate'] for v in g.values()),
             candidate=sum(v['candidate'] for v in g.values()),all_eight=sum(v['all_eight'] for v in g.values()),
             unresolved=sum(v['unresolved'] for v in g.values()),opposed=[n for n,v in g.items() if v['opposed']],
             lost=[n for n,v in g.items() if v['before'] and not v['candidate']],
             fixed=[n for n,v in g.items() if not v['before'] and v['candidate']],
             support=sum(v['supported'] for v in g.values()))
    tab={k:ordered(k) for k in ('all','gain','loss','collision')}
    verdict={};groups={}
    for name in ('all','fixed','lost','persistent','stable'):
        names=[n for n,v in arms.items() if name=='all' or
              {(True,False):'fixed',(False,True):'lost',(True,True):'persistent',(False,False):'stable'}[
                v['old_error'],v['new_error']]==name]
        verdict[name]={z:sum(arms[n]['contact_check']==z for n in names) for z in ('correct','wrong','unknown')}
        groups[name]=dict(first_x=group(names,True),gap=group(names,False))
    permits=[n for n,r in arms.items() if r['actual_safety']=='breach' and r['candidate_safety']=='pass']
    rejects=[n for n,r in arms.items() if r['actual_safety']=='pass' and r['candidate_safety']=='breach']
    unknown=sum(r['candidate_safety']=='unknown' for r in arms.values())
    new_errors=[n for n,r in arms.items() if not r['new_error'] and r['contact_check']=='wrong']
    passed=(tab['all']['retained']==53 and tab['gain']['retained']==9 and tab['loss']['retained']==4
        and verdict['fixed']['correct']==3 and not (permits or rejects or unknown or new_errors)
        and all(v['check']=='correct' for v in focus.values()) and not verdict['all']['unknown'])
    return dict(focus=focus,hypothesis=all(v['ok'] for v in focus.values()),groups=groups,
        status_by_previous=verdict,contacts_added=new_errors,pairs=tab,candidate_pass=passed,
        protections={n:q for n,q in pairs.items() if q['kind']=='loss' and q['valid']},
        unordered=sum(not p['s'] for p in pairs.values()),missing=len(data['missing']),
        unordered_valid=sum(not p['s'] and p['valid'] for p in pairs.values()),
        false_permit=permits,false_reject=rejects,safety_unknown=unknown)
def audit(data,s):
    a=data['arms'];p=data['pairs']
    assert len(a)==610 and len(p)==448 and s['missing']==62 and len(s['protections'])==4
    assert [s['pairs'][k]['before'] for k in ('all','gain','loss','collision')]==[53,9,4,40]
    assert sum(s['status_by_previous']['all'].values())==610 and s['unordered']==386
    for n,r in a.items():
        for z in r['points'].values():
            v=np.asarray(z['values'])
            for u,m in enumerate(z['by_command']):
                x,y,b,e=v[u::2];R,H,I=np.asarray(m)
                assert max(np.abs(I-e+b+y-x).max(),np.abs(R+H-e+x).max(),
                     np.abs(R-(y-x+I*.5)).max(),np.abs(H-(b-x+I*.5)).max())<=1e-9
    for n,r in s['focus'].items():
        good=r['j']==r['reference']
        for t,c in [(r['reference'],4+r['side'])]+([] if r['side'] else [(101,0)]):
            if str(t) not in a[n]['points']:good=False;continue
            for b in a[n]['points'][str(t)]['by_command']:
                R,H,I=(v[c] for v in b)
                good=good and abs(R)>abs(H)+EPS and R*(R+H)>0
        assert good==r['ok']
    for n,r in p.items():
        if not (r['s'] and r['valid']):continue
        assert r['candidate']==(min(r['s']*v for v in r['interval'])>EPS)
