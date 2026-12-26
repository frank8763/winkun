"""Read-only attribution. R never enters a forecast, policy or return estimator."""
from t1178_control import *
import numpy as np
from t1240_response import resource
from t1243_score import cards
from t1253_shape import sources,mmap,path
from t1258_bound import disputes,gpu,clocks
from t1246_cross import save
from t1255_score import flags
J=R/'t1254_yaw_joint'
V=R/'t1256_lateral_prefix'
T=R/'t1257b_array_acceptance'
Z=R/'t1257a_score_continuation'
def point(spec,g,h,y,cold):
    j,k,b=spec
    m=np.array([v[j-1,k] for v in g])
    lo,hi=map(float,h)
    assert lo<=min(m[0],m[1]) and max(m[0],m[1])<=hi
    if cold:
        a,s,v,c,r=m.tolist()
        delta=[s-a,v-a,c-v,c-s,(c-v)-(s-a),r-c]
        test=[(x<50. if b else x<=0.) for x in (a,s,v,c,r)]
        forced=(hi<50. if test[0] else lo>=50.) if b else (hi<=0. if test[0] else lo>0.)
    else:
        mat=np.array([[-1,1,0,0,0],[-1,0,1,0,0],[0,0,-1,1,0],[0,-1,0,1,0],[1,-1,-1,1,0],[0,0,0,-1,1]])
        delta=(mat@m).tolist()
        test=(m<50. if b else m<=0.).tolist()
        forced=bool((lo>=50. or hi<50.) if b else (lo>0. or hi<=0.))
    assert test[0]!=test[-1]
    assert not forced or test[1]==test[0]
    assert abs(sum([m[0],delta[0],delta[1],delta[4],delta[5]])-m[4])<=1e-9
    return dict(step=j,person=k,boundary=b,mm=m.tolist(),error_mrad=(y*1000).tolist(),interval_mm=[lo,hi],
                verdict='excluded' if forced else 'witness' if test[1]==test[4] else 'unresolved',
                changes=delta,opposed=min(abs(delta[0]),abs(delta[1]))>1e-9 and delta[0]*delta[1]<0.,signals=test)
def record(n,base,p,v,real,q,ans,probes,cold):
    full,bounds,err=ans;L=len(p)
    assert L==len(v)==len(real)==len(q)==len(full)==base['L']
    assert full.shape==(L,2,2,5) and len(bounds)==len(err)==len(probes)
    gap=[p.min(2),full[:,0].min(2),v.min(2),full[:,1].min(2),real[:,:2]]
    angle=abs(q[:,[7,9]]-real[:,4:6])
    for a,b in ((p,full[:,0]),(v,full[:,1])):
        assert np.max(abs(a[:,:,:3]-b[:,:,:3]))<=1e-9
        assert np.max(abs(a[:,:,3:]-b[:,:,3:])-125.*angle[:,None,:])<=1e-9
    e=[];f=[];safe=[];mn=[]
    for i,m in enumerate(gap):
        contact,clock=clocks(m,cold);e.append(contact);f.append(clock)
        safe.append(not any(clock) and not contact[1])
        mn.append(m[:contact[1] or L].min(0).tolist())
        if i in (0,2,4):
            j=min(i,3)
            assert contact==base['events'][j] and clock==base['first50'][j] and safe[-1]==base['safe'][j],(n,i)
    pts=[]
    for i,key in enumerate(probes):
        j,k,_=key
        assert np.max(abs(err[i]-angle[j-1]))<1e-9
        u=point(key,gap,bounds[i],err[i],cold)
        u['nearest']=[int(x[j-1,k].argmin()) for x in (p,full[:,0],v,full[:,1])]
        pts.append(u)
    return dict(events=e,first50=f,safe=safe,minima=mn,points=pts,L=L,start=base['start'],
        truncated=[bool(0<t<L) for _,t in e],valid=True),np.stack(gap[1:4:2],1)
def directions(arms,pairs,cold):
    out={}
    for key,item in pairs.items():
        a,b=[arms[n] for n in item['names']]
        if cold:
            signs=[(int(v)-int(u)) or (int(bool(x[1]))-int(bool(y[1]))) for u,v,x,y in zip(a['safe'],b['safe'],a['events'],b['events'])]
        else:
            order=np.array([[2 if yes else int(t[1]==0) for yes,t in zip(r['safe'],r['events'])] for r in (a,b)])
            signs=np.sign(order[1]-order[0]).tolist()
        assert [signs[i] for i in (0,2,4)]==[item['s'][i] for i in (0,2,3)]
        out[key]=dict(kind=item['kind'],names=item['names'],signs=signs,target=item['truth'],conflict=item['conflict'],support=item['supported'])
    return out
def summary(arms,pairs,cold):
    # Reuse independently implemented T1255 tests, passing the measured column last.
    table={};names=set(arms)
    for i,lab in [(0,'P_S'),(2,'V_C')]:
        sub={n:{key:[v[key][u] for u in (i,i,i+1,4)] for key in ('events','first50','safe')} for n,v in arms.items()}
        h=flags(sub,cold);t=table[lab]={}
        for key in ['role','exact','front50','rear50','safe','front_clock','rear_clock']:
            a,_,b=h[key]
            t[key]=dict(correct=[len(a),len(b)],fixed=sorted(b-a),lost=sorted(a-b),remaining=sorted(names-b))
        for key in ['permit','rear_to_front','Jrear_to_Tfront']:
            a,_,b=h[key];t[key]=dict(before=sorted(a),after=sorted(b),added=sorted(b-a))
    focus={}
    prev=load(T/'RESULT.json')['summary']
    for key,rec in prev['focus'].items():
        n=rec['name'];row=arms[n];k=int(rec['wheel'] is None)
        pt=[u for u in row['points'] if u['person']==k and u['boundary']==50]
        assert len(pt)==1
        ticks=[z[k] for z in row['first50']]
        focus[key]=dict(name=n,clock=ticks,point=pt[0],front=k==0,fixed=ticks[1]==ticks[4])
    assert len(focus)==3 and sum(u['front'] for u in focus.values())==2
    old=load(V/'RESULT.json')['summary']['keys']
    track={tag:{n:{k:arms[n][k] for k in ('events','first50','safe')} for n in old[tag]}
           for tag in ('six','four','front_lost','rear_lost')}
    risk={}
    for label,N in [('gain',9),('loss',4)]:
        z=[v for v in pairs.values() if v['kind']==label]
        assert len(z)==N
        risk[label]=dict(n=len(z),correct=[sum(p['signs'][j]==p['target'] for p in z) for j in range(5)],
                        conflict=sum(bool(p['conflict']) for p in z),supported=sum(bool(p['support']) for p in z))
    probes=[p for row in arms.values() for p in row['points']]
    agg={}
    for name,cut,person in [('contact',0,None),('front50',50,0),('rear50',50,1)]:
        z=[v for v in probes if v['boundary']==cut and (person is None or v['person']==person)]
        agg[name]=dict(n=len(z),opposed=sum(v['opposed'] for v in z),
           restored=[sum(v['signals'][j]==v['signals'][4] for v in z) for j in range(5)],
           **{k:sum(v['verdict']==k for v in z) for k in ('excluded','witness','unresolved')})
    t=table['P_S']
    gates=dict(both_front=all(r['fixed'] for r in focus.values() if r['front']),
        retain=not any(t[k]['lost'] for k in ('role','exact','front50','rear50','safe','front_clock','rear_clock')),
        no_new_permit=not t['permit']['added'],no_conversion=not t['rear_to_front']['added'] and not t['Jrear_to_Tfront']['after'],
        protection=all(rec['correct'][1]==rec['n'] for rec in risk.values()))
    assert t['exact']['correct'][0]==426 and t['front_clock']['correct'][0]==429 and t['rear_clock']['correct'][0]==488
    assert len(arms)==610 and len(pairs)==13 and len(probes)<=610*4
    assert agg['front50']['n']==610-429 and agg['rear50']['n']==610-488
    return dict(n=len(arms),missing=672-len(arms),tables=table,focus=focus,track=track,risk=risk,probes=agg,
       evaluated_midpoints=32*len(probes),truncated=[sum(r['truncated'][i] for r in arms.values()) for i in range(5)],
       safe_counts=[sum(r['safe'][i] for r in arms.values()) for i in range(5)],gates=gates,hypothesis=all(gates.values()),
       actor_authorized=False,frozen_return={k:[v['correct'][0],v['n']] for k,v in prev['rank'].items()},
       registered_conflict=prev['risk']['registered']['conflict'],registered_support=prev['risk']['registered']['support'])
def score(src,out,name,parallel,h):
    cold=name=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    idx=load(J/(tag+'.json'))['index'];book=cards(src)
    hist=load(V/(name+'.json'))['data'];prev=hist['arms']
    earlier=load(T/(name+'.json'))['data']['arms']
    geom=mmap(J/(tag+'_FIVE.npy'));lat=mmap(V/(name+'_LATERAL.npy'))
    truth=mmap((Z if cold else T)/(name+'_MEASURED.npy'))
    assert truth.shape==(547521,6) and lat.shape==(545173,2,5)
    jobs=[];ticks=0;off=0
    for n,v in sorted(idx.items()):
        r=prev[n];t=earlier[n];assert r['valid']==t['valid']==v['valid']
        if not v['valid']:
            assert n in h['missing'];continue
        i,k,L,_=h['index'][n][:4];assert i==len(jobs) and k==r['k'] and L==v['T']
        k,folder=src['tasks'][n]
        assert r['L']==t['L']==min(r['N'],L) and r['N']==t['ends'][2] and t['start']==off
        probes=disputes(r,cold);ticks+=100*k+r['N'];off+=r['N']
        jobs.append(((i,n,k,folder,book[n],L),v['index'],v['start'],r['N'],r['actual'],r['L'],probes))
    assert off==len(truth) and ticks==907121 and len(jobs)==610
    rows={n:y for group in parallel(out,name,cold,jobs,True) for n,y in group.items()}
    if not cold:gpu(rows,out)
    arrays=np.empty((545173,2,2));banks=sources(tag);arms={};at=0
    for job,ix,start,N,evt,L,probes in jobs:
        i,n=job[:2];s=earlier[n]['start'];assert at==prev[n]['start']
        if i%40==0:resource(out)
        q=path(banks,i,ix,L,cold)
        a,values=record(n,prev[n],geom[start:start+L],lat[at:at+L],truth[s:s+L],q,rows.pop(n),probes,cold)
        arms[n]=a;arrays[at:at+L]=values;at+=L
    assert not rows and at==len(arrays)
    pairs=directions(arms,hist['pairs'],cold)
    d=dict(arms=arms,pairs=pairs,missing=h['missing'],versions=['P','S','V','C','R'],columns=['S','C'],
       ticks=ticks,steps=at,change_order=['S-P','V-P','C-V','C-S','interaction','R-C'])
    return d,summary(arms,pairs,cold),save(out,name+'_SC',arrays)
