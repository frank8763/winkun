"""T1240. Scoring only after the two trajectory archives are sealed."""
from t1178_control import *
import math,numpy as np,collections
from t1165_compare import match
X=R/'t1238_risk_factors'
T=R/'t1236_handoff_feasibility'
F=R/'t1237_risk_direction/MAIN_FORECAST.json'
Q=1.9238976427636034
def sign(x):
    return int(x>1e-10)-int(x< -1e-10)
def contrast(a,b,cold):
    return [v-u for u,v in zip(a,b)] if cold else (np.asarray(b)-a).tolist()
def first_hit(h):
    if not any(h):return 'none'
    if h[0]==h[1]:return 'both'
    return 'front' if not h[1] or 0<h[0]<h[1] else 'rear'
def order_pair(a,b,cold):
    tru,old,new=[contrast(a[k],b[k],cold) for k in ['truth','old','new']]
    if cold:
        co=[sign(x)==sign(y) for x,y in zip(tru,old)]
        cn=[sign(x)==sign(y) for x,y in zip(tru,new)]
    else:
        v=np.array([tru,old,new]);sg=(abs(v)>1e-10)*np.sign(v)
        co,cn=(sg[1:]==sg[:1]).tolist()
    return dict(truth=tru,old=old,new=new,old_ok=co+[all(co)],new_ok=cn+[all(cn)])
def factorial(matrix,cold):
    if cold:
        return [list(z) for z in zip(*[(((c-a)+(d-b))/2,((b-a)+(d-c))/2,(d-c)-(b-a)) for a,b,c,d in zip(*matrix)])]
    return (np.array([[-.5,-.5,.5,.5],[-.5,.5,-.5,.5],[1.,-1.,-1.,1.]])@np.array(matrix)).tolist()
def score(src,pred,cold):
    file='INDEPENDENT.json' if cold else 'MAIN.json'
    old=load(F)['forecasts']
    prev=load(X/file)['data'];orig=load(T/file)['findings']['arms']
    support=load(T/'RESULT.json')['labels']
    cases={};pairs={};facts={};loss={}
    for name,z in pred.items():
        k,path=src['tasks'][name];q=orig[path];truth=prev['cases'][name]
        assert [z['ids'],z['action']]==old[name][:2]
        full=truth['steps']==300
        event=q['end'] if q['steps']<=100*k+300 and q['end'] in ('front','rear') else 'none'
        assert full or event!='none'
        v=z['readout'];prior=old[name][2]
        assert (v is None)==(prior is None)
        row=cases[name]=dict(full=full,valid=v is not None,event=event,h=z['ids'][0],k=k)
        if v is None:continue
        mu,sd,pc,role=prior
        m=v['minimum']
        row.update(pred_event=first_hit(v['hit']),prior_event=['none','front','rear'][role],parts=v['part'],clock=v['clock'])
        if full:row.update(truth=truth['mm'],old=mu,new=m)
        if cold:
            bound=min(t-Q*r for t,r in zip(m,sd))
            loss[name]=10*max(0.,(50-bound)/50)**2+5*pc
        else:
            diff=np.array(sd)*Q+50-np.array(m)
            loss[name]=float(max(0.,float(diff.max()))**2/250+pc*5)
    for name,(l,r) in src['pairs'].items():
        a,b=cases[l],cases[r];prevrow=prev['pairs'][name]
        assert a['h']==b['h']==prevrow['h']
        valid=a['valid'] and b['valid'];complete=a['full'] and b['full']
        assert complete==prevrow['full'] and valid==(prevrow['old'] is not None)
        p=pairs[name]=dict(valid=valid,full=complete,group=prevrow['group'],kind=prevrow['kind'],s=prevrow['safer'],
                        support=support[name]['same_line'],h=a['h'],delta=None)
        if valid:
            p['old']=prevrow['old']
            p['new']=math.fsum([prevrow['base'],loss[l],-loss[r]]) if cold else float(prevrow['base']-(loss[r]-loss[l]))
        if complete and valid:
            p['delta']=order_pair(a,b,cold)
            assert max(abs(x-y) for x,y in zip(p['delta']['truth'],prevrow['actual_difference']))<=1e-9
        if p['group'] in ('N6','F6'):
            group,arm=name.rsplit('-B',1)
            facts.setdefault(group,{})[int(arm)]=r
    assert len(facts)==64
    groups={}
    for n,reg in facts.items():
        assert set(reg)=={1,2,3,4}
        keys=[reg[j] for j in range(1,5)]
        rows=[cases[x] for x in keys]
        assert len({r['h'] for r in rows})==1
        expected=np.asarray([[.16,.07],[.16,-.9],[.76,.07],[.76,-.9]],dtype='f4').astype(float)
        assert np.array_equal(expected,[pred[x]['action'] for x in keys])
        full=all(r['full'] for r in rows);ok=all(r['valid'] for r in rows)
        g=groups[n]=dict(valid=ok,full=full)
        if full and ok:
            effects={k:factorial([r[k] for r in rows],cold) for k in ['truth','old','new']}
            g['gap']=[order_pair({k:[0.,0.] for k in effects},{k:m[i] for k,m in effects.items()},cold) for i in range(3)]
            g['motion']=factorial([np.asarray(pred[key]['readout']['motion']).ravel().tolist() for key in keys],cold)
    return dict(cases=cases,pairs=pairs,groups=groups)
def metric(rows):
    ans=dict(n=len(rows))
    if not rows:return ans
    for key in ('old','new'):
        x=np.array([r[key] for r in rows])
        y=np.array([r['truth'] for r in rows])
        ans[key]=dict(mae=np.mean(abs(x-y),0).tolist(),correct=np.array([r[key+'_ok'] for r in rows]).sum(0).tolist())
    a,b=[np.array([r[key+'_ok'] for r in rows]) for key in ('old','new')]
    ans.update(fixed=(~a&b).sum(0).tolist(),lost=(a&~b).sum(0).tolist())
    return ans
def collect(v):
    cases=v['cases'];pairs=v['pairs'];groups=v['groups']
    sub={};effects={};util={}
    for name in ['all','N6','F6','E5','D6','LH','RH','gain','loss','collision']:
        p=[q for q in pairs.values() if name=='all' or q['group']==name or q['kind']==name]
        valid=[r for r in p if r['valid']]
        sub[name]=dict(total=len(p),complete=sum(r['full'] for r in p),available=len(valid),
                       signal=metric([q['delta'] for q in p if q['delta'] is not None]))
        if name in ('gain','loss','collision'):
            for tag,rs in [(name,valid),(name+'_full',[u for u in valid if u['full']])]:
                old={i for i,q in enumerate(rs) if sign(q['old'])==q['s']}
                new={i for i,q in enumerate(rs) if sign(q['new'])==q['s']}
                util[tag]=dict(n=len(rs),old=len(old),new=len(new),kept=len(old&new),corrected=len(new-old),
                   lost=len(old-new),new_supported=sum(rs[i]['support'] for i in new))
    for tag in ('all','N6','F6'):
        gs=[g for n,g in groups.items() if tag=='all' or n.startswith(tag+':')]
        all4=[g for g in gs if 'gap' in g]
        effects[tag]=dict(total=len(gs),full=sum(v['full'] for v in gs),available=sum(v['valid'] for v in gs),
                          results=[metric([g['gap'][i] for g in all4]) for i in range(3)],
                          motion_median=np.median([g['motion'] for g in all4],0).tolist() if all4 else None)
    valid=[c for c in cases.values() if c['valid']]
    full=[c for c in valid if c['full']]
    gap={};hit={}
    y=np.array([r['truth'] for r in full])
    for key in ('old','new'):
        x=np.array([r[key] for r in full]);truth=y.min(1)>=50;permit=x.min(1)>=50
        gap[key]=dict(mae=abs(x-y).mean(0).tolist(),safe=int(truth.sum()),permit=int(permit.sum()),false_clear=int((permit&~truth).sum()),
                   false_block=int((truth&~permit).sum()),both=int((permit&truth).sum()))
    for key in ('prior_event','pred_event'):
        hit[key]={}
        for name,rs in [('all',valid),('full',full),('early',[r for r in valid if not r['full']])]:
            hit[key][name]={}
            for who in ['front','rear','none']:
                subrows=[r for r in rs if r['event']==who]
                hit[key][name][who]=dict(n=len(subrows),by_role=dict(collections.Counter(r[key] for r in subrows)))
    clean=sub['all']['signal']
    mechanism=all(b<a for a,b in zip(clean['old']['mae'],clean['new']['mae'])) and clean['new']['correct'][-1]>clean['old']['correct'][-1]
    retained=util['gain']['kept']+util['collision']['kept']
    return dict(arms=len(cases),available=len(valid),complete=sum(c['full'] for c in cases.values()),valid_full=len(full),
        paired=sub,factorial=effects,utility=util,absolute=gap,hits=hit,prior_correct_kept=retained,mechanism_improved=mechanism,
        required_directions_met=retained==32 and util['loss']['new']==4)
def check_totals(cold,report):
    rs=[q['delta'] for q in cold['pairs'].values() if q['delta'] is not None]
    z=report['paired']['all']['signal']
    assert len(rs)==z['n']
    for tag in ('old','new'):
        for j in (0,1):
            v=math.fsum(abs(q[tag][j]-q['truth'][j]) for q in rs)/len(rs)
            assert abs(v-z[tag]['mae'][j])<1e-9
        assert sum(all(sign(x)==sign(y) for x,y in zip(q[tag],q['truth'])) for q in rs)==z[tag]['correct'][2]
    assert report['available']==610 and report['arms']==672 and report['valid_full']==529
    assert report['paired']['all']['complete']==352 and report['paired']['all']['available']==406
    assert report['utility']['gain']['old']==6 and report['utility']['collision']['old']==26
