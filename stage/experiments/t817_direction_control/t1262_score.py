"""T1262. Post-seal score of expected returns and pedestrian attribution only."""
from t1178_control import *
from t1240_response import resource
from t1243_score import cards,decode as native
from t1251_rays import cold_rays,tensor_rays
from t1262_expect import D0,I,P,B,A
import math,numpy as np

def sg(x):return 1 if x>1e-10 else -1 if x< -1e-10 else 0
def rays(q,w,cold):
    fn=cold_rays if cold else tensor_rays
    p,q2=[fn(q,w[:,j:j+1])[:,1] for j in range(2)]
    if cold:
        j=np.minimum(p,q2)
        vals=[math.fsum(v) for v in (p,q2,j,(p+j-q2)*.5,(q2+j-p)*.5)]
    else:
        from torch import as_tensor
        a=as_tensor(np.stack([p,q2]),device='cuda')
        z=a.amin(0)
        from torch import stack
        m=stack([a[0],a[1],z,a[0]*.5+(z-a[1])*.5,a[1]*.5+(z-a[0])*.5])
        vals=m.sum(1).tolist()
    assert abs(vals[2]-vals[3]-vals[4])<1e-9
    return vals
def decode(jobs,cold,out):
    assert (out/'SEAL.json').is_file()
    result={}
    for j,job in enumerate(jobs):
        if j%7==0:resource(out)
        i,n,N,evt,q,w,*_=native(job,cold)
        assert len(q)==N+1 and len(w)==N
        result[n]=(N,evt,rays(q[1:],w,True) if cold else (q[1:],w))
    return result

def quality(rows,full):
    keys=sorted(full)
    g={k:rows[k] for k in keys}
    correct=[{k for k,r in g.items() if r['right'][j]} for j in range(3)]
    delta=[dict(fixed=sorted(correct[2]-c),lost=sorted(c-correct[2])) for c in correct[:2]]
    mae=[math.fsum(abs(v['G'][j]-v['truth']) for v in g.values())/len(g) for j in range(3)]
    return dict(total=len(rows),available=sum(v['valid'] for v in rows.values()),n=len(g),correct=[len(v) for v in correct],
                mae=mae,vs_P=delta[0],vs_D=delta[1],wrong=sorted(set(keys)-correct[2]),
                missing=sorted(k for k,v in rows.items() if not v['valid']),short=sorted(k for k,v in rows.items() if v['valid'] and k not in g))

def score(src,out,role,parallel):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    fc=load(out/(tag+'.json'));z=fc['arms'];r0=load(D0/'FORECAST.json')['records']
    audit=load(A/(role+'.json'))['data'];prev=load(D0/(role+'.json'))['summary']
    book=cards(src)
    jobs=[(z[n]['i'],n,k,f,book[n],(18-k)*100) for n,(k,f) in sorted(src['tasks'].items()) if z[n]['valid']]
    raw={n:v for block in parallel(out,role,cold,jobs,True) for n,v in block.items()}
    arms={};ticks=0
    for ix,(_,n,k,*_) in enumerate(jobs):
        if ix%32==0:resource(out)
        y=audit['arms'][n];N,evt,w=raw.pop(n)
        assert y['length']==N and evt==(y['end'] if y['end'] in ('front','rear') else 'none')
        ticks+=N+100*k
        vals=w if cold else rays(w[0],w[1],False)
        ray=vals+[y['ten'][6]-vals[2]]
        a=r0[n]['case'];q=z[n]
        dur=[float(a['stop']),q['duration'],float(N)]
        prox=[a['ten'][6],q['ten'][6],y['ten'][6]]
        col=[a['ten'][5],q['ten'][5],y['ten'][5]]
        arms[n]=dict(ray=ray,duration=dur,proximity=prox,collision=col,events=[a['event'],evt],
            clearance=[a['mm'],y['mm']],safe=[a['safe'],y['safe']],clock_D=a['first50'],hit=q['hit'])
    assert len(arms)==610 and ticks==907121 and not raw
    scores={}
    for field in ('duration','proximity','collision'):
        scores[field]=[math.fsum(abs(v[field][j]-v[field][2]) for v in arms.values())/len(arms) for j in (0,1)]
    scores['near_residual_mae']=math.fsum(abs(v['ray'][5]) for v in arms.values())/len(arms)
    groups={};tables={};cases={}
    for name,field in [('pairs','orders'),('registered','registered'),('squares','squares')]:
        rows=groups[name]={};full=[]
        for k,v in audit[name].items():
            h=fc['groups'][field][k];ns=v['names']
            assert h['valid']==v['valid'] and h['names']==ns
            r=rows[k]=dict(names=ns,valid=h['valid'])
            if not v['valid']:continue
            square=name=='squares'
            a,b=v['pred'] if square else (v['P']['G'],v['D']['G'])
            g=v['truth'] if square else v['G']
            values=[a,b,h['G']]
            r.update(truth=g,G=values,right=[sg(u)*sg(g)==1 for u in values])
            if square or v['complete']:full.append(k)
            if not square:
                r.update(s=v['direction'],pred_s=v['D']['direction'],support=v['support'],kind=v['kind'],
                     real_conflict=v['conflict'],E_conflict=v['D']['direction']*sg(h['G'])<0)
            if name=='registered' and v['direction'] and v['kind'] in ('loss','gain'):
                side=v['direction'];la,lb=[arms[n]['ray'] for n in ns]
                f,y,u=[side*(lb[j]-la[j]) for j in (3,4,5)]
                gain=side*g;near=side*(v['actual'][1]+v['actual'][4])
                assert abs(f+y+u-near)<=1e-9
                cases[k]=dict(kind=v['kind'],conflict=v['conflict'],safety=side==v['D']['direction'],
                     support=v['support'],safe_minus_other=gain,near=near,front=f,rear=y,unexplained=u,
                     without_front=gain-f,dominant=bool(f<0 and -f>abs(y)+abs(u) and gain-f>1e-10),
                     breach=[i for i,x in enumerate(v['mm'][int(v['safe'][0])]) if x<50])
        tables[name]=quality(rows,full)
    p,b,x=[tables[k] for k in ('pairs','registered','squares')]
    assert [t['n'] for t in (p,b,x)]==[170,404,58] and [t['correct'][:2] for t in (p,b,x)]==[[159,159],[397,397],[52,52]]
    assert len(cases)==13
    conflict={k:v for k,v in cases.items() if v['conflict']}
    assert len(conflict)==12 and all(v['safety'] and not v['support'] for v in cases.values())
    registered={k:v for k,v in groups['registered'].items() if v['valid'] and v['s']}
    assert len(registered)==58
    safety=dict(ordered=len(registered),matched=sum(t['s']==t['pred_s'] for t in registered.values()),
        real_conflicts=sum(t['real_conflict'] for t in registered.values()),pred_conflicts=sum(t['E_conflict'] for t in registered.values()),
        support=sum(bool(t['support']) for t in registered.values()),classification=sum(t['safe'][0]==t['safe'][1] for t in arms.values()),
        safe_count=sum(t['safe'][1] for t in arms.values()),permit=sum(t['safe'][0] and not t['safe'][1] for t in arms.values()),
        reject=sum(not t['safe'][0] and t['safe'][1] for t in arms.values()),conversion=sum(t['events']==['front','rear'] for t in arms.values()),
        fixed_metrics={k:v['correct'][1] for k,v in prev['metrics'].items() if not k.startswith('common')},
        protection={kind:sum(v['kind']==kind and v['safety'] for v in cases.values()) for kind in ('gain','loss')})
    assert safety['classification']==610 and safety['matched']==55 and safety['real_conflicts']==46
    def protected(t):return not t['vs_P']['lost'] and not t['vs_D']['lost'] and t['mae'][2]<=min(t['mae'][:2])
    focus={k:groups['pairs'][k] for k in ('12','37','86','120','133')}
    shared={k:v for k,v in groups['registered'].items() if k.startswith('N6:T1109-F0004-W1-V0-B')}
    assert len(shared)==4
    tests=dict(primary=p['correct'][2]>=162 and protected(p),registered=protected(b),
       interaction=x['n']==64 and x['correct'][2]*100>=95*64 and not x['vs_D']['lost'] and not x['vs_P']['lost'],
       keys=all(focus[k]['right'][2] for k in ('12','37','86')),
       arm_mae=all(scores[k][1]<=scores[k][0] for k in ('duration','proximity','collision')) and
          any(scores[k][1]<scores[k][0] for k in ('duration','proximity','collision')))
    summary=dict(tables=tables,errors=scores,ticks=ticks,ray_steps=sum(int(v['duration'][2]) for v in arms.values()),
            focus=focus,shared=shared,risk=safety,attribution=cases,
            front_count=sum(v['dominant'] for v in conflict.values()),front_test=all(v['dominant'] for v in conflict.values()),
            tests=tests,forecast_pass=all(tests.values()),actor_authorized=False,ambiguous_mass=sum(0<v['hit']<1 for v in arms.values()))
    return dict(arms=arms,groups=groups,ray_order=['front_only','rear_only','both','front_share','rear_share','residual'],
                arm_order=['D','E','actual'],return_order=['P','D','E']),summary
