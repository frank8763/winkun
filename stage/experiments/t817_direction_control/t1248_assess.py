"""Real trajectories are decoded only inside scoring workers after the complete prediction seal."""
from t1178_control import *
from t1248_tick import X,EPS,sign,route,read,resource
from t1244_math import cpu,tensor
import numpy as np,math,itertools,gzip
def decode(jobs,cold,out):
    tab={}
    for i,(n,k,folder,T,act) in enumerate(jobs):
        if i%6==0:resource(out)
        t0=100*k
        with gzip.open(ROOT/folder/'ticks.jsonl.gz','rb') as stream:
            if cold:rows=[json.loads(q) for q in itertools.islice(stream,t0-1,t0+T)]
            else:rows=list(map(json.loads,list(itertools.islice(stream,t0-1,t0+T))))
        assert len(rows)==T+1 and not any(r['contact'] for r in rows)
        assert all(r['step']==t0+j and abs(r['time']-.002*(t0+j))<1e-9 for j,r in enumerate(rows))
        assert all(r['entered']==act for r in rows[1:])
        q=np.array([r['qpos'][:13] for r in rows])
        cmd=np.array([r['entered'] for r in rows[1:]]).reshape(-1,2)
        ctrl=np.array([r['ctrl'][2:4] for r in rows[1:]]).reshape(-1,2)
        tab[n]=(cpu(q,cmd) if cold else (q,cmd),ctrl)
    return tab
def score(src,out,cold,parallel):
    tag=route(cold);name='INDEPENDENT' if cold else 'MAIN'
    fc=load(out/(tag+'.json'));records=fc['records'];trace=read(out/(tag+'_SERIES.npy'))
    old=load(X/(name+'.json'))['data'];jobs=[]
    for n,v in old['arms'].items():
        meta=records[n];k,f=src['tasks'][n]
        event,t=v['native']
        T=min(meta['T'],100 if t is None else t-1)
        assert T>=0
        jobs.append((n,k,f,T,meta['act']))
    shards=parallel(out,name,cold,jobs,True)
    tab={n:v for chunk in shards for n,v in chunk.items()}
    assert len(tab)==610
    if not cold:
        estimates=tensor([tab[n][0] for n,*other in jobs],'cuda')
    arms={};rows=0
    for idx,(n,k,folder,T,act) in enumerate(jobs):
        (real,ctrl)=tab[n];meta=records[n];z=old['arms'][n]
        x,expected=real if cold else estimates[idx]
        assert np.max(abs(expected-ctrl),initial=0.)<=1e-9
        assert np.max(abs(ctrl-np.array(meta['target'])),initial=0.)<=1e-9
        assert len(x)==T+1;rows+=T+1
        actual=x[:,[0,3,4]];pred=trace[meta['i'],:T+1,:4,:3]
        if cold:
            errors=np.stack([pred[:,j]-actual for j in range(4)],axis=1)
        else:
            errors=np.subtract(pred,actual[:,None,:])
        if T==100 and z['j']>=101:
            sealed=z['points']['101']
            assert np.max(abs(np.asarray(sealed['values'])[::2][:,[0,2,3]]-pred[-1]))<=1e-9
            assert np.max(abs(np.asarray(sealed['by_command'])[0,0,[0,2,3]]-trace[meta['i'],100,6,:3]))<=1e-9
        arms[n]=dict(T=T,native=z['native'],old_error=z['old_error'],new_error=z['new_error'],
           check=z['contact_check'],candidate=z['candidate'],actual_safety=z['actual_safety'],
           candidate_safety=z['candidate_safety'],actual=actual[-1].tolist(),pred=pred[-1].tolist(),
           signed_errors=errors[-1].tolist(),mae_curve=np.abs(errors[1:]).mean(0).tolist() if T else None,
           improvement=sign(abs(errors[-1,0,0])-abs(errors[-1,1,0])) if T==100 else None)
    pairs={}
    for key,v in fc['orders'].items():
        item=pairs[key]=dict(**v)
        if not v['valid']:continue
        left,right=(arms[n] for n in v['names'])
        item['length']=min(left['T'],right['T'])
        if item['length']<100:continue
        if cold:
            ref=right['actual'][0]-left['actual'][0]
            est=[b[0]-a[0] for a,b in zip(left['pred'],right['pred'])]
        else:
            ref=float(np.diff([left['actual'][0],right['actual'][0]])[0])
            est=np.diff(np.asarray([left['pred'],right['pred']])[:,:,0],axis=0)[0].tolist()
        errors=[abs(x-ref) for x in est]
        item.update(truth=ref,contrast=est,errors=errors,direction=sign(ref),
           right=[sign(x)==sign(ref) for x in est],improvement=sign(errors[0]-errors[1]))
    assert len(src['pairs'])==448 and old['pairs'].keys()==src['pairs'].keys()
    assert len(old['missing'])==62 and rows<=610*101
    return dict(arms=arms,pairs=pairs,registered=old['pairs'],focus=fc['focus'],missing=old['missing'],actual_rows=rows)
def collect(data):
    a=data['arms'];p=data['pairs'];reg=data['registered']
    def movements(g):
        full=[v for v in g if v['T']==100]
        return dict(n=len(g),complete=len(full),improved=sum(v['improvement']==1 for v in full),
            worsened=sum(v['improvement']==-1 for v in full),same=sum(v['improvement']==0 for v in full),
            mae=np.abs(np.array([v['signed_errors'] for v in full])).mean(0).tolist() if full else None)
    ar=dict(all=movements(list(a.values())))
    for key,mode in [('previous_fixed',(True,False)),('previous_lost',(False,True)),('persistent',(True,True))]:
        names=sorted(n for n,v in a.items() if (v['old_error'],v['new_error'])==mode)
        ar[key]=dict(**movements([a[n] for n in names]),names=names)
    added=sorted(n for n,v in a.items() if not v['new_error'] and v['check']=='wrong')
    ar['added']=dict(**movements([a[n] for n in added]),names=added)
    allpairs=list(p.values())
    complete=[v for v in allpairs if v.get('length')==100]
    definite=[r for r in complete if r['direction']]
    def accuracy(g):
        ok=[sum(r['right'][i] for r in g) for i in range(4)]
        return dict(n=len(g),correct=ok,
           fixed=sum(not r['right'][0] and r['right'][1] for r in g),
           lost=sum(r['right'][0] and not r['right'][1] for r in g),
           error_improved=sum(r['improvement']==1 for r in g),error_worsened=sum(r['improvement']==-1 for r in g),
           mae=np.mean([r['errors'] for r in g],axis=0).tolist() if g else None)
    def onset(field):
        sub=[r for r in complete if r[field]['split']]
        z=[r[field] for r in sub]
        by={}
        for r in sub:by.setdefault((r['k'],r['history']),[]).append(int(r[field]['ok']))
        def relation(v):
            x=v['clocks']['X'][1];m=v['clocks']['M'][1]
            return 'never' if m is None else 'before' if m<x else 'same' if m==x else 'after'
        return dict(split=len(z),met=sum(v['ok'] for v in z),not_dominant=sum(not v['larger'] for v in z),
            relation={s:sum(relation(v)==s for v in z) for s in ('before','same','after','never')},
            histories=len(by),history_weighted=math.fsum(sum(t)/len(t) for t in by.values())/len(by) if by else None,
            clock_available={k:sum(v['clocks'][k][1] is not None for v in z) for k in ['Fl','Fr','X','M','P']})
    timing={k:onset(k) for k in ['mean','H0','H1']}
    focus=p[data['focus']]
    focus_ok=focus['mean'].get('ok',False)
    w=timing['mean']
    def counts(group):
        g=[r for r in reg.values() if r['s'] and group in ('all',r['kind'])]
        z=[v for v in g if v['valid']]
        return dict(n=len(g),valid=len(z),kept=sum(v['candidate'] for v in z),
            same_support=sum(v['supported'] for v in z),all8=sum(v['all_eight'] for v in z))
    return dict(focus=focus,case_pass=focus_ok,cohort_pass=bool(focus_ok and 2*w['met']>w['split']),
        timing=timing,arms=ar,total=len(p),pair_histories=len({(r['k'],r['history']) for r in allpairs}),
        eligible_histories=len({(r['k'],r['history']) for r in complete}),
        incomplete=sum(r['valid'] and r.get('length')!=100 for r in allpairs),missing_pairs=sum(not r['valid'] for r in allpairs),
        fork_mismatch=sum(v['valid'] and not v['same_fork'] for v in allpairs),
        actual=accuracy(complete),directional=accuracy(definite),split_actual=accuracy([v for v in complete if v['mean']['split']]),
        registered={k:counts(k) for k in ['all','gain','loss','collision']},
        protection={n:r for n,r in reg.items() if r['valid'] and r['kind']=='loss'},
        unordered=sum(not r['s'] for r in reg.values()),
        false_permit=sum(v['candidate_safety']=='pass' and v['actual_safety']=='breach' for v in a.values()),
        false_reject=sum(v['candidate_safety']=='breach' and v['actual_safety']=='pass' for v in a.values()),
        safety_unknown=sum(v['candidate_safety']=='unknown' for v in a.values()),
        contact={k:sum(r['check']==k for r in a.values()) for k in ['correct','wrong','unknown']},
        actual_rows=data['actual_rows'])
def audit(data,s):
    a=data['arms'];reg=data['registered']
    assert len(a)==610 and len(data['missing'])==62 and len(reg)==448
    assert [s['registered'][k]['kept'] for k in ('all','gain','loss','collision')]==[48,9,4,35]
    assert s['registered']['all']['same_support']==2 and s['contact']==dict(correct=467,wrong=6,unknown=137)
    assert len(s['protection'])==4 and len(s['arms']['added']['names'])==3
    assert s['total']==s['actual']['n']+s['incomplete']+s['missing_pairs']
    assert s['focus']['same_fork'] and s['focus']['length']==100
    z=[v for v in data['pairs'].values() if v.get('length')==100]
    for field in ('mean','H0','H1'):
        pool=[v[field] for v in z if v[field]['split']]
        valid=[]
        for v in pool:
            x,m,p=[v['clocks'][k][1] for k in ('X','M','P')]
            ok=v['larger'] and m is not None and m<=x and (p is None or p>m)
            assert ok==v['ok']
            valid.append(ok)
        assert [len(pool),sum(valid)]==[s['timing'][field]['split'],s['timing'][field]['met']]
    for j,mae in enumerate(s['actual']['mae'] or []):
        errors=[abs((a[v['names'][1]]['signed_errors'][j][0]-a[v['names'][0]]['signed_errors'][j][0])) for v in z]
        assert abs(math.fsum(errors)/len(errors)-mae)<=1.e-9
