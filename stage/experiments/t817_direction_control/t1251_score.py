"""Observed proximity is decoded only here, after both series were sealed."""
from t1178_control import *
from t1240_response import resource
import itertools,math,gzip,numpy as np
X=R/'t1250_segment_risk'
def sg(x):
    return 1 if x>1e-10 else -1 if x< -1e-10 else 0
def decode(jobs,cold,out):
    assert (out/'SEAL.json').is_file()
    ans={}
    for j,(n,k,f,L) in enumerate(jobs):
        if j%6==0:resource(out)
        with gzip.open(ROOT/f/'ticks.jsonl.gz','rb') as stream:
            if cold:
                vals=[]
                for step,line in enumerate(stream,1):
                    if step<=100*k:continue
                    r=json.loads(line)
                    assert r['step']==step and abs(r['time']-step/500)<1e-9 and len(r['terms'])==10
                    vals.append(r['terms'][6])
                y=np.asarray(vals,float)
            else:
                rows=list(map(json.loads,itertools.islice(stream,100*k,None)))
                assert np.array_equal(np.arange(100*k+1,100*k+L+1),[r['step'] for r in rows])
                y=np.array([r['terms'] for r in rows],float)[:,6].copy()
        assert len(y)==L and np.isfinite(y).all() and y.max()<=1e-10
        ans[n]=y
    return ans
def independent(pred,y):
    m=min(len(pred),len(y));inside=pred[:m,2]<0.
    result=[]
    for w in pred[:,:2].T:
        err=w[:m]-y[:m]
        result.append([math.fsum(err),math.fsum(w[m:])-math.fsum(y[m:]),
            math.fsum(err[inside]),math.fsum(err[~inside]),math.fsum(abs(err))])
    return result
def main_batch(arr,rec,table):
    import torch as t
    out={}
    names=[n for n,r in rec.items() if r['valid']]
    for j in range(0,len(names),64):
        keys=names[j:j+64];n0=len(keys)
        def gpu(x):return t.as_tensor(x,device='cuda',dtype=t.float64)
        pred=gpu(arr[[rec[n]['i'] for n in keys]])
        true=gpu(np.stack([np.pad(table[n],(0,1300-len(table[n]))) for n in keys]))
        idx=t.arange(1300,device='cuda')[None,:]
        common=(idx<gpu([rec[n]['T'] for n in keys])[:,None])&(idx<gpu([len(table[n]) for n in keys])[:,None])
        inside=pred[:,:,2]<0.
        e=pred[:,:,:2]-true[:,:,None]
        def sums(y,mask):return (y*mask[:,:,None]).sum(1)
        v=t.stack([sums(e,common),sums(e,~common),sums(e,common&inside),sums(e,common&~inside),sums(e.abs(),common)],2)
        assert v.is_cuda and v.shape==(n0,2,5) and t.isfinite(v).all()
        out.update(zip(keys,v.tolist()))
    return out
def weighted(rows,cold):
    if cold:
        def scalar(v):return v[1]-v[0] if len(v)==2 else math.fsum((v[3],-v[2],-v[1],v[0]))
        return [scalar(col) for col in zip(*rows)]
    return (np.array([-1.,1.] if len(rows)==2 else [1.,-1.,-1.,1.])@np.array(rows)).tolist()
def score(src,out,cold,parallel):
    role='INDEPENDENT' if cold else 'MAIN';tag='FORECAST' if cold else 'MAIN_FORECAST'
    verify(load(out/'SEAL.json')['files'])
    fc=load(out/(tag+'.json'));rec=fc['records'];raw=load(X/(role+'.json'))['data']
    traces=np.load(out/(tag+'_RAYS.npy'),allow_pickle=False,mmap_mode='r')
    jobs=[(n,k,f,raw['arms'][n]['actual_length']) for n,(k,f) in src['tasks'].items()]
    tab={n:y for part in parallel(out,role,cold,jobs,True) for n,y in part.items()}
    if not cold:gpu=main_batch(traces,rec,tab)
    arms={}
    for n,y in tab.items():
        r=rec[n];z=raw['arms'][n];assert r['valid']==z['valid']
        true=math.fsum(y) if cold else float(y.sum())
        assert abs(true-z['prox'])<=1e-9
        a=arms[n]=dict(valid=r['valid'],actual=len(y),true_prox=true,safe=z['safe'],event=z['event'],mm=z['mm'])
        if not r['valid']:continue
        err=independent(traces[r['i'],:r['T']],y) if cold else gpu[n]
        for j,w in enumerate(err):
            assert abs(w[0]+w[1]+true-r[('old','new')[j]])<1e-9 and abs(w[0]-w[2]-w[3])<1e-9
        a.update(errors=err,stop=r['T'],changed=r['changed'],inside=r['inside'],min_depth=r['min_depth'],
           pred_event=r['event'],permit=z['permit'][1],reject=z['reject'][1],contact_error=z['contact_error'][1],
           previous_fixed=z['old_error'] and not z['new_error'],previous_lost=not z['old_error'] and z['new_error'],prior_added=z['prior_added'])
    def one(key,v,group):
        old=raw[group][key];square=group=='squares'
        assert old['valid']==v['valid'] and old['names']==v['names']
        truth=old['actual'] if square else old['actual']['G']
        w=dict(**v,truth=truth)
        if not square:
            w['actual']=old['actual']
            if group=='registered':
                for col in ('supported','kind','confirmed','protection'):
                    if col in old:w[col]=old[col]
        if not v['valid']:return w
        names=v['names']
        w['event_error']=any(arms[n]['contact_error'] for n in names)
        w['changed']=any(arms[n]['changed'] for n in names)
        w['right']=[sg(g)*sg(truth)==1 for g in v['G']]
        assert w['right'][0]==old['right'][1]
        true_cost=weighted([[arms[n]['true_prox']] for n in names],cold)[0]
        assert square or abs(true_cost-old['actual']['prox'])<=1e-9
        w['true_prox']=true_cost;w['errors']=[];w['posthoc']=[]
        for j in (0,1):
            I,E,inside,outside=weighted([arms[n]['errors'][j][:4] for n in names],cold)
            y=weighted([[rec[n][('old','new')[j]]] for n in names],cold)[0]
            assert abs(I+E-y+true_cost)<=1e-9 and abs(inside+outside-I)<1e-9
            if not square:assert abs(y-v['prox'][j])<1e-9
            w['errors'].append(dict(intensity=I,exposure=E,inside=inside,outside=outside,prox=I+E,G=v['G'][j]-truth))
            # Isolated post-hoc subtraction only. Never used to build a forecast.
            w['posthoc'].append([sg(v['G'][j]-e)*sg(truth)==1 for e in (I,E,I+E)])
        if not square:assert w['s']==old['versions'][1]['s']
        return w
    data=dict(arms=arms,rows=sum(100*k+L for n,k,f,L in jobs),fields=['I','E','inside_I','outside_I','absolute_steps'],
           counts=fc['counts'])
    for col,key in [('pairs','orders'),('registered','registered'),('squares','squares')]:
        data[col]={i:one(i,v,col) for i,v in fc[key].items()}
    return data
def metrics(g):
    ok=[{i for i,v in g.items() if v['right'][j]} for j in (0,1)]
    def mae(j,what):return math.fsum(abs(v['errors'][j][what]) for v in g.values())/len(g)
    avg={k:[mae(0,k),mae(1,k)] for k in ['intensity','exposure','inside','outside','prox','G']}
    tests=[]
    for j in (0,1):
        row={}
        for i,name in enumerate(['intensity','exposure','both']):
            found={k for k,v in g.items() if v['posthoc'][j][i]}
            row[name]=dict(correct=len(found),fixed=sorted(found-ok[j]),lost=sorted(ok[j]-found))
        tests.append(row)
    def split(pool):
        y=[v['errors'][1] for v in pool.values()]
        return dict(n=len(y),intensity_larger=sum(abs(v['intensity'])>abs(v['exposure'])+1e-10 for v in y),
            exposure_larger=sum(abs(v['exposure'])>abs(v['intensity'])+1e-10 for v in y),
            opposed=sum(sg(v['intensity'])*sg(v['exposure'])<0 for v in y),
            event_error=sum(v['event_error'] for v in pool.values()))
    return dict(n=len(g),correct=list(map(len,ok)),fixed=sorted(ok[1]-ok[0]),lost=sorted(ok[0]-ok[1]),mae=avg,
        touched=sum(v['changed'] for v in g.values()),posthoc=tests,all=split(g),
        wrong=split({i:v for i,v in g.items() if i not in ok[1]}),remaining=sorted(set(g)-ok[1]),
        improved=sum(abs(v['errors'][1]['prox'])<abs(v['errors'][0]['prox'])-1e-10 for v in g.values()),
        worse=sum(abs(v['errors'][1]['prox'])>abs(v['errors'][0]['prox'])+1e-10 for v in g.values()))
def safety(g):
    z={k:v for k,v in g.items() if v['valid']}
    ordered={i:v for i,v in z.items() if v['actual']['s']}
    alarms={}
    for typ in ('clock','near','conflict'):
        positive={i for i,v in z.items() if v['actual'][typ]}
        rows=[]
        for j in (0,1):
            got={i for i,v in z.items() if v[typ][j]}
            rows.append(dict(tp=len(positive&got),lost=sorted(positive-got),false=sorted(got-positive),
                wrong_side=sorted(i for i in positive&got if z[i]['actual']['s']!=z[i]['s'])))
        alarms[typ]=rows
    return dict(valid=len(z),ordered=len(ordered),right=sum(v['s']==v['actual']['s'] for v in ordered.values()),
            unresolved=sorted(i for i,v in ordered.items() if v['s']!=v['actual']['s']),alarms=alarms)
def collect(data):
    f=data['pairs'];z=data['registered'];sq=data['squares'];a=data['arms']
    main={k:v for k,v in f.items() if v['complete']}
    registered={k:v for k,v in z.items() if v['complete'] and min(v['actual']['length'])>=100}
    full=metrics(main);reg=metrics(registered);inter=metrics({k:v for k,v in sq.items() if v['valid']})
    risk=safety(main);rr=safety(z)
    sub={typ:safety({k:v for k,v in z.items() if v['kind']==typ}) for typ in ('loss','gain','collision')}
    track={j:sorted(n for n,r in a.items() if r.get(j,False)) for j in ['permit','reject','previous_fixed','previous_lost','prior_added','contact_error']}
    mae=full['mae']
    local=all(mae[k][1]<mae[k][0] for k in ('intensity','prox')) and len(full['fixed'])>=14 and not full['lost']
    def clean(kind):
        return all(not (t[1]['lost'] or t[1]['false'] or t[1]['wrong_side']) for t in kind['alarms'].values())
    gates=dict(local=local,ranking=100*full['correct'][1]>=95*170 and mae['G'][1]<=mae['G'][0] and not full['lost'],
       registered=not reg['lost'] and reg['correct'][1]>=reg['correct'][0],interaction=inter['n']==64 and not inter['lost'] and inter['correct'][1]*100>=95*64,
       all_safe=risk['right']==26 and rr['right']==58,loss_gain=sub['loss']['right']==4 and sub['gain']['right']==9,
       zero_permits=not track['permit'],alarms=clean(risk) and clean(rr))
    return dict(primary=full,registered=reg,interactions=inter,tracking=track,risk=risk,registered_risk=rr,strata=sub,
       gate=gates,passed=all(gates.values()),trajectory=data['counts'],missing=sum(not v['valid'] for v in a.values()),
       same_support=sum(v['supported'] for v in z.values() if v['valid'] and v['actual']['s']),
       min_depth=min(r['min_depth'] for r in a.values() if r['valid']),missing_pairs=sum(not r['valid'] for r in f.values()),
       short=sum(v['valid'] and not v['complete'] for v in f.values()),rows=data['rows'])
def audit(data,s):
    assert len(data['arms'])==672 and data['rows']==987551 and s['missing']==62
    assert len(data['pairs'])==192 and len(data['registered'])==448 and len(data['squares'])==64
    assert [s['missing_pairs'],s['short'],s['same_support']]==[20,2,2]
    assert [s[j]['correct'][0] for j in ('primary','registered','interactions')]==[144,364,45]
    assert [s[j]['n'] for j in ('primary','registered','interactions')]==[170,404,58]
    assert s['primary']['posthoc'][0]['both']['correct']==163 and s['risk']['right']==23 and s['registered_risk']['right']==53
    for grp,title in [('pairs','primary'),('registered','registered'),('squares','interactions')]:
        g={i:v for i,v in data[grp].items() if v['valid'] and (grp=='squares' or v['complete'] and min(v['actual']['length'])>=100)}
        m=s[title]
        for j in (0,1):
            marks={i for i,r in g.items() if sg(r['G'][j])*sg(r['truth'])>0}
            assert len(marks)==m['correct'][j]
            if j:assert sorted(set(g)-marks)==m['remaining']
            for name in ('intensity','exposure','prox','G'):
                assert abs(sum(abs(v['errors'][j][name]) for v in g.values())/len(g)-m['mae'][name][j])<1e-9
    assert s['passed']==all(s['gate'].values())
