"""Post-seal reconstruction of the missing true segment costs and audit by pair."""
from t1178_control import *
from t1240_response import resource,compare
import numpy as np,gzip,math
X=R/'t1249_return_transfer'
def sign(u):
    return 1 if u>1.e-10 else -1 if u< -1.e-10 else 0
def decode(jobs,cold,out):
    assert (out/'SEAL.json').is_file()
    records={}
    for i,(n,k,path,length) in enumerate(jobs):
        if i%5==0:resource(out)
        with gzip.open(ROOT/path/'ticks.jsonl.gz','rb') as f:
            if cold:
                trace=[]
                for j,line in enumerate(f,1):
                    if j<=k*100:continue
                    r=json.loads(line);v=r['terms']
                    assert len(v)==10 and r['step']==j and abs(j/500-r['time'])<=1e-9
                    trace.append([v[0],v[6],math.fsum(v[1:6]+v[7:]),v[5]])
                arr=np.array(trace,dtype=float)
            else:
                import itertools
                rows=list(map(json.loads,itertools.islice(f,k*100,None)))
                terms=np.asarray([r['terms'] for r in rows],dtype=float)
                assert np.array_equal(np.arange(1,length+1)+100*k,[r['step'] for r in rows])
                assert np.max(abs(terms.sum(1)-[r['reward'] for r in rows]))<1e-9
                arr=np.column_stack((terms[:,0],terms[:,6],terms[:,[1,2,3,4,5,7,8,9]].sum(1),terms[:,5]))
        assert arr.shape==(length,4) and np.isfinite(arr).all()
        records[n]=arr
    return records
def gpu_segments(names,tab):
    import torch as t
    results={}
    for start in range(0,len(names),48):
        part=names[start:start+48]
        arr=np.zeros((len(part),2,1300,4));clock=[]
        for j,pair in enumerate(part):
            xv,yv=(tab[n] for n in pair)
            arr[j,0,:len(xv)]=xv;arr[j,1,:len(yv)]=yv;clock.append(min(len(xv),len(yv)))
        a=t.tensor(arr,device='cuda',dtype=t.float64)
        v=a[:,1]-a[:,0]
        mask=t.arange(1300,device='cuda')[None,:]<t.tensor(clock,device='cuda')[:,None]
        both=t.stack([(v*mask[:,:,None]).sum(1),(v*(~mask[:,:,None])).sum(1)],1)
        assert both.is_cuda and t.isfinite(both).all()
        for k,r in zip(part,both.tolist()):results[tuple(k)]=r
    return results
def true_pair(x,y,prev,aa,bb,cold,gpu):
    m=min(len(x),len(y))
    if cold:
        common=[math.fsum(b)-math.fsum(a) for a,b in zip(x[:m].T,y[:m].T)]
        tail=[math.fsum(b)-math.fsum(a) for a,b in zip(x[m:].T,y[m:].T)]
        g=math.fsum(common[:3]+tail[:3]);p=common[1]+tail[1];c=math.fsum(common[:3]);t=math.fsum(tail[:3])
        s=int(bb['safe'])-int(aa['safe']) or int(aa['end'] in ('front','rear'))-int(bb['end'] in ('front','rear'))
        reverse=sign(g)*s<0
        clock=reverse and len(x)!=len(y) and sign(c)*s>0
        near=reverse and len(x)==len(y) and sign(g-p)*s>0
    else:
        common,tail=gpu[tuple(prev['names'])]
        g=bb['G']-aa['G'];p=bb['ten'][6]-aa['ten'][6];t=sum(tail[:3]);c=g-t
        s=(1 if bb['safe'] else -1) if aa['safe']!=bb['safe'] else sign(bb['ten'][5]-aa['ten'][5])
        reverse=g*s< -1e-10
        clock=reverse and max(len(x),len(y))>m and s*c>1e-10
        near=reverse and max(len(x),len(y))==m and s*(g-p)>1e-10
    q=prev['components']
    assert prev['s']==s and abs(g-prev['actual_G'])<=1e-9 and prev['length']==[len(x),len(y)]
    assert max(abs(j-k) for j,k in zip([q[0]+q[1],q[2],q[3],q[4],q[5],q[6]],
           [common[0],common[1]+common[2],tail[0],tail[1]+tail[2],common[3],tail[3]]))<=1e-9
    assert abs(c+t-g)<=1e-9 and abs(common[1]+tail[1]-p)<=1e-9
    return dict(G=g,prox=p,common=c,tail=t,common_terms=common,tail_terms=tail,length=[len(x),len(y)],
         side=sign(len(y)-len(x)),s=s,events=[aa['end'],bb['end']],safe=[aa['safe'],bb['safe']],
         conflict=reverse,clock=clock,near=near,G_dir=sign(g))
def annotate(row,prior,arms,tab,cold,gpu):
    l,r=row['names']
    assert prior['names']==row['names'] and prior['valid']==row['valid']
    actual=true_pair(tab[l],tab[r],prior,arms[l],arms[r],cold,gpu)
    v=dict(**row,actual=actual)
    if 'kind' in prior:
        v.update(kind=prior['kind'],supported=prior['supported'],confirmed=prior['confirmed'])
        if 'protection' in prior:v['protection']=prior['protection']
    if not v['valid']:return v
    assert abs(row['C']-prior['G'][1])<=1.e-9
    v['right']=[w['G_dir']*actual['G_dir']==1 for w in row['versions']]+[sign(v['C'])*actual['G_dir']==1]
    assert v['right'][::2]==prior['G_right']
    v['errors']={k:[abs(w[k]-actual[k]) for w in row['versions']] for k in ('common','tail','prox','G')}
    v['errors']['G'].append(abs(v['C']-actual['G']))
    v['side_ok']=[w['side']==actual['side'] for w in row['versions']]
    v['s_ok']=[w['s']==actual['s'] and actual['s']!=0 for w in row['versions']]
    return v
def score(src,out,cold,parallel):
    name='INDEPENDENT' if cold else 'MAIN';tag='FORECAST' if cold else 'MAIN_FORECAST'
    h=load(out/'SEAL.json');verify(h['files'])
    fc=load(out/(tag+'.json'));prev=load(X/(name+'.json'))['data']
    ref=prev['arms']
    jobs=[(n,k,f,ref[n]['length']) for n,(k,f) in src['tasks'].items()]
    tab={n:t for d in parallel(out,name,cold,jobs,True) for n,t in d.items()}
    assert len(tab)==672
    arms={}
    for n,y in tab.items():
        old=ref[n];v=fc['records'][n]
        sums=[math.fsum(z) for z in y.T] if cold else y.sum(0).tolist()
        assert abs(sum(sums[:3])-old['G'])<=1e-9 and abs(sums[1]-old['ten'][6])<=1e-9
        assert old['safe']==(not any(old['first']) and old['steps']==1800 and old['end'] in ('arrival','timeout'))
        truth=old['end'] if old['end'] in ('rear','front') else 'none'
        r=arms[n]=dict(valid=v['valid'],actual_length=len(y),safe=old['safe'],event=truth,prox=sums[1],mm=old['mm'])
        if v['valid']:
            versions=v['versions']
            r.update(forecasts=versions,stop_error=[w['stop']-len(y) for w in versions],
                permit=[w['safe'] and not old['safe'] for w in versions],reject=[not w['safe'] and old['safe'] for w in versions],
                contact_error=[w['event']!=truth for w in versions],prior_wrong=old['check']=='wrong',
                prior_added=not old['new_error'] and old['check']=='wrong',old_error=old['old_error'],new_error=old['new_error'])
    all_names=[v['names'] for key in ('orders','registered') for v in fc[key].values()]
    gpu=None if cold else gpu_segments(all_names,tab)
    pairs={key:annotate(v,prev['pairs'][key],ref,tab,cold,gpu) for key,v in fc['orders'].items()}
    registered={key:annotate(v,prev['registered'][key],ref,tab,cold,gpu) for key,v in fc['registered'].items()}
    squares={}
    for key,r in fc['squares'].items():
        a,b,c,d=[ref[n]['G'] for n in r['names']]
        val=math.fsum([a,-b,-c,d]) if cold else float(np.array([a,b,c,d])@np.array([1.,-1.,-1.,1.]))
        u=squares[key]=dict(**r,actual=val)
        if r['valid']:
            u['right']=[sign(g)*sign(val)==1 for g in r['G']+[r['C']]]
            u['errors']=dict(G=[abs(g-val) for g in r['G']+[r['C']]])
    return dict(arms=arms,pairs=pairs,registered=registered,squares=squares,rows=sum(v['steps'] for v in ref.values()),
                component_order=['progress','proximity','other_including_contact','contact_breakout'])
def metrics(g):
    ids=set(g)
    good=[{k for k,r in g.items() if r['right'][j]} for j in range(3)]
    errors={u:[math.fsum(r['errors'][u][j] for r in g.values())/len(g) for j in range(len(w))] for u,w in next(iter(g.values()))['errors'].items()}
    return dict(n=len(g),correct=list(map(len,good)),fixed_A=sorted(good[1]-good[0]),lost_A=sorted(good[0]-good[1]),
       fixed_C=sorted(good[1]-good[2]),lost_C=sorted(good[2]-good[1]),remaining=sorted(ids-good[1]),mae=errors)
def report_risk(g):
    valid={k:v for k,v in g.items() if v['valid']}
    ordered={k:v for k,v in valid.items() if v['actual']['s']}
    alarms={}
    for what in ('clock','near','conflict'):
        truth={i for i,v in valid.items() if v['actual'][what]}
        rows=[]
        for j in (0,1):
            marked={i for i,v in valid.items() if v['versions'][j][what]}
            rows.append(dict(tp=len(truth&marked),miss=sorted(truth-marked),false=sorted(marked-truth),
                            wrong_side=sorted(i for i in truth&marked if not valid[i]['s_ok'][j])))
        alarms[what]=dict(n=len(truth),versions=rows)
    sides=[{i for i,v in ordered.items() if v['s_ok'][j]} for j in (0,1)]
    return dict(valid=len(valid),ordered=len(ordered),alarms=alarms,correct=list(map(len,sides)),
        fixed=sorted(sides[1]-sides[0]),lost=sorted(sides[0]-sides[1]),unresolved=sorted(set(ordered)-sides[1]),
        spurious=[sum(v['actual']['s']==0 and v['versions'][j]['s']!=0 for v in valid.values()) for j in (0,1)],
        time_side=[sum(v['side_ok'][j] for v in valid.values()) for j in (0,1)])
def collect(data):
    f=data['pairs'];z=data['registered'];a=data['arms'];sq=data['squares']
    full={k:v for k,v in f.items() if v['complete']}
    reg={k:v for k,v in z.items() if v['complete'] and min(v['actual']['length'])>=100}
    prim=metrics(full);org=metrics(reg);cross=metrics({k:v for k,v in sq.items() if v['valid']})
    risk=report_risk(full);fixed=report_risk(z)
    def sub(fn):return sorted(n for n,v in a.items() if v['valid'] and fn(v))
    track={k:sub(lambda v:(v['old_error'],v['new_error'])==mode) for k,mode in [('previous_fixed',(True,False)),('previous_lost',(False,True))]}
    track.update(added=sub(lambda v:v['prior_added']),wrong=sub(lambda v:v['prior_wrong']))
    detail={}
    for r in ('permit','reject','contact_error'):
        v,w=[set(sub(lambda o:o[r][j])) for j in (0,1)]
        detail[r]=dict(count=[len(v),len(w)],fixed=sorted(v-w),lost=sorted(w-v),remaining=sorted(w))
    nvalid=sum(v['valid'] for v in a.values())
    errors=[math.fsum(abs(v['stop_error'][j]) for v in a.values() if v['valid'])/nvalid for j in (0,1)]
    def selected(kind):return report_risk({k:v for k,v in z.items() if v['kind']==kind})
    changes={k:selected(k) for k in ('loss','gain','collision')}
    ra,rb,rc=prim['correct'];ma,mb,mc=prim['mae']['G']
    def check_alarm(t):
        test=risk['alarms'][t]['versions'][1]
        return not (test['miss'] or test['false'] or test['wrong_side'])
    gates=dict(ranking=rb>max(ra,rc) and not prim['lost_A'] and not prim['lost_C'] and mb<=min(ma,mc) and rb*100>=95*len(full),
        tail=prim['mae']['tail'][1]<prim['mae']['tail'][0] and all(prim['mae'][j][1]<=prim['mae'][j][0] for j in ('common','prox')),
        original=not org['lost_A'] and not org['lost_C'] and org['correct'][1]>=max(org['correct'][::2]),
        interaction=cross['n']==64 and cross['correct'][1]*100>=95*64 and not cross['lost_A'],
        safety=risk['correct'][1]==26 and fixed['correct'][1]==58 and changes['loss']['correct'][1]==4 and changes['gain']['correct'][1]==9,
        zero_permit=not detail['permit']['remaining'],alarm_clock=check_alarm('clock'),alarm_near=check_alarm('near'))
    return dict(primary=prim,registered=org,interactions=cross,risks=risk,registered_risks=fixed,
       strata=changes,tracking=track,arm_errors=detail,valid=nvalid,clock_mae_ticks=errors,
       missing=len(a)-nvalid,incomplete=sum(v['valid'] and not v['complete'] for v in f.values()),
       no_forecast_pairs=sum(not v['valid'] for v in f.values()),unavailable_interaction=sorted(k for k,v in sq.items() if not v['valid']),
       same_support=sum(v['supported'] for v in z.values() if v['actual']['s'] and v['valid']),
       gates=gates,passed=all(gates.values()))
def audit(data,s):
    assert len(data['arms'])==672 and data['rows']==987551 and s['valid']==610
    assert len(data['pairs'])==192 and len(data['registered'])==448 and len(data['squares'])==64
    assert (s['primary']['n'],s['incomplete'],s['no_forecast_pairs'])==(170,2,20)
    assert s['registered']['n']==404 and s['registered_risks']['valid']==406 and s['same_support']==2
    assert s['primary']['correct'][::2]==[146,147] and s['registered']['correct'][::2]==[363,363]
    assert [s['risks']['alarms'][k]['n'] for k in ('clock','near','conflict')]==[18,4,22]
    assert s['risks']['ordered']==26 and s['registered_risks']['ordered']==58
    assert [len(s['tracking'][i]) for i in ('previous_fixed','previous_lost','added','wrong')]==[3,2,3,6]
    for bucket,col in (('pairs','primary'),('registered','registered'),('squares','interactions')):
        v=data[bucket];summary=s[col]
        chosen={i:w for i,w in v.items() if (w['valid'] if bucket=='squares' else w['complete'] and min(w['actual']['length'])>=100)}
        assert len(chosen)==summary['n']
        for j in (0,1):
            wrong=set()
            for i,w in chosen.items():
                true=w['actual'] if bucket=='squares' else w['actual']['G']
                pred=w['G'][j] if bucket=='squares' else w['versions'][j]['G']
                if sign(true)*sign(pred)!=1:wrong.add(i)
            assert summary['correct'][j]==len(chosen)-len(wrong)
            if j:assert sorted(wrong)==summary['remaining']
        if bucket!='squares':
            for what in ('common','tail','prox','G'):
                for j in (0,1):
                    e=sum(abs(w['versions'][j][what]-w['actual'][what]) for w in chosen.values())/len(chosen)
                    assert abs(e-summary['mae'][what][j])<1e-9
    assert s['passed']==all(s['gates'].values())
