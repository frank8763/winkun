"""T1249. Post-lock scoring from native TRAIN step logs, by one route only per process."""
from t1178_control import *
from t1240_response import resource,compare
import math,numpy as np,gzip
X=R/'t1248_tick_onset'
OLD=R/'t1241_separate_constraint'
ORIG=R/'t1236_handoff_feasibility'
SCALE=7.292501866549102
QUANT=1.9238976427636034
def sign(v):
    return 1 if v>1.e-10 else -1 if v< -1.e-10 else 0
def scalar(stream,offset):
    low=[math.inf,math.inf];first=[None,None];terms=[]
    for i,line in enumerate(stream,1):
        z=json.loads(line)
        assert z['step']==i and abs(z['time']-i/500)<1e-9
        assert len(z['terms'])==10 and abs(math.fsum(z['terms'])-z['reward'])<1e-9
        assert not z['contact'] or z['flags'][0]
        for j in (0,1):
            gap=0. if 'real_circle_obs_'+str(j) in z['contact'] else z['surface'][j]
            assert gap==z['gap'][j]
            if gap<.05 and first[j] is None:first[j]=i
            low[j]=min(low[j],gap)
        if i>offset:terms.append(z['terms'])
    event={'real_circle_obs_0':'front','real_circle_obs_1':'rear'}[z['contact'][0]] if z['contact'] else ('arrival' if z['flags'][1] else 'timeout')
    safe=i==1800 and not any(first) and not z['contact'] and not z['flags'][3]
    sums=[math.fsum(u) for u in zip(*terms)]
    return dict(steps=i,first=first,mm=[v*1000. for v in low],end=event,safe=safe,ten=sums,
                G=math.fsum(sums),P1=math.fsum(a[0] for a in terms[:100])),np.array(terms,dtype=float)
def vector(stream,offset):
    rows=list(map(json.loads,stream));m=len(rows);z=rows[-1]
    assert np.array_equal(np.arange(1,m+1),[q['step'] for q in rows])
    assert np.max(abs(np.arange(1,m+1)*.002-[q['time'] for q in rows]))<1e-9
    gap=np.array([q['gap'] for q in rows]);terms=np.array([q['terms'] for q in rows],dtype=float)
    assert terms.shape==(m,10) and np.max(abs(terms.sum(1)-[q['reward'] for q in rows]))<1e-9
    assert not any(q['contact'] or q['status']!='running' for q in rows[:-1])
    first=[int(j.argmax()+1) if j.any() else None for j in (gap<.05).T]
    event=('front','rear')[int(z['contact'][0][-1])] if z['flags'][0] else ('arrival' if z['flags'][1] else 'timeout')
    safe=bool(m==1800 and np.all(gap>=.05) and not (z['flags'][0] or z['flags'][3]))
    a=terms[offset:]
    return dict(steps=m,first=first,mm=(gap.min(0)*1000).tolist(),end=event,safe=safe,
         ten=a.sum(0).tolist(),G=float(a.sum()),P1=float(a[:100,0].sum())),a.copy()
def decode(jobs,cold,out):
    assert (out/'SEAL.json').is_file()
    record={}
    for i,(n,k,path) in enumerate(jobs):
        if i%5==0:resource(out)
        with gzip.open(ROOT/path/'ticks.jsonl.gz','rb') as f:
            r,a=scalar(f,k*100) if cold else vector(f,k*100)
        r['length']=len(a)
        assert 0<len(a)==r['steps']-100*k<=1300
        assert abs(r['ten'][5]+12.*(r['end'] in ('rear','front')))<1e-9
        record[n]=r,a
    return record
def parts_cpu(a,b,T):
    def unpack(z):
        p0=math.fsum(z[:min(100,T),0]);p=math.fsum(z[100:T,0])
        other=math.fsum(z[:T,1:].flat)
        return [p0,p,other,math.fsum(z[T:,0]),math.fsum(z[T:,1:].flat),
                math.fsum(z[:T,5]),math.fsum(z[T:,5])]
    return [v-u for u,v in zip(unpack(a),unpack(b))]
def parts_gpu(names,table):
    import torch as t
    # Four sums at the common stopping time and two tail sums, plus collision split.
    out={}
    for i in range(0,len(names),64):
        block=names[i:i+64]
        arr=np.zeros((len(block),2,1300,10))
        steps=[]
        for j,(n,m) in enumerate(block):
            x,y=table[n][1],table[m][1]
            arr[j,0,:len(x)]=x;arr[j,1,:len(y)]=y;steps.append(min(len(x),len(y)))
        v=t.tensor(arr,device='cuda',dtype=t.float64)
        diff=v[:,1]-v[:,0];clk=t.arange(1300,device='cuda')[None,:]
        mask=clk<t.tensor(steps,device='cuda')[:,None]
        p=diff[:,:,0];other=diff[:,:,1:].sum(-1);col=diff[:,:,5]
        y=t.stack([p*mask*(clk<100),p*mask*(clk>=100),other*mask,p*(~mask),other*(~mask),
                   col*mask,col*(~mask)],1).sum(-1)
        assert y.is_cuda and t.isfinite(y).all()
        out.update(zip(map(tuple,block),y.tolist()))
    return out
def decompose(key,v,table,cold,gpu):
    left,right=v['names'];(a,x),(b,y)=table[left],table[right];T=min(len(x),len(y))
    if cold:
        parts=parts_cpu(x,y,T)
        delta=b['G']-a['G']
        direction=int(b['safe'])-int(a['safe']) or int(a['end'] in ('rear','front'))-int(b['end'] in ('rear','front'))
    else:
        parts=gpu[left,right]
        delta=float(np.diff([a['ten'],b['ten']],axis=0).sum())
        direction=(1 if b['safe'] else -1) if a['safe']!=b['safe'] else sign(b['ten'][5]-a['ten'][5])
    assert abs(math.fsum(parts[:5])-delta)<1e-9 and abs(sum(parts[-2:])-b['ten'][5]+a['ten'][5])<1e-9
    first=b['P1']-a['P1']
    if T>=100:assert abs(parts[0]-first)<1e-9
    item=dict(**v,s=direction,length=[len(x),len(y)],events=[a['end'],b['end']],safe=[a['safe'],b['safe']],
        true_mm=[a['mm'],b['mm']],first_breach=[a['first'],b['first']],actual_P1=first,actual_G=delta,
        components=parts,tail=parts[3]+parts[4],safety_return=direction*sign(delta),
        total_progress=parts[0]+parts[1]+parts[3],non_progress=parts[2]+parts[4])
    if v['valid']:
        for col,ref in (('P1',first),('G',delta)):
            item[col+'_right']=[bool(sign(ref) and d==sign(ref)) for d in v[col+'_order']]
            item[col+'_ae']=[abs(u-ref) for u in v[col]]
        item['opposes']=[direction*j<0 for j in v['G_order']]
        item['G_if_exact_P1']=[g-p+first for g,p in zip(v['G'],v['P1'])]
        item['if_exact_first_right']=[bool(sign(delta) and sign(g)==sign(delta)) for g in item['G_if_exact_P1']]
        assert abs(item['G_if_exact_P1'][0]-item['G_if_exact_P1'][1])<1e-9
    return item
def legacy(r,prior,fc,cold):
    a,b=[fc['arms'][n]['x'] for n in r['names']]
    if cold:
        def risk(y,z):return 10*max(0.,1.-min(y[j]-QUANT*z[2+j] for j in range(2))/50.)**2
        aa,ab,ba,bb=[risk(y,z) for y in (a,b) for z in (a,b)]
        mu=(aa+ab-ba-bb)/2.;sigma=(aa-ab+ba-bb)/2.
        anchor=-.1*math.dist(a[5:],b[5:])**2
    else:
        tab=np.array([a,b]);m=tab[:,:2];u=tab[:,2:4]
        risk=np.maximum(0.,50.-np.min(m[:,None]-QUANT*u[None,:],axis=-1))**2/250.
        mu=float(-np.diff(risk.mean(1))[0]);sigma=float(-np.diff(risk.mean(0))[0])
        anchor=float(-.1*np.diff(tab[:,5:],axis=0).ravel().dot(np.subtract(b[5:],a[5:])))
    terms=dict(G=r['actual_G']/SCALE,mu=mu,sigma=sigma,anchor=anchor,contact=5.*(a[4]-b[4]))
    compare(terms,prior['legacy']);u=math.fsum(terms.values())
    assert abs(u-prior['U'])<1e-9
    assert prior['candidate']==(max(prior['interval'])< -1e-10)
    return dict(terms=terms,U=u,range_mm=prior['interval'],point_mm=prior['candidate_mm'],
       independent_clearance=prior['candidate'],return_support=[i==r['s'] for i in r['G_order']],
       all_D_support=all(i==r['s'] for u in r['D_order'] for i in u))
def score(src,out,cold,parallel):
    name='INDEPENDENT' if cold else 'MAIN'
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    locked=load(out/'SEAL.json');verify(locked['files'])
    pred=load(out/(tag+'.json'))
    prior=load(X/(name+'.json'))['data']
    ref=load(ORIG/(name+'.json'))['findings']['arms']
    fc=load(OLD/(tag+'.json'))['forecast']
    jobs=[(n,k,f) for n,(k,f) in src['tasks'].items()]
    table={n:value for part in parallel(out,name,cold,jobs,True) for n,value in part.items()}
    assert len(table)==672
    arms={};pairs={};registered={}
    for n,k,f in jobs:
        arm,y=table[n];z=ref[f]
        compare([arm[j] for j in ('steps','mm','first','end','safe','G')],
           [z[j] for j in ('steps','mm','first','end','safe')]+[z['G'][str(k)]])
        r=arms[n]=dict(**arm,valid=pred['records'][n]['valid'])
        assert r['valid']==(n in prior['arms'])
        if r['valid']:
            p=prior['arms'][n]
            for key in ('native','old_error','new_error','check','candidate','actual_safety','candidate_safety'):r[key]=p[key]
            assert (p['actual_safety']=='pass')==not_breached(z['first'])
    allnames=[v['names'] for group in (pred['orders'],pred['registered']) for v in group.values()]
    gpu=None if cold else parts_gpu(allnames,table)
    for key,v in pred['orders'].items():
        p=prior['pairs'][key];assert p['names']==v['names']
        r=pairs[key]=decompose(key,v,table,cold,gpu)
        if not v.get('complete'):continue
        assert p['length']==100 and min(r['length'])>=100
        compare(p['contrast'][:2],v['X'])
        r['X_right']=p['right'][:2];r['true_X']=p['truth']
    for key,v in pred['registered'].items():
        z=prior['registered'][key]
        r=registered[key]=decompose(key,v,table,cold,gpu)
        assert z['valid']==v['valid'] and z['s']==r['s']
        r.update(kind=z['kind'],supported=z['supported'],confirmed=z.get('candidate'))
        if z['kind']=='loss' and z['valid']:r['protection']=legacy(r,z,fc,cold)
    return dict(arms=arms,pairs=pairs,registered=registered,rows=sum(r['steps'] for r in arms.values()),
        components=['first_P','common_continuation_P','common_nonP','tail_P','tail_nonP',
                    'within_common_nonP_contact','within_tail_nonP_contact'])
def not_breached(first):return not any(first)
def metric(pool,key,history=True):
    ids=list(pool);allv=list(pool.values());out={}
    if not ids:return dict(n=0)
    truth='actual_'+key
    right=[{i for i,v in pool.items() if v[key+'_right'][j]} for j in (0,1)]
    out.update(n=len(ids),ties=sum(sign(v[truth])==0 for v in allv),
       correct=list(map(len,right)),fixed=sorted(right[1]-right[0]),lost=sorted(right[0]-right[1]),
       remaining=sorted(set(ids)-right[1]),mae=[math.fsum(v[key+'_ae'][j] for v in allv)/len(ids) for j in (0,1)],
       worse=sum(v[key+'_ae'][1]>v[key+'_ae'][0]+1e-10 for v in allv))
    if history:
        groups={}
        for r in allv:groups.setdefault((r['k'],r['history']),[]).append(r)
        out['histories']=len(groups)
        for suffix in ('right','ae'):
            out['equal_history_'+suffix]=[math.fsum(math.fsum(v[key+'_'+suffix][j] for v in g)/len(g) for g in groups.values())/len(groups) for j in (0,1)]
    return out
def safety_report(pool):
    group={i:v for i,v in pool.items() if v['s']}
    valid={i:v for i,v in group.items() if v['valid']}
    def who(test):return sorted(i for i,v in valid.items() if test(v))
    front=who(lambda v:v['opposes'][0]);new=who(lambda v:v['opposes'][1])
    D={}
    for j,name in enumerate(('300','remaining')):
        def kind(v,k):
            z=v['D_order'][k][j]
            return 'unknown' if z is None else 'tie' if z==0 else 'right' if z==v['s'] else 'opposed'
        D[name]=dict(counts=[{mode:sum(kind(r,k)==mode for r in valid.values()) for mode in ('right','tie','opposed','unknown')} for k in (0,1)],
             fixed=who(lambda r:kind(r,0)!='right' and kind(r,1)=='right'),
             lost=who(lambda r:kind(r,0)=='right' and kind(r,1)!='right'))
    return dict(total=len(group),valid=len(valid),actual={k:sum(v['safety_return']==i for v in group.values()) for k,i in [('same',1),('opposite',-1),('tie',0)]},
        opposing_G=[front,new],added=sorted(set(new)-set(front)),D=D)
def collect(data):
    a=data['arms'];p=data['pairs'];z=data['registered']
    full={i:v for i,v in p.items() if v.get('complete')}
    extra={i:v for i,v in z.items() if v.get('complete') and min(v['length'])>=100}
    changed=[i for i,v in full.items() if v['X_right'][0]!=v['X_right'][1]]
    f=metric(full,'P1');g=metric(full,'G');risk=safety_report(full)
    losses={i:v['protection'] for i,v in z.items() if 'protection' in v}
    retained={k:sum(bool(v['confirmed']) for v in z.values() if k=='all' or v['kind']==k) for k in ('all','gain','loss','collision')}
    def rank(r):return r['correct'][1]>r['correct'][0] and not r['lost'] and r['mae'][1]<=r['mae'][0]
    def ids(test):return sorted(n for n,v in a.items() if v['valid'] and test(v))
    tracked={key:ids(lambda v:(v['old_error'],v['new_error'])==mode) for key,mode in [('previous_fixed',(True,False)),('previous_lost',(False,True)),('persistent',(True,True))]}
    tracked.update(added=ids(lambda v:not v['new_error'] and v['check']=='wrong'),
        wrong=ids(lambda v:v['check']=='wrong'),false_permit=ids(lambda v:v['candidate_safety']=='pass' and v['actual_safety']=='breach'),
        false_reject=ids(lambda v:v['candidate_safety']=='breach' and v['actual_safety']=='pass'))
    ordered={i:v for i,v in z.items() if v['s']}
    allrisk=safety_report(z);other=safety_report(p)
    gates=dict(first=rank(f),total=rank(g),accuracy_95=g['correct'][1]*100>=95*g['n'],
        no_new_opposition=not (risk['added'] or allrisk['added'] or other['added']),
        protect=len(losses)==4 and all(v['independent_clearance'] and v['return_support'][1] and v['all_D_support'] for v in losses.values()))
    wrong=[v for v in full.values() if not v['G_right'][1]]
    def flipped(v,c):return sign(v['actual_G'])*sign(v['actual_G']-c)<0
    def details(rows):
        return dict(n=len(rows),unequal=sum(v['length'][0]!=v['length'][1] for v in rows),
            first_vs_return=sum(sign(v['actual_P1'])*sign(v['actual_G'])<0 for v in rows),
            progress_vs_return=sum(sign(v['total_progress'])*sign(v['actual_G'])<0 for v in rows),
            common_continuation_flip=sum(flipped(v,v['components'][1]) for v in rows),
            non_progress_flip=sum(flipped(v,v['non_progress']) for v in rows),
            tail_flip=sum(flipped(v,v['tail']) for v in rows),collision_flip=sum(flipped(v,sum(v['components'][5:])) for v in rows),
            exact_first_right=sum(v['if_exact_first_right'][1] for v in rows))
    return dict(rows=data['rows'],complete=len(full),missing=sum(not v['valid'] for v in p.values()),
        incomplete=sum(v['valid'] and not v['complete'] for v in p.values()),P1=f,G=g,safety=risk,all_192=other,
        X_changed=changed,legacy=losses,retained=retained,tracking=tracked,
        registered=dict(complete=len(extra),P1=metric(extra,'P1',False),G=metric(extra,'G',False),safety=allrisk,
             same=sum(bool(v['supported']) for v in ordered.values() if v['valid']),
             confirmed_supported=sum(bool(v['supported'] and v['confirmed']) for v in ordered.values() if v['valid'])),
        unknown_contact=len(ids(lambda v:v['check']=='unknown')),unknown_safe=len(ids(lambda v:v['candidate_safety']=='unknown')),
        n_missing=sum(not v['valid'] for v in a.values()),decomposition=details(full.values()),wrong=details(wrong),
        gates=gates,passed=all(gates.values()))
def audit(data,s):
    assert len(data['arms'])==672 and data['rows']<=672*1800 and len(data['registered'])==448
    assert (s['complete'],s['missing'],s['incomplete'],s['n_missing'])==(170,20,2,62)
    assert s['retained']==dict(all=48,gain=9,loss=4,collision=35)
    assert len(s['legacy'])==4 and s['registered']['same']==2
    assert [len(s['tracking'][k]) for k in ('previous_fixed','previous_lost','added','wrong')]==[3,2,3,6]
    z=[v for v in data['pairs'].values() if v.get('complete')]
    assert len(s['X_changed'])==4
    for k in ('P1','G'):
        m=s[k]
        assert m['histories']==58
        assert m['correct']==[sum(sign(v['actual_'+k])*sign(v[k][i])>0 for v in z) for i in (0,1)]
        assert len(m['lost'])-len(m['fixed'])==m['correct'][0]-m['correct'][1]
        for j in (0,1):
            assert abs(m['mae'][j]-sum(abs(v['actual_'+k]-v[k][j]) for v in z)/len(z))<1.e-9
    assert sum(s['safety']['actual'].values())==s['safety']['total']
    assert s['passed']==all(s['gates'].values())
