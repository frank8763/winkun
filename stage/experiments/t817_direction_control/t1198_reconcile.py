"""Compare complete tensors before reporting the signed error budgets and ranking harm."""
from t1198_sources import *
from t1165_compare import match
def sign(x):return int(x>1e-10)-int(x< -1e-10)
def avg(xs):return math.fsum(xs)/len(xs) if xs else None
def moments(group):
    out=[]
    for j in range(4):
        have=[v for v in group if len(v['beats'])>j]
        if not have:out.append(None);continue
        d=[x['beats'][j] for x in have]
        arc=[(v[1]-v[0])/.54 for v in d];slip=[(v[2]-v[3])/.54 for v in d];angle=[v[4] for v in d]
        assert all(abs(a+b-c)<=1e-9 for a,b,c in zip(arc,slip,angle))
        ratio=[1-abs(a+b)/(abs(a)+abs(b)) for a,b in zip(arc,slip) if abs(a)+abs(b)>0]
        z=dict(n=len(d),arc=avg(list(map(abs,arc))),slip=avg(list(map(abs,slip))),net=avg(list(map(abs,angle))),
            roll=avg([abs(v[5]) for v in d]),pitch=avg([abs(v[6]) for v in d]),
            opposite=sum(sign(a)*sign(b)<0 for a,b in zip(arc,slip)),ratio_n=len(ratio),cancellation=avg(ratio))
        for role in ['front','rear']:
            z[role]={}
            for key,b in [('yaw',j),('tilt',j+1)]:
                vals=[v[role][key] for v in have]
                z[role][key]=dict(mae=avg([abs(t[2][b]) for t in vals]),path_max=max(abs(t[3][b]) for t in vals))
        out.append(z)
    return dict(n=len(group),beats=out,initial_tilt_mean_abs={p:avg([abs(v[p]['tilt'][2][0]) for v in group]) for p in ['front','rear']})
def summary(data,prior,parent,blocks):
    rows=data['arms'];pairs=data['pairs'];inter=data['inter']
    risk=parent['summary'];ns=sorted(rows)
    groups=dict(all=ns,complete=[k for k in ns if rows[k]['T']==400],wrong=risk['wrong'],
        none=[k for k in ns if rows[k]['event']=='none'],front=[k for k in ns if rows[k]['event']=='front'],
        last_rear=[k for k in ns if rows[k]['event']=='rear' and rows[k]['T']==400],
        early_rear=[k for k in ns if rows[k]['event']=='rear' and rows[k]['T']<400])
    reverse={}
    for key,v in risk['rank']['pred']['bad'].items():
        x,y=[rows[n]['rear'] for n in key.split('|')]
        rec={}
        for name,index in [('yaw',2),('tilt',3)]:
            diff=[u-w for u,w in zip(x[name][2],y[name][2],strict=True)]
            assert abs(math.fsum(diff)-v['phi'][index])<=1e-9
            rec[name]=diff
            rec[name+'_order_max']=max(abs(u-w) for u,w in zip(x[name][3],y[name][3]))
        reverse[key]=rec
    q=parent['frozen_q']
    wrong=set(q['scores']['groups']['steer']['wrong']);still=set(q['posthoc']['groups']['steer']['wrong'])
    assert len(wrong)==38 and len(still)==3 and still<=wrong
    subsets=dict(prior['groups']);subsets.update(seven=prior['seven'],correct248=sorted(set(subsets['all'])-wrong),
        recover35=sorted(wrong-still),remain3=sorted(still),total=sorted(pairs),
        drive=[k for k in pairs if k.endswith(('02','13'))],diagonal=[k for k in pairs if k.endswith(('03','12'))])
    def analyze(keys,table,is_inter):
        def covered(k,j):
            arms=blocks[k] if is_inter else [blocks[k[:-3]][int(v)] for v in k[-2:]]
            return any(max(rows[n]['T'],rows[n]['L'])>100*j for n in arms)
        def good(k,u):return sign(table[k][0])*sign(u)==1
        ok={k:good(k,table[k][1]) for k in keys}
        entry=dict(n=len(keys),correct=sum(ok.values()),wrong=sorted(k for k in keys if not ok[k]),beats=[])
        for j in range(4):
            live=[k for k in keys if covered(k,j)]
            changes={k:good(k,table[k][1]-table[k][2+j]) for k in live}
            err=[table[k][2+j] for k in live]
            entry['beats'].append(dict(n=len(live),mean=avg(err),mae=avg(list(map(abs,err))),
                fixed=sorted(k for k in live if not ok[k] and changes[k]),
                lost=sorted(k for k in live if ok[k] and not changes[k])))
        return entry
    hist={k:analyze(v,pairs,False) for k,v in subsets.items()}
    for k,v in hist.items():
        if k in q['scores']['groups']:assert v['wrong']==q['scores']['groups'][k]['wrong']
    flips=prior['summary']['true_reversals'];assert len(flips)==23
    interaction=analyze(flips,inter,True)
    for j,record in enumerate(interaction['beats']):
        def both(k,index=None):
            def ok(v):return sign(v[0])*sign(v[1]-(0 if index is None else v[2+index]))==1
            return all(ok(pairs[k+':'+s]) for s in ['01','23'])
        record['both']=sum(both(k,j) for k in flips)
        record['fixed_both']=sorted(k for k in flips if both(k,j) and not both(k))
        record['lost_both']=sorted(k for k in flips if both(k) and not both(k,j))
        record['false']=sorted(k for k in blocks if k not in flips and sign(pairs[k+':01'][1]-pairs[k+':01'][2+j])*sign(pairs[k+':23'][1]-pairs[k+':23'][2+j])<0)
    return dict(arms={k:moments([rows[n] for n in v]) for k,v in groups.items()},
                reverse=reverse,groups=hist,interaction=interaction,all_inter=analyze(sorted(blocks),inter,True))
def run():
    out=start('RESULT')
    first,second=[load(out/(k+'.json')) for k in ['INDEPENDENT','MAIN']]
    assert first['wall_ns']<load(out/'MAIN_START.json')['wall_ns'] and not first['read_main']
    assert first['gate']==second['gate']==sha(out/'CHECK.json')
    assert first['projections']==second['projections']<=2050048
    for doc in [first,second]:verify(doc['arrays'])
    X,Y=[np.load(out/(k+'.npy'),allow_pickle=False,mmap_mode='r') for k in ['INDEPENDENT','MAIN']]
    delta=float(np.abs(X-Y).max())
    assert X.shape==Y.shape==(572,2,14,128) and delta<=1e-9 and np.array_equal(X<=0,Y<=0)
    stats=dict(numeric=0,exact=0,max_error=0.)
    a,b=first['findings'],second['findings'];match(a,b,stats)
    parent=load(P/'RESULT.json');prior=load(Q/'RESULT.json');blocks=load(out/'CHECK.json')['blocks']
    s1=summary(a,prior,parent,blocks);s2=summary(b,prior,parent,blocks)
    comp=dict(numeric=0,exact=0,max_error=0.);match(s1,s2,comp)
    focus={k:b['arms'][k] for k in parent['cases']}
    finish(out,'RESULT','TRAIN_BEAT_DIAGNOSTIC',comparison=stats,summary_comparison=comp,mask_error=delta,
        projections=first['projections'],summary=s2,cases=focus,
        beat_order=['Wl','Wr','Sl','Sr','yaw','roll','pitch'],path_order=['chronological','reverse','average','difference'],
        pair_order=['G','Q','e1','e2','e3','e4','nonprogress_error'],original_gates=parent['original_gates'],
        actor_training_allowed=False,risk_return='UNRESOLVED',new_model=False,development_decoded=0,
        k6='NOT_REEVALUATED',new_layout_gate='NOT_TESTED',gradient='NOT_TESTED',scope='SEEN_TRAIN_ONLY')
if __name__=='__main__':run()
