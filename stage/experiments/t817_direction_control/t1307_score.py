"""T1307. The first contact with scoring data is after both graphs are sealed."""
from t1307_graph import *
def score(out,cold):
    seal=load(out/'SEAL.json');verify(seal['files'])
    tag='FORECAST' if cold else 'MAIN_FORECAST'
    fc=load(out/(tag+'.json'))['graph']
    people,edges=fc['arms'],fc['edges']
    src=load(H/('INDEPENDENT.json' if cold else 'MAIN.json'))['findings']
    truth={};complete={}
    for n,v in people.items():
        k=v['k'];a=src['arms'][n.split('|',1)[1]]
        ok=a['steps']-100*k>=300 if cold else a['steps']>=100*(k+3)
        complete[n]=ok
        lead=all(j is None or j>=100*k+100 for j in a['first']) if cold else min([1801]+[j for j in a['first'] if j is not None])>=100*(k+1)
        assert a['safe']==(a['steps']==1800 and a['end'] not in ('front','rear') and not any(a['first']))
        truth[n]=dict(lead=lead,full=ok,steps=a['steps'],mm=a['mm'],first=a['first'],safe=a['safe'],event=a['end'],G=a['G'][str(k)],prefix=a['prefix'][str(k)])
    geo=geometry(out,cold,people,edges,'pruned',complete)
    rows={}
    for i,z in sorted(edges.items(),key=lambda t:not t[1]['original']):
        x,y,b=[truth[z[t]] for t in ('left','right','base')]
        assert x['prefix']==y['prefix']==b['prefix']
        if cold:
            direction=int(y['safe'])-int(x['safe']);q=y['G']-x['G']
            eligible=all(a['lead'] and a['full'] for a in (x,y))
            contact=int(x['event'] in ('front','rear'))-int(y['event'] in ('front','rear'))
        else:
            direction=0 if x['safe']==y['safe'] else (1 if y['safe'] else -1)
            q=math.fsum([-x['G'],y['G']])
            eligible=x['full'] and y['full'] and x['lead'] and y['lead']
            contact=int(y['event'] not in ('front','rear'))-int(x['event'] not in ('front','rear'))
        if z['original']:
            orig=src['table'][i]
            assert orig['lead']==(x['lead'] and y['lead']) and orig['full']==(x['full'] and y['full'])
            assert abs(q-orig['delta'])<1e-9 and [x['safe'],y['safe']]==[orig['safe0'],orig['safe1']]
        valid=z['pred'] is not None
        pd,pq,mv=z['pred'] if valid else (0,0.,0)
        pref=direction if direction else contact
        sign=lambda v:int(v>EPS)-int(v< -EPS)
        same=sign(q)==direction and direction!=0
        local=eligible and same
        upper=fc['upper']['rows'][i];g=geo['rows'][i]
        assert int(z['W'])<=int(g[3])<=int(upper[3]) and upper[5]<=g[5]
        names=['official','upper','pruned']
        modes=dict(zip(names,[z['W'],upper[3],g[3]]))
        parent=None
        if not z['original'] and direction:
            parent=z['parents'][int(direction>0)]
        flags=dict(estimable=valid,unavailable=not valid,eligible=eligible,flip=direction!=0,
            safe_G=same,eligible_aligned=local,safer_right=direction==1,safer_left=direction==-1,
            strict_risk=bool(pref),risk_conflict=bool(pref and sign(q)==-pref),
            contact_to_safe=(direction==1 and x['event']=='rear') or (direction==-1 and y['event']=='rear'),
            rear_front=(x['event']=='rear' and y['event']=='front'),front_rear=(x['event']=='front' and y['event']=='rear'),
            Q_right=valid and sign(q)!=0 and sign(pq)==sign(q),pred_move=bool(mv),pred_right=bool(mv and mv==direction and same),
            pred_wrong=bool(mv and (mv!=direction or not same)),pred_gain=mv==1,pred_gain_false=mv==1 and not (direction==1 and same),
            both_ends=g[2],line_gap=g[2] and not g[3],gain_predicted=valid and direction==1 and pd==1,
            protect_predicted=valid and direction==-1 and pd==-1,
            gain_estimable=valid and direction==1,protect_estimable=valid and direction==-1,
            conflict_est=valid and bool(pref and sign(q)==-pref),ordered_est=valid and bool(pref))
        for mode,covered in modes.items():
            anchor=bool(direction==1) if z['original'] else bool(parent and rows[parent]['flags'][mode+'_direct'])
            flags[mode+'_line']=covered
            flags[mode+'_aligned']=covered and local
            flags[mode+'_direct']=covered and local and anchor
            flags[mode+'_supported_pred_gain']=covered and mv==1
            flags[mode+'_wrong_gain']=covered and flags['pred_gain_false']
        rows[i]=dict(original=z['original'],history=z['base'],family=z['family'],kind=z['kind'],k=z['k'],
            sign=direction,delta=q,contact=contact,anchor_key=parent,flags=flags)
    def counts(keys):
        a=[rows[k] for k in keys];names=list(next(iter(rows.values()))['flags'])
        if cold:cnt={f:sum(v['flags'][f] for v in a) for f in names}
        else:
            m=np.asarray([[int(v['flags'][f]) for f in names] for v in a],dtype='i8').reshape(-1,len(names))
            cnt=dict(zip(names,m.sum(0).tolist()))
        cnt.update(n=len(keys),histories=len({v['history'] for v in a}),families=len({v['family'] for v in a}))
        for f in ['flip','safe_G','eligible_aligned','pruned_aligned','pruned_direct','official_direct','upper_direct']:
            cnt[f+'_histories']=len({v['history'] for v in a if v['flags'][f]})
            cnt[f+'_families']=len({v['family'] for v in a if v['flags'][f]})
        for f,bank in [('upper',fc['upper']),('pruned',geo)]:
            vals=[bank['rows'][i] for i in keys]
            cnt[f+'_ends']=sum(v[2] for v in vals)
            cnt[f+'_missing']=dict(sorted(collections.Counter(str(v[5]) for v in vals).items()))
            cnt[f+'_gap_max']=max((v[4] for v in vals),default=0.)
        return cnt
    sets=dict(registered=[i for i,r in rows.items() if r['original']],extra=[i for i,r in rows.items() if not r['original']],
        k6=[i for i,r in rows.items() if r['original'] and r['k']==6],
        protected=[i for i,r in rows.items() if r['original'] and r['flags']['protect_estimable']],
        acquired=[i for i,r in rows.items() if r['original'] and r['flags']['gain_estimable']])
    for t in sorted({r['kind'] for r in rows.values()}):sets[t]=[i for i,r in rows.items() if r['kind']==t]
    summaries={k:counts(v) for k,v in sets.items()}
    direct=summaries['extra']['official_direct']>0
    return dict(geometry=geo,arms=truth,rows=rows,summary=summaries,witness=direct)
