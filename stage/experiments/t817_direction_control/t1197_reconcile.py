"""Reconcile all 292864 geometry values, signed contributions and frozen Q comparisons."""
from t1197_sources import *
from t1165_compare import match
from collections import Counter
def sign(x):return int(x>1e-10)-int(x< -1e-10)
def tally(a,cold):
    rows=a['arms'];ns=sorted(rows)
    bad=[];projected=[];risk={}
    for n in ns:
        r=rows[n];end=r['T'];ev=r['event']
        if ev!=r['forecast'] or r['step']!=(0 if ev=='none' else end):bad.append(n)
        truth=[k for k in ['front','rear'] if r[k]['actual']<=0]
        if truth!=([] if ev=='none' else [ev]):projected.append(n)
    groups={'all':ns,'miss_timing':bad,'complete':[n for n in ns if rows[n]['T']==400],
            'none':[n for n in ns if rows[n]['event']=='none'],
            'front':[n for n in ns if rows[n]['event']=='front'],
            'early_rear':[n for n in ns if rows[n]['event']=='rear' and rows[n]['T']<400],
            'last_rear':[n for n in ns if rows[n]['event']=='rear' and rows[n]['T']==400]}
    for name,sub in groups.items():
        assert sub
        risk[name]=dict(n=len(sub),exact=sum(n not in bad for n in sub),
            after_stop=sum(rows[n]['step']>rows[n]['T'] for n in sub))
        for key in ['front','rear']:
            records=[rows[n][key] for n in sub]
            def moments(get):
                values=[get(v) for v in records]
                if cold:
                    return [math.fsum(abs(w) for w in col)/len(sub) for col in zip(*values)]
                return np.abs(values).mean(0).tolist()
            risk[name][key]=dict(mean_abs_phi=moments(lambda x:x['phi']),
                max_marginal=[max(col) for col in zip(*(x['peak'] for x in records))],
                mae=moments(lambda x:[x['pred']-x['actual']])[0],
                actual_parts=dict(Counter(str(v['parts'][0]) for v in records)),
                pred_parts=dict(Counter(str(v['parts'][1]) for v in records)),
                flips=sorted(n for n in sub if (rows[n][key]['actual']<=0)!=(rows[n][key]['pred']<=0)))
    return dict(groups=risk,native_disagreements=projected,wrong=bad,rank=a['rank'])
def frozen(out,tag,role,prior):
    # Only reconcile the existing scores. No predictions are replaced.
    f=load(out/(tag+'.json'));z=load(PREV/(role+'.json'))['findings']['pairs']
    base=prior['summary'];sets=dict(prior['groups'])
    sets.update(total=sorted(z),steer=sets['all'],drive=[k for k in z if k.endswith(('02','13'))],
        diagonal=[k for k in z if k.endswith(('03','12'))],seven=prior['seven'])
    assert len(z)==len(f['pairs'])==858
    q={}
    for kind,field in [('scores','q'),('posthoc','exactP')]:
        score={k:(f['pairs'][k] if field=='q' else f['pairs'][k]+v['truth'][0]-v['terms'][0]) for k,v in z.items()}
        assert all(abs(score[k]-z[k][field][3])<=1e-9 for k in z)
        ok={k:sign(x)*sign(z[k]['G'])==1 for k,x in score.items()}
        groups={}
        for key,sub in sets.items():
            c=sum(ok[k] for k in sub)
            assert c==base[kind]['groups'][key]['correct'][3]
            groups[key]=dict(correct=c,n=len(sub),wrong=sorted(k for k in sub if not ok[k]))
        rev=[];false=[];both=0
        for k in sets['all']:
            if k[-2:]!='01':continue
            j=k[:-2]+'23'
            if sign(z[k]['G'])!=sign(z[j]['G']):
                rev.append(k[:-3]);both+=int(ok[k] and ok[j])
            elif sign(score[k])*sign(score[j])<0:false.append(k[:-3])
        assert len(rev)==23 and sorted(false)==base[kind]['reversal']['11']['false']
        assert both==base[kind]['reversal']['11']['both']
        q[kind]=dict(groups=groups,both=both,false=sorted(false))
    return q
def run():
    out=start('RESULT')
    first,second=[load(out/(k+'.json')) for k in ['INDEPENDENT','MAIN']]
    assert first['wall_ns']<load(out/'MAIN_START.json')['wall_ns'] and not first['read_main']
    assert first['gate']==second['gate']==sha(out/'CHECK.json')
    for doc in [first,second]:verify(doc['arrays'])
    X,Y=[np.load(out/(k+'.npy'),allow_pickle=False) for k in ['INDEPENDENT','MAIN']]
    delta=float(np.abs(X-Y).max())
    assert X.shape==Y.shape==(572,2,256) and delta<=1e-9 and np.array_equal(X<=0,Y<=0)
    stats=dict(numeric=0,exact=0,max_error=0.)
    a,b=first['findings'],second['findings']
    match(a,b,stats)
    left=tally(a,True);right=tally(b,False)
    match(left,right,stats)
    prior=load(PREV/'RESULT.json')
    q1=frozen(out,'COLD5','INDEPENDENT',prior);q2=frozen(out,'MAIN5','MAIN',prior)
    match(q1,q2,stats)
    assert right['wrong']==prior['summary']['risk_groups']['all']['mismatch']
    arms=b['arms']
    select=set(right['wrong'])|{k for k,v in arms.items() if v['event']=='rear' and v['T']==400}
    select.update(prior['cases'])
    select.update(['T1097-F0023-V1-B1150','T1097-F0062-V1-B1129'])
    for v in b['rank'].values():
        for k in v['bad']:select.update(k.split('|'))
    assert all(k in arms for k in select)
    finish(out,'RESULT','TRAIN_ENDPOINT_ATTRIBUTION_ONLY',comparison=stats,mask_error=delta,
      projections=X.size,summary=right,factors=FACT,parts=PART,
      cases={k:arms[k] for k in sorted(select)},frozen_q=q2,
      axle_order=['wheel_L','wheel_R','slip_L','slip_R','lateral_projection'],
      complete_order_pass=all(not v['bad'] for v in right['rank'].values()),
      original_gates=prior['summary']['gates'],actor_training_allowed=False,
      new_model=False,risk_return='UNRESOLVED',development_decoded=0,policy_change=False,
      k6='NOT_REEVALUATED',new_layout_gate='NOT_TESTED',gradient='NOT_TESTED',scope='SEEN_TRAIN_ONLY')
if __name__=='__main__':run()
