"""Reconcile both independent routes. All membership from outcomes is post-seal only."""
from t1196_sources import *
from t1165_compare import match
from collections import Counter
def compare(a,b):
    d=dict(exact=0,numeric=0,max_error=0.)
    match(a,b,d)
    return d
def sign(x):return int(x>1e-10)-int(x< -1e-10)
def metric(v,cold):
    if cold:
        return [math.fsum(map(abs,v))/len(v),math.sqrt(math.fsum(x*x for x in v)/len(v))]
    return [float(np.mean(np.abs(v))),float(np.mean(np.square(v))**.5)]
def evaluate(f,g,seven,cold,base):
    rec=f['pairs'];inter=f['inter'];arms=f['arms']
    keys=sorted(rec)
    sets=dict(g)
    sets.update(steer=g['all'],total=keys,drive=[k for k in keys if k.endswith(('02','13'))],
        diagonal=[k for k in keys if k.endswith(('03','12'))],seven=seven,
        other=sorted(set(g['all'])-set(seven)))
    assert [len(sets[k]) for k in ['total','drive','diagonal','steer','seven','other','focus','focus_persistent','harmed','correct','prior_correct']]==[858,286,286,286,7,279,19,9,12,238,247]
    sets['low_drive']=[k for k in g['all'] if k.endswith('01')]
    sets['high_drive']=[k for k in g['all'] if k.endswith('23')]
    for k in keys:assert sign(rec[k]['G'])!=0
    flips=sorted(k for k in inter if sign(rec[k+':01']['G'])!=sign(rec[k+':23']['G']))
    assert len(flips)==23
    def track(field):
        ok={k:[sign(v['G'])*sign(u)==1 for u in v[field]] for k,v in rec.items()}
        groups={}
        for label,sub in sets.items():
            n=len(sub);a,b,c,d=counts=[sum(ok[k][j] for k in sub) for j in range(4)]
            effect=[.5*((b-a)+(d-c)),.5*((c-a)+(d-b)),d-b-c+a]
            assert effect[0]+effect[1]==d-a
            changes={}
            for j,name in enumerate(CELLS):
                changes[name]=dict(fixed=sorted(k for k in sub if not ok[k][0] and ok[k][j]),
                    lost=sorted(k for k in sub if ok[k][0] and not ok[k][j]),
                    ties=sum(sign(rec[k][field][j])==0 for k in sub))
            groups[label]=dict(n=n,correct=counts,contribution=effect,changes=changes)
        group_rev={};speed={}
        for j,name in enumerate(CELLS):
            good=[k for k in flips if ok[k+':01'][j] and ok[k+':23'][j]]
            false=sorted(k for k in inter if k not in flips and sign(rec[k+':01'][field][j])*sign(rec[k+':23'][field][j])<0)
            group_rev[name]=dict(both=len(good),wrong=sorted(set(flips)-set(good)),false=false)
            speed[name]={}
            for tag in ('V1','V2'):
                for rev in [True,False]:
                    uu=[]
                    for k in keys:
                        if '-'+tag+':' not in k:continue
                        l=k.replace('-'+tag+':','-V0:')
                        if (sign(rec[k]['G'])!=sign(rec[l]['G']))==rev:uu.append(ok[k][j] and ok[l][j])
                    speed[name][tag+('_flip' if rev else '_same')]=[sum(uu),len(uu)]
        return dict(groups=groups,reversal=group_rev,speed=speed)
    scores=track('q');proxy=track('exactP')
    assert scores['groups']['total']['correct'][0]==807 and scores['groups']['steer']['correct'][0]==242
    assert proxy['groups']['other']['correct'][0]==271 and proxy['groups']['seven']['correct'][0]==5
    def channel(table,sub,col,index):
        truth=[table[k]['truth'][col] for k in sub]
        real=list(map(sign,truth))
        result=dict(n=len(sub),nonzero=sum(x!=0 for x in real))
        for name,j in zip(['old','new'],index):
            pred=[table[k]['terms'][j] for k in sub]
            correct=sum(sign(x)*y==1 for x,y in zip(pred,real))
            mae,rmse=metric([v-u for u,v in zip(truth,pred)],cold)
            result[name]=dict(correct=correct,mae=mae,rmse=rmse,
                predicted_nonzero_on_zero=sum(y==0 and sign(x)!=0 for x,y in zip(pred,real)),
                incorrect=sorted(k for k,y,x in zip(sub,real,pred) if y!=0 and y*sign(x)!=1))
        return result
    channels={}
    for label,col,idx in [('remainder',2,[2,3]),('collision',3,[4,5])]:
        u={k:channel(rec,sets[k],col,idx) for k in ['total','steer','drive','diagonal','seven','other','focus_persistent','harmed']}
        u['inter']=channel(inter,sorted(inter),col,idx)
        channels[label]=u
    risk={}
    for k,v in arms.items():
        actual=v['event'];event=v['forecast_event'];obs=v['observable']
        correct=(event==actual and v['actual_first']==v['forecast_first'])
        assert not (actual=='none' and v['T']!=400)
        risk[k]=dict(truth=actual,forecast=event,observable=obs,exact=correct,
              after_stop=v['forecast_first']>v['T'],observed_end=v['T'],predicted_first=v['forecast_first'])
    risk_groups={}
    for label in ['none','rear','front','all','rear_end','rear_early']:
        selected={n:v for n,v in risk.items() if label=='all' or v['truth']==label or
                   (v['truth']=='rear' and label==('rear_end' if v['observed_end']==400 else 'rear_early'))}
        risk_groups[label]=dict(n=len(selected),exact=sum(v['exact'] for v in selected.values()),
            mismatch=sorted(n for n,v in selected.items() if not v['exact']),
            observed=dict(Counter(v['observable'] for v in selected.values())),
            after_stop=sum(v['after_stop'] for v in selected.values()))
    def right(row):return sign(row['terms'][5])*sign(row['truth'][3])==1
    m=scores['groups'];rev=scores['reversal']['11'];speed=scores['speed']['11']
    gates={k:m[k]['correct'][3]>=v for k,v in [('total',816),('steer',272),('drive',284),('diagonal',283)]}
    gates.update({k:m[k]['correct'][3]==m[k]['n'] for k in ('seven','focus','focus_persistent','correct','prior_correct','protected242')})
    gates.update(confirmed_seven=proxy['groups']['seven']['correct'][3]==7,
            protected279=proxy['groups']['other']['correct'][3]==279,
            role_and_time=risk_groups['all']['exact']==572,
            B1128_exact=risk['T1097-F0062-V1-B1128']['exact'] and risk['T1097-F0062-V1-B1128']['truth']=='rear',
            B1128_high=right(rec['T1097-F0062-V1:31:23']),B1128_inter=right(inter['T1097-F0062-V1:31']),
            F0035=sign(rec['T1097-F0035-V0:0:23']['q'][3])*sign(rec['T1097-F0035-V0:0:23']['G'])==1,
            reversals=rev['both']==23,zero_false=not rev['false'],speed=all(a==b and b>0 for a,b in speed.values()),
            folds=all(m['fold'+str(i)]['correct'][3]>=max(base['scores']['groups']['fold'+str(i)]['correct'][j] for j in [0,3]) for i in range(5)))
    for label,v in channels.items():
        for k in ('mae','rmse'):gates[label+'_'+k]=v['steer']['new'][k]<v['steer']['old'][k]
    for stat in ('mae','rmse'):
        gates['heading_vs_initial_'+stat]=base['channels']['heading']['steer']['new'][stat]<base['channels']['heading']['steer']['old'][stat]
        gates['collision_vs_initial_'+stat]=channels['collision']['steer']['new'][stat]<base['channels']['collision']['steer']['old'][stat]
    breakdown={};strata={}
    for label in ['total','steer','drive','diagonal','seven','other','lost8','focus','focus_persistent','high_drive','low_drive','inter']:
        tab,sub=(inter,sorted(inter)) if label=='inter' else (rec,sets[label])
        breakdown[label]={}
        for j,name in enumerate(PARTS):
            errors=[tab[k]['errors'][j] for k in sub]
            mae,rmse=metric(errors,cold)
            breakdown[label][name]=dict(mae=mae,rmse=rmse,above_tie=sum(abs(x)>1e-10 for x in errors),
                max_abs=max(map(abs,errors)))
        if label=='inter':continue
        strata[label]={}
        for zero in [True,False]:
            for same in [True,False]:
                sel=[k for k in sub if (sign(rec[k]['truth'][3])==0)==zero and (sign(rec[k]['terms'][5])==0)==same]
                tag=('zero' if zero else 'nonzero')+('_same' if same else '_cross')
                def tally(field):
                    return [sum(sign(rec[k][field][j])*sign(rec[k]['G'])==1 for k in sel) for j in range(4)]
                strata[label][tag]=dict(n=len(sel),q=tally('q'),exactP=tally('exactP'),
                    soft_nonzero=sum(sign(rec[k]['terms'][4])!=0 for k in sel),
                    soft_direction=sum(sign(rec[k]['terms'][4])*sign(rec[k]['truth'][3])==1 for k in sel),
                    event_direction=sum(sign(rec[k]['terms'][5])*sign(rec[k]['truth'][3])==1 for k in sel))
        assert sum(x['n'] for x in strata[label].values())==len(sub)
    return dict(breakdown=breakdown,strata=strata,scores=scores,posthoc=proxy,risk=risk,risk_groups=risk_groups,channels=channels,
                gates=gates,local_pass=all(gates.values()),true_reversals=flips)
def run():
    out=start('RESULT')
    order=['COLD5','MAIN5','CHECK','INDEPENDENT','MAIN']
    docs={k:load(out/(k+'.json')) for k in order}
    for k,j in zip(order,order[1:]+['RESULT']):assert docs[k]['wall_ns']<load(out/(j+'_START.json'))['wall_ns']
    assert docs['INDEPENDENT']['read_main'] is False
    assert docs['INDEPENDENT']['gate']==docs['MAIN']['gate']==sha(out/'CHECK.json')
    a,b=[docs[k]['findings'] for k in order[-2:]]
    comparison=compare(a,b)
    prior=load(PARENT/'RESULT.json')
    g=dict(prior['groups']);base=prior['summary'];seven=sorted(prior['seven'])
    assert len(seven)==7 and 'T1097-F0036-V0:16:23' in seven and 'T1097-F0054-V0:41:23' in seven
    g['lost8']=sorted(base['posthoc']['groups']['other']['changes']['11']['lost'])
    g['protected242']=sorted(k for k in g['all'] if sign(a['pairs'][k]['G'])*sign(a['pairs'][k]['q'][0])==1)
    assert len(g['lost8'])==8 and len(g['protected242'])==242
    for f in (a,b):
        assert g['lost8']==sorted(k for k in g['all'] if k not in seven and sign(f['pairs'][k]['G'])*sign(f['pairs'][k]['exactP'][0])!=1)
        assert g['protected242']==sorted(k for k in g['all'] if sign(f['pairs'][k]['G'])*sign(f['pairs'][k]['q'][0])==1)
    left=evaluate(a,g,seven,True,base);right=evaluate(b,g,seven,False,base)
    summary_compare=compare(left,right)
    pred=docs['MAIN5']['predictions'];cases={}
    for n,x in prior['cases'].items():
        key=x['pair'];k=key[:-3]
        cases[n]=dict(pair=key,timing=right['risk'][n],prediction=pred['arms'][n],
            pair_result=b['pairs'][key],interaction=b['inter'][k],previous_k6=x['previous_k6'])
    focus=sorted(set(seven+g['focus_persistent']+g['focus']+g['harmed']+g['lost8']+['T1097-F0035-V0:0:23']))
    finish(out,'RESULT','TRAIN_REMAINDER_EVENT_ONLY',comparison=comparison,summary_compare=summary_compare,
        summary=right,groups=g,seven=seven,cases=cases,focus={k:b['pairs'][k] for k in focus},
        truth_columns=['progress','heading','other','collision'],terms_columns=['P','A1','R0','R1','B1','B2'],parts=PARTS,
        cells=CELLS,effects=['remainder','event','factorial_interaction'],bounds='TRAIN_ONLY_NOT_HOLDOUT',
        actor_training_allowed=False,direction='UNRESOLVED',unseen_layouts='NOT_TESTED',gradient='NOT_TESTED',
        development_decoded=0,role_k6='NOT_REEVALUATED',whole_run_50mm='NOT_PASSED',
        evidence={k:sha(out/(k+'.json')) for k in order})
if __name__=='__main__':run()
