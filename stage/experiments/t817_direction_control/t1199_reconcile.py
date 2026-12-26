"""Reconcile post-seal CPU and GPU scores and apply only preregistered tests."""
from t1199_sources import *
from t1165_compare import match
def sign(x):return int(x>1e-10)-int(x< -1e-10)
def compare(x,y):
    s=dict(exact=0,numeric=0,max_error=0.)
    match(x,y,s)
    return s
def moments(v,cold):
    assert len(v)
    if cold:return [math.fsum(abs(x) for x in v)/len(v),math.sqrt(math.fsum(x*x for x in v)/len(v))]
    return [float(np.mean(np.abs(v))),float(np.mean(np.square(v))**.5)]
def summary(data,parent,prior,cold):
    a=data['arms'];p=data['pairs'];it=data['inter']
    gates={};motion={}
    for group in ['covered','full']:
        motion[group]=[]
        for j in (2,3):
            v=[r['beats'][j] for r in a.values() if len(r['beats'])>j and (group=='covered' or r['T']==400)]
            stats=dict(n=len(v),roll=moments([r['roll'] for r in v],cold),pitch=moments([r['pitch'] for r in v],cold))
            for key in ['D','yaw','slip']:
                rows=[x[key] for x in v]
                old=moments([u[0] for u in rows],cold);new=moments([u[2] for u in rows],cold)
                stats[key]=dict(old=old,new=new,nonzero=sum(sign(u[0])!=0 for u in rows),
                    direction=sum(sign(u[0])*sign(u[1])==1 for u in rows),
                    worse=sum(abs(u[2])>abs(u[0])+1e-10 for u in rows),
                    better=sum(abs(u[2])+1e-10<abs(u[0]) for u in rows),
                    excluded=sum(u[5]>1e-9 for u in rows),floor=moments([u[5] for u in rows],cold))
                gates[group+str(j+1)+'_'+key]=all(x<=y if key=='slip' else x<y for x,y in zip(new,old))
            motion[group].append(stats)
    assert [d['n'] for d in motion['covered']]==[512,396] and [d['n'] for d in motion['full']]==[384,384]
    risk={}
    for group in ['all','front','early_rear','last_rear','none']:
        sub={n:r for n,r in a.items() if group=='all' or r['event']==group or
             (r['event']=='rear' and group==('last_rear' if r['T']==400 else 'early_rear'))}
        wrong=[{n for n,r in sub.items() if r[b][:2]!=[r['event'],r['target']]} for b in ('before','after')]
        u,v=wrong
        risk[group]=dict(n=len(sub),old=len(sub)-len(u),new=len(sub)-len(v),fixed=sorted(u-v),lost=sorted(v-u),
            wrong=sorted(v),late=sorted(n for n,r in sub.items() if r['after'][1]>r['T']))
    assert risk['all']['old']==556
    gates['role_time']=risk['all']['new']==572
    gates['risk_preserved']=not risk['all']['lost']
    for k,v in data['rank'].items():
        assert len(v['before']['bad'])==6 and not v['before']['ties']
        gates[k+'_ordered']=not v['after']['bad']
    base=parent['summary']['groups']
    groups=dict(prior['groups'])
    groups.update(total=sorted(p),drive=[k for k in p if k.endswith(('02','13'))],
        diagonal=[k for k in p if k.endswith(('03','12'))],seven=prior['seven'],
        other=sorted(set(groups['all'])-set(prior['seven'])),
        correct248=sorted(set(groups['all'])-set(base['all']['wrong'])),
        remain3=base['remain3']['wrong'],recover35=base['recover35']['wrong'])
    assert all(sign(v['G']) for v in p.values())
    def score(sub,post):
        def good(k,j):
            r=p[k];u=r['post'][j] if post else r[['old','new'][j]][4]
            return sign(u)*sign(r['G'])==1
        u,v=[{k for k in sub if not good(k,j)} for j in (0,1)]
        return dict(n=len(sub),old=len(sub)-len(u),new=len(sub)-len(v),lost=sorted(v-u),fixed=sorted(u-v),wrong=sorted(v))
    results={k:score(v,False) for k,v in groups.items()}
    posthoc={k:score(v,True) for k,v in groups.items()}
    for k,v in results.items():
        if k in base:assert (v['n'],v['old'])==(base[k]['n'],base[k]['correct'])
    for k,n in [('all',272),('total',816),('drive',285),('diagonal',285)]:
        gates[k]=results[k]['new']>=n
    for k in ('seven','focus','focus_persistent','correct','prior_correct','protected242','correct248','remain3'):
        gates[k]=results[k]['new']==results[k]['n']
    gates['posthoc_seven']=posthoc['seven']['new']==7
    gates['posthoc_other']=posthoc['other']['new']==279
    gates['no_new_loss']=not results['total']['lost']
    gates['folds']=all(results['fold'+str(i)]['new']>=max([results['fold'+str(i)]['old'],minimum]+prior['summary']['scores']['groups']['fold'+str(i)]['correct']) for i,minimum in enumerate([53,52,45,50,47]))
    flips=sorted(k for k in it if sign(p[k+':01']['G'])*sign(p[k+':23']['G'])<0)
    assert len(flips)==23
    interactions={};speed={}
    for field in ['old','new']:
        def ok(k):return sign(p[k]['G'])*sign(p[k][field][4])==1
        def flip(k):return sign(p[k+':01'][field][4])*sign(p[k+':23'][field][4])<0
        interactions[field]=dict(both=sum(ok(k+':01') and ok(k+':23') for k in flips),
            false=sorted(k for k in it if k not in flips and flip(k)),
            correct=sum(sign(v['G'])*sign(v[field][4])==1 for v in it.values()),
            failed=sorted(k for k in flips if not(ok(k+':01') and ok(k+':23'))))
        speed[field]={}
        for tag in ('V1','V2'):
            for rev in (True,False):
                sub=[]
                for k in p:
                    if '-'+tag+':' not in k:continue
                    u=k.replace('-'+tag+':','-V0:')
                    if (sign(p[k]['G'])!=sign(p[u]['G']))==rev:sub.append(ok(k) and ok(u))
                speed[field][tag+('_flip' if rev else '_same')]=[sum(sub),len(sub)]
    assert interactions['old']['both']==8 and len(interactions['old']['false'])==14
    gates['reversals']=interactions['new']['both']==23 and not interactions['new']['false']
    gates['speed']=all(x==y and y>0 for x,y in speed['new'].values())
    for s in ['01','23']:gates['F0035_'+s]='T1097-F0035-V0:0:'+s not in results['all']['wrong']
    for k,row in [('high',p['T1097-F0062-V1:31:23']),('inter',it['T1097-F0062-V1:31'])]:
        gates['B1128_'+k]=sign(row['truth'][3])*sign(row['new'][3])==1
    gates['B1128_exact']='T1097-F0062-V1-B1128' not in risk['all']['wrong']
    channels={}
    for j,key in enumerate(['progress','heading','remainder','collision','Q']):
        channels[key]={b:moments([p[k][b][j]-(p[k]['truth'][j] if j<4 else p[k]['G']) for k in groups['all']],cold) for b in ['old','new']}
    return dict(motion=motion,risk=risk,groups=results,posthoc=posthoc,rank=data['rank'],
        interactions=interactions,speed=speed,channels=channels,tests=gates,screen_pass=all(gates.values()))
def run():
    out=start('RESULT')
    first,second=[load(out/(k+'.json')) for k in ['INDEPENDENT','MAIN']]
    assert first['wall_ns']<load(out/'MAIN_START.json')['wall_ns'] and not first['read_main']
    assert first['gate']==second['gate']==sha(out/'CHECK.json')
    u,v=first['findings'],second['findings']
    diff=compare(u,v)
    parent=load(P/'RESULT.json');prior=load(Q/'RESULT.json')
    a=summary(u,parent,prior,True);b=summary(v,parent,prior,False)
    comp=compare(a,b)
    names=set(parent['cases'])|set(b['risk']['all']['wrong'])
    focus=set(prior['groups']['focus'])|set(prior['seven'])|set(b['groups']['remain3']['wrong'])|set(parent['summary']['groups']['remain3']['wrong'])
    focus.update(['T1097-F0035-V0:0:01','T1097-F0035-V0:0:23'])
    finish(out,'RESULT','SEEN_TRAIN_TAIL_YAW_ONLY',comparison=diff,summary_comparison=comp,summary=b,
        cases={k:v['arms'][k] for k in names},focus={k:v['pairs'][k] for k in focus},
        focus_inter={k:v['inter'][k] for k in set(n[:-3] for n in focus)},
        error_fields=['old','forecast_old_error','new','minimum_error','maximum_error','distance_from_interval'],
        original_gates=parent['original_gates'],direction='UNRESOLVED',actor_training_allowed=False,
        calibrated_risk='NOT_RETESTED',continuous_support='NOT_RETESTED',k6='NOT_RETESTED',
        unseen_layouts='NOT_TESTED',gradient='NOT_TESTED',whole_run_50mm='NOT_PASSED',development_decoded=0)
if __name__=='__main__':run()
