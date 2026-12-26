"""Reconcile independent points by full key. Preserve all groups, including failures."""
from t1178_control import *
import math
from collections import Counter
from t1165_compare import match
def s(x):return int(x>1e-10)-int(x< -1e-10)
def mean(xs):
    q=list(xs)
    return math.fsum(q)/len(q) if q else None
def rms(xs):
    m=mean(xs)
    return None if m is None else math.sqrt(max(0.,m))
def describe(values):
    def col(j):return math.fsum(v[j]**2 for v in values)
    n=len(values)
    totals=[col(i) for i in range(2,9)]
    totals += [2*math.fsum(v[i]*v[j] for v in values) for i,j in [(6,7),(6,8),(7,8)]]
    assert abs(totals[1]-sum(totals[4:]))<=1e-9
    assert all(abs(q-y-h-e-o)<1e-9 and abs(e-f-a-d)<1e-9 and abs(k-f-a)<1e-9 for y,q,h,e,o,k,f,a,d,c in values)
    counts=[sum(s(v[0])!=s(v[1]) for v in values),sum(abs(v[6])<abs(v[5]) for v in values)]
    counts += [sum(s(v[9]+v[i])*s(v[9])>0 for v in values) for i in (5,6)]
    top=Counter(max([2,3,4],key=lambda i:abs(v[i])) for v in values)
    counts += [top[i] for i in (2,3,4)]
    return [n,counts,totals]

def run():
    out=start('RESULT')
    a,b=[load(out/(v+'.json')) for v in ['INDEPENDENT','MAIN']]
    assert a['read_main'] is False and a['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    stat=dict(exact=0,numeric=0,max_error=0.,independent=sha(out/'INDEPENDENT.json'),main=sha(out/'MAIN.json'))
    f=b['findings']
    match(a['findings'],f,stat)
    prior=load(R/'t1185_wheel_score/RESULT.json')
    assert not prior['training_authorized'] and not any(prior['eligibility'].values())
    arms=f['arms'];pairs=f['pairs'];inter=f['inter'];hist=f['history']
    assert (len(arms),len(pairs),len(inter),len(hist),f['ticks'])==(572,286,143,72,482808)
    assert sorted(n for h in hist.values() for n in h['arms'])==sorted(arms)
    assert sorted(k for h in hist.values() for k in h['pairs'])==sorted(pairs)
    assert sorted(n for v in pairs.values() for n in v['arms'])==sorted(arms)
    key={n:k for k,row in pairs.items() for n in row['arms']}
    def energy(n,v,i):
        x=arms[n]['version'][v]['energy'][i]
        if len(x)==3:assert abs(x[0]-x[1]-x[2])<=1e-9 and x[2]>=-1e-9
        return x
    def endpoint(n,v):return energy(n,v,3)[0]
    assert f['rank']==sorted(arms,key=lambda n:(-endpoint(n,1),n))
    tail=set(f['rank'][:58]);rest=set(arms)-tail
    assert len(tail)==58
    def wheel_metrics(names):
        out={}
        for i,tag in enumerate(['at5','first','last10','endpoint','at6','continue5','continue6']):
            ids=sorted(n for n in names if energy(n,0,i))
            assert ids==sorted(n for n in names if energy(n,1,i))
            block={}
            for u in ids:block.setdefault(arms[u]['hist'],[]).append(u)
            calc=[]
            for v in [0,1]:
                def moments(j):
                    return [mean(energy(n,v,i)[j] for n in ids),
                       mean(mean(energy(n,v,i)[j] for n in z) for z in block.values())]
                vals=[moments(j) for j in range(1 if i in (0,3,4) else 3)]
                calc.append(dict(mse=vals[0],rmse=[math.sqrt(x) if x is not None else None for x in vals[0]],bias2=vals[1] if len(vals)>1 else None,jitter=vals[2] if len(vals)>1 else None))
            out[tag]=dict(n=len(ids),histories=len(block),versions=calc,
                increased=sum(energy(n,1,i)[0]>energy(n,0,i)[0] for n in ids),
                delta_sum=math.fsum(energy(n,1,i)[0]-energy(n,0,i)[0] for n in ids))
        return out
    up={n for n in arms if endpoint(n,1)>endpoint(n,0)}
    wheels={k:wheel_metrics(x) for k,x in [('all',set(arms)),('tail',tail),('other',rest),('up',up),('not_up',set(arms)-up)]}
    for tag in wheels['all']:
        for low,high in [('tail','other'),('up','not_up')]:
            assert abs(wheels[low][tag]['delta_sum']+wheels[high][tag]['delta_sum']-wheels['all'][tag]['delta_sum'])<=1e-9
    for i,m in enumerate(['previous','current']):
        for var,tag in [('5','at5'),('6','at6'),('next','endpoint')]:
            val=prior['wheel_stats'][var]['omega']['overall'][m]['rmse']
            assert abs(wheels['all'][tag]['versions'][i]['rmse'][0]-val)<=1e-9
    def wrong(k,v):
        y,q=pairs[k]['version'][v][:2];assert s(y)
        return s(y)!=s(q)
    old,new=[{k for k in pairs if wrong(k,v)} for v in (0,1)]
    focus=set(prior['tracked_nineteen']);lost=new-old;fixed=old-new
    assert (len(old),len(new),len(lost),len(fixed),len(focus),len(new&focus))==(39,48,29,20,19,9)
    assert focus<=old and lost==set(prior['transition']['Q']['lost']) and fixed==set(prior['transition']['Q']['recovered'])
    assert new&old==set(prior['transition']['Q']['unfixed'])
    touched={key[n] for n in tail}
    assert touched=={k for k,x in pairs.items() if x['tail']}
    rising={k for k,x in pairs.items() if x['endpoint'][1]>x['endpoint'][0]}
    off={k for k,x in pairs.items() if x['late']}
    allp=set(pairs)
    sets=dict(all=allp,tail=touched,other=allp-touched,rising=rising,not_rising=allp-rising,
        current_wrong=new,lost=lost,persistent=old&new,fixed=fixed,focus=focus,focus_persistent=new&focus,
        focus_fixed=focus-new,both_exact=allp-off,either_off=off)
    def details(keys):
        z=sorted(keys)
        stats=[describe([pairs[k]['version'][v] for k in z]) for v in (0,1)]
        return dict(n=len(z),histories=len({pairs[k]['hist'] for k in z}),tail=len(keys&touched),
            rising=len(keys&rising),lost=len(keys&lost),fixed=len(keys&fixed),late=len(keys&off),
            old_wrong=len(keys&old),new_wrong=len(keys&new),
            endpoint_sums=[math.fsum(pairs[k]['endpoint'][v] for k in z) for v in (0,1)],
            C_SSE_change=stats[1][2][1]-stats[0][2][1],stats=stats,keys=z)
    groups={tag:details(ids) for tag,ids in sets.items()}
    checks=dict(exact=0,numeric=0,max_error=0.)
    match(f['stats'],groups['all']['stats'],checks)
    for v,sig in enumerate(['before','after']):
        assert abs(math.sqrt(f['stats'][v][2][1]/286)-prior['transition']['C'][sig]['rmse'])<=1e-9
    mixed={};means={}
    def proportions(keys):
        d=details(keys)
        return [d['new_wrong']/d['n'],d['lost']/d['n'],d['stats'][1][2][1]/d['n'],d['C_SSE_change']/d['n']]
    for h,row in hist.items():
        keys=set(row['pairs']);assert keys and all(pairs[k]['hist']==h for k in keys)
        assert set(row['tail'])==tail&set(row['arms'])
        assert max(max(x) for x in row['spread'])<1e-9
        parts=[keys-touched,keys&touched]
        match(row['stats'],[details(x)['stats'] for x in parts],checks)
        means[h]=proportions(keys)
        if all(parts):
            x,y=map(proportions,parts)
            mixed[h]=dict(other=x,tail=y,delta=[b-a for a,b in zip(x,y)])
    same=dict(n=len(mixed),history_mean=[mean(z[j] for z in means.values()) for j in range(4)],
        means={k:[mean(z[k][j] for z in mixed.values()) for j in range(4)] for k in ('other','tail','delta')},rows=mixed)
    blocks={}
    for v in (0,1):
        true=set();miss=set();false=set()
        for g,rows in inter.items():
            lo,hi=[pairs[g+sig]['version'][v] for sig in (':01',':23')]
            assert all(abs(y-x-z)<1e-9 for x,y,z in zip(lo,hi,rows[v]))
            if s(lo[0])!=s(hi[0]):
                true.add(g)
                if any(s(q[0])!=s(q[1]) for q in [lo,hi]):miss.add(g)
            elif s(lo[1])*s(hi[1])<0:false.add(g)
        assert len(true)==23
        blocks[str(v)]={k:dict(stats=describe([inter[g][v] for g in sorted(ids)]),keys=sorted(ids)) for k,ids in
                    [('all',set(inter)),('true',true),('miss',miss),('false',false)]}
    rear={};err=[set(),set()]
    for n,r in arms.items():
        target=r['T']-100 if r['event']=='rear' else 0
        firsts=[x['rear'][0] for x in r['version']]
        for v,j in enumerate(firsts):
            if j!=target:err[v].add(n)
        if n in err[0]|err[1] or (target==300) or n.endswith(('B1107','B1128','B1172','B1151','B1021')) and n in prior['changed_rear']:
            rear[n]=dict(pair=key[n],Q_wrong=key[n] in new,new_Q_error=key[n] in lost,
                target=target,rank=f['rank'].index(n)+1,tail=n in tail,pair_tail=key[n] in touched,**r)
    assert len(err[0])==10 and len(err[1])==5 and err[1]<=err[0]
    assert err[1]==set(prior['compare_rear']['unfixed']) and set(prior['changed_rear'])<=set(rear)
    union={key[n] for n in err[1]}
    def case(n):return dict(rank=f['rank'].index(n)+1,tail=n in tail,pair=key[n],**arms[n])
    boundary=endpoint(f['rank'][57],1)-endpoint(f['rank'][58],1)
    finish(out,'RESULT','PAIRED_DIAGNOSTIC_ACTOR_NO_GO',comparison=stat,aggregation_check=checks,groups=groups,
        wheels=wheels,same_history=same,interactions=blocks,tail_order=f['rank'][:58],boundary_gap=boundary,
        top5={n:case(n) for n in f['rank'][:5]},rear=rear,rear_five=sorted(err[1]),
        overlap=dict(rear_in_tail=len(err[1]&tail),rear_pairs_touch_tail=len(union&touched),
          rear_pairs=len(union),rear_pairs_wrong=len(union&new),rear_pairs_lost=len(union&lost)),
        physics=0,policy_queries=0,train_only=True,training_authorized=False,development_decoded=0,
        prior_eligibility=prior['eligibility'],new_forecasts=0,direction='UNRESOLVED',whole_run_50mm='NOT_PASSED',
        unseen_layouts='NOT_TESTED',original_score_unchanged=True)
if __name__=='__main__':run()
