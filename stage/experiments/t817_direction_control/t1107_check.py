"""Cold arithmetic path. Only file I/O and resource isolation are shared with the producer."""
import collections, gzip, itertools, json, math, statistics as st, time, traceback
from pathlib import Path
import t1091_r1_exporter as x
S=x.RUNS/'t1107_transfer'
O=S/'analysis'
def sig(v):return (v>1e-10)-(v< -1e-10)
def triple(a):return [min(a),st.median(a),max(a)] if a else None
def main(g):
    pins=x.read(O/'PLAN.json')['inputs']
    for f in ['RESULT.json','CASES.json','PAIRS.json']:pins[str((O/f).relative_to(x.ROOT))]=x.sha(O/f)
    for f,h in pins.items():assert x.sha(x.ROOT/f)==h
    cards=x.read(S/'REGISTRATION.json')['cards']
    fam=x.read(S/'split_manifest.json')['DEVELOPMENT']
    assert len(fam)==len(set(fam))==8 and len(cards)==32
    for name in fam:
        assert x.partition(name)=='DEVELOPMENT'
        base=cards[name+'-W0-V0']
        for i,j in itertools.product(range(2),repeat=2):
            c=cards[f'{name}-W{i}-V{j}']
            assert c['group']==['narrow','wide'][i] and c['speed']==j
            assert c['layout']==name and c['split']=='DEVELOPMENT'
            assert all(c[k]==base[k] for k in base if k not in ['speed','group','origin','velocity'])
            for k in range(5):
                for d in range(2):
                    assert abs(c['origin'][k][d]-base['origin'][k][d]-(.1*i if k==d==0 else 0))<1e-12
                    if (k,d)==(1,1):
                        assert c['velocity'][k][d]==cards[f'{name}-W0-V{j}']['velocity'][k][d]
                        assert (abs(c['velocity'][k][d])>abs(base['velocity'][k][d]))==bool(j)
                    else:assert c['velocity'][k][d]==base['velocity'][k][d]
    cases=x.read(O/'CASES.json');pairs=x.read(O/'PAIRS.json');res=x.read(O/'RESULT.json')
    totals={};out={};err=0.;steps=0;prefixes=0
    ranks=collections.defaultdict(collections.Counter);timing=collections.defaultdict(collections.Counter)
    for k,name in enumerate(sorted(cards)):
        c=cards[name];paths={}
        for b in range(5):
            g.check()
            q=f'{name}-B{b}';src=S/'physical'/f'slot{k%16}'/q
            with gzip.open(src/'ticks.jsonl.gz','rt') as f:t=list(map(json.loads,f))
            paths[b]=t;steps+=len(t);end=t[-1]
            assert all(not z['contact'] and z['status']=='running' for z in t[:-1])
            who='timeout' if end['status']=='timeout' else ['front','rear'][int(end['contact'][0][-1])]
            a,bm=([row['gap'][j] for row in t] for j in [0,1])
            minimum=[min(a)*1000,min(bm)*1000];safe=who=='timeout' and min(minimum)>=50
            cleared=True
            for j in (0,1):
                v=c['velocity'][j][1]
                pos=c['origin'][j][1]+v*len(t)/500
                cleared &= (pos-end['qpos'][1])*(1 if v>0 else -1)>.305 and end['gap'][j]>t[-51]['gap'][j]
            cross=who=='timeout' and cleared
            r=cases[q]
            assert (who,safe,minimum,len(t),cross)==(r['outcome'],r['safe'],r['min_mm'],r['steps'],r['crossed'])
            assert r['at_min']==[a.index(min(a))+1,bm.index(min(bm))+1] and r['first_contact']==(None if who=='timeout' else len(t))
            assert r['recovery_reached']==(len(t)>[0,700,700,700,900][b])
            assert abs(r['rtg']-math.fsum(z['reward'] for z in t[400:]))<1e-9
            assert all(abs(math.fsum(z['terms'][j] for z in t[400:])-r['components'][j])<1e-8 for j in range(10))
            assert r['worst_proximity']==min(z['terms'][6] for z in t[400:])
            out[name,b]=(who,safe,cross,min(minimum),len(t),minimum)
        for i,j in itertools.combinations(range(5),2):
            g.check();p=pairs[f'{name}:{i}-{j}']
            n=min(len(paths[i]),len(paths[j]))
            start=100 if i==0 else 900 if (i,j)==(1,4) else 700
            assert paths[i][:start]==paths[j][:start];prefixes+=1
            def money(b):
                t=paths[b]
                full=math.fsum(z['reward'] for z in t[400:])
                same=math.fsum(z['reward'] for z in t[400:n])
                short=math.fsum(z['reward']-(z['terms'][6] if z['step']>n else 0) for z in t[400:])
                worst=math.fsum(z['reward']-z['terms'][6] for z in t[400:])+min(z['terms'][6] for z in t[400:])
                return dict(actual=full,common=same,no_tail=short,once=worst,from_split=math.fsum(z['reward'] for z in t[start:]))
            m1,m2=money(i),money(j)
            for tag in ['all']+(['fixed'] if i>0 else []):
                for target in ('safe','survive'):
                    def ok(b):return int(out[name,b][1] if target=='safe' else out[name,b][0]=='timeout')
                    d=ok(i)-ok(j)
                    assert p[target]==d
                    for key in m1:
                        diff=m1[key]-m2[key]
                        if key!='from_split':
                            err=max(err,abs(diff-p[key]))
                            assert err<1e-8 and sig(diff)==sig(p[key])
                        if d:ranks[tag,target,key][sig(diff)*d]+=1
                timing[tag]['pairs']+=1
                timing[tag]['changed_from_401']+=sig(m1['from_split']-m2['from_split'])!=sig(p['actual'])
                timing[tag]['identical_before_end']+=int(n<=start)
    for tag in ['all','fixed']:
        assert timing[tag]['pairs']==res['counts'][tag]['all_pairs']
        for target in ['safe','survive']:
            for key in ['actual','common','no_tail','once','from_split']:
                z=ranks[tag,target,key]
                a=dict(n=sum(z.values()),better=z[1],tie=z[0],worse=z[-1])
                totals[f'{tag}.{target}.{key}']=a
                if key!='from_split':assert a==res['counts'][tag][target][key]
    arms={};exchange={};moves={}
    for b in range(5):
        for group in ['all','W0','W1','V0','V1','W0-V0','W0-V1','W1-V0','W1-V1']:
            ns=[name for name in cards if group=='all' or name.endswith(group) or group in name.split('-')]
            rs=[out[name,b] for name in ns];ps=[out[name,0] for name in ns];both=list(zip(ps,rs))
            z=collections.Counter(v[0] for v in rs)
            orig=sum(p[1] for p in ps);rear=sum(p[0]=='rear' for p in ps)
            lost=sum(p[1]>r[1] for p,r in both);gain=sum(p[0]=='rear' and r[1] for p,r in both)
            vals=dict(n=len(ns),front=z['front'],rear=z['rear'],survived=z['timeout'],crossed=sum(r[2] for r in rs),safe=sum(r[1] for r in rs),
                  base_safe=orig,lost=lost,base_rear=rear,rear_to_front=sum(p[0]=='rear' and r[0]=='front' for p,r in both),rear_to_safe=gain,
                  new_hit=sum(p[0]=='timeout' and r[0]!='timeout' for p,r in both),min_mm=triple([r[3] for r in rs]),
                  survivor_mm=triple([r[3] for r in rs if r[0]=='timeout']),first_contact=triple([r[4] for r in rs if r[0]!='timeout']),
                  pass_engineering=None if min(orig,rear)==0 else (z['timeout']==len(rs) and not lost and gain>0))
            assert vals==res['arms'][str(b)][group],(b,group,vals)
            if group=='all':arms[b]=vals
        def cat(n):
            v=out[n,b]
            return '50mm' if v[1] else v[0]
        for dim in ['width','speed']:
            old,new=('W0','W1') if dim=='width' else ('V0','V1')
            moves[f'B{b}.{dim}']=dict(collections.Counter(cat(n)+'->'+cat(n.replace(old,new)) for n in cards if old in n))
    for tag,bs in [('all',range(5)),('fixed',range(1,5))]:
        byspeed={}
        for slow in sorted(cards):
            if not slow.endswith('V0'):continue
            byspeed[slow[:-3]]=[[b for b in bs if out[slow[:-1]+str(v),b][1]] for v in [0,1]]
        exchange[tag]=dict(sets=byspeed,unique_swap=sum(len(a)==len(b)==1 and a!=b for a,b in byspeed.values()),
            unique_same=sum(len(a)==len(b)==1 and a==b for a,b in byspeed.values()),any_safe_both=sum(bool(a and b) for a,b in byspeed.values()))
    assert steps==x.read(S/'cold/RESULT.json')['steps'] and len(out)==160 and prefixes==320
    x.write(O/'INDEPENDENT.json',dict(status='PASS_RECOMPUTATION',arms=arms,paired_movement=moves,safe_sets=exchange,
        timing=timing,counts=totals,common_prefix_pairs=prefixes,steps=steps,max_pair_error=err,inputs=pins,resources=g.stats(),**x.identity(),**x.BASE))
    print(arms,exchange['all'])
if __name__=='__main__':
    with x.locked():
        try:main(x.Guard())
        except Exception:
            x.write(O/f'CHECK_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc()));raise
