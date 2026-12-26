"""Separate native-only audit of the matched first-fork study, no optimizer or simulator."""
import math,json,gzip,itertools,collections,time,traceback,statistics as st,sys
from pathlib import Path
import t1091_r1_exporter as x
def sign(v):return int(v>1e-10)-int(v< -1e-10)
def main(s,g):
    o=s/'analysis';r=x.read(o/'RESULT.json');cases=x.read(o/'CASES.json');pairs=x.read(o/'PAIRS.json')
    for p,h in x.read(o/'PLAN.json')['inputs'].items():assert x.sha(x.ROOT/p)==h
    cards=x.read(s/'REGISTRATION.json')['cards']
    support=x.read(x.RUNS/'t1098_readout/preflight/support_contract.json')
    assert x.read(s/'cold/RESULT.json')['status']=='PASS' and len(cards)==32
    val={};arm={};dist=[];obs=set();err=0.;early=[];steps=0
    for idx,n in enumerate(sorted(cards)):
        card=cards[n];k=card['layout']
        assert card['split']==x.partition(k)=='TRAIN'
        c=cards[k+'-W0-V0'];w=int('W1' in n);v=int('V1' in n)
        assert all(c[j]==card[j] for j in c if j not in ['group','speed','velocity','origin'])
        assert card['origin'][1:]==c['origin'][1:] and abs(card['origin'][0][0]-c['origin'][0][0]-.1*w)<1e-12
        assert c['origin'][0][1]==card['origin'][0][1] and c['velocity'][0]==card['velocity'][0] and c['velocity'][2:]==card['velocity'][2:]
        assert c['velocity'][1][0]==card['velocity'][1][0] and (abs(card['velocity'][1][1])>abs(c['velocity'][1][1]))==bool(v)
        assert card['velocity']==cards[f'{k}-W0-V{v}']['velocity']
        paths={}
        for b in range(5):
            g.check()
            tag=n+'-B'+str(b);ep=s/'physical'/f'slot{idx%16}'/tag
            ds=list(map(json.loads,(ep/'decisions.jsonl').open()))
            with gzip.open(ep/'ticks.jsonl.gz','rt') as f:t=list(map(json.loads,f))
            steps+=len(t)
            for q in ds:
                dist.append(tuple(min(math.dist(a,v0) for v0 in support['train_actions']) for a in (q['command']['a'],q['query'])))
            if not b:base=t[:400];past=ds[:4]
            assert t[:400]==base and ds[:4]==past
            if len(t)<=600:
                assert not cases[tag]['reached']
                early.append(tag);continue
            x0=ds[4]
            assert all(z['command']['a']==z['query'] for z in ds[7:])
            token=(x.digest([z['frame']['packet'] for z in ds[1:7]]),x.digest(x0['command']['a']))
            assert token==(x0['observation_hash'],x0['action_hash'])
            obs.add(token)
            def low(a):return [min(z['gap'][i] for z in a)*1000 for i in [0,1]]
            mm=low(t);q=t[600:900];u=t[600:];paths[b]=u
            who='timeout' if not t[-1]['contact'] else ('rear' if t[-1]['contact']==['real_circle_obs_1'] else 'front')
            info=dict(outcome=who,steps=len(t),mins=mm,prior=min(low(base))<50,remaining_mm=low(u),short_hit=bool(q[-1]['contact']),
              safe=(min(mm)>=50 and who=='timeout'),short_safe=len(q)==300 and not q[-1]['contact'] and min(low(q))>=50,short_full=len(q)==300,
              first_below=next((z['step'] for z in t if min(z['gap'])<.05),None),action=x0['command']['a'])
            assert all(cases[tag][j]==z for j,z in info.items())
            arm[n,b]=info
            err=max(err,abs(math.fsum(z['reward'] for z in u)-cases[tag]['rtg']))
            for j in range(10):err=max(err,abs(math.fsum(z['terms'][j] for z in u)-cases[tag]['components'][j]))
        if not paths:continue
        for a,b in itertools.combinations(range(5),2):
            key=f'{n}:{a}-{b}';l,m=arm[n,a],arm[n,b]
            cut=min(len(paths[a]),len(paths[b]))
            def utility(j):
                seq=paths[j];p=min(z['terms'][6] for z in seq)
                return [math.fsum(z['reward'] for z in seq),
                     math.fsum(z['reward'] for z in seq[:cut])+math.fsum(z['reward']-z['terms'][6] for z in seq[cut:]),
                     p+math.fsum(z['reward']-z['terms'][6] for z in seq),
                     p+math.fsum(z['reward']-z['terms'][6]-z['terms'][9] for z in seq)]
            z=dict(zip(['raw','no_tail','once','no_stall'],[u-v for u,v in zip(utility(a),utility(b))]))
            for key0,v0 in z.items():
                err=max(err,abs(v0-pairs[key][key0]))
                assert sign(v0)==sign(pairs[key][key0])
            kind='reference' if a==0 else 'drive' if l['action'][1]==m['action'][1] else 'steer' if l['action'][0]==m['action'][0] else 'both'
            extra=dict(alive=int(l['outcome']=='timeout')-int(m['outcome']=='timeout'),safe=l['safe']-m['safe'],
                   short_alive=m['short_hit']-l['short_hit'],short_safe=l['short_safe']-m['short_safe'],kind=kind)
            assert all(pairs[key][j]==v for j,v in extra.items())
            val[key]=dict(**z,**extra)
    assert len(obs)==r['distinct'] and not r['conflicts'] and len(dist)==r['frames'] and len(early)==r['preterminal']
    assert [sum(u>support['d_max'] for u in series) for series in zip(*dist)]==r['outside'] and err<1e-8
    assert max(abs(max(u)-v) for u,v in zip(zip(*dist),r['max_dist']))<1e-10
    assert steps==x.read(s/'cold/RESULT.json')['steps']
    for b in range(5):
        rows=[(arm[n,0],arm[n,b]) for n in cards if (n,b) in arm]
        c=collections.Counter();gaps=[]
        for p,q in rows:
            c[q['outcome']]+=1;c['n']+=1
            for key in ['short_hit','short_safe','prior','safe']:c[key]+=q[key]
            c['short_incomplete']+=not q['short_full']
            c['later_failure']+=q['short_safe'] and not q['prior'] and not q['safe']
            c['lost']+=p['safe']>q['safe']
            c['new_contact']+=p['outcome']=='timeout' and q['outcome']!='timeout'
            c['rear_to_safe']+=p['outcome']=='rear' and q['safe']
            gaps.append(min(q['mins']))
        c['median_mm']=st.median(gaps);c['minimum_mm']=min(gaps)
        assert all(c[k]==v for k,v in r['arms'][str(b)].items())
    clusters={};flips={}
    for kind,c in r['groups'].items():
        data={n:z for n,z in val.items() if kind==z['kind'] or kind=='all' or (kind=='fixed' and z['kind']!='reference')}
        assert c['n']==len(data)
        for lab in ['alive','safe']:
            subset={n:z for n,z in data.items() if z[lab]}
            starts=sorted(set(k.split(':')[0] for k in subset))
            clusters[kind+'.'+lab]=dict(starts=starts,families=len({z.split('-W')[0] for z in starts}))
            assert c[lab]['n']==len(subset) and c[lab]['short_same_direction']==sum(z['short_'+lab]==z[lab] for z in subset.values())
            for key in ['raw','once','no_tail','no_stall']:
                counter=collections.Counter(sign(q[key])*q[lab] for q in subset.values())
                assert [counter[j] for j in (1,0,-1)]==c[lab][key]
    for kind,meta in r['cross'].items():
        c=collections.Counter(unique_swap=0,unique_same=0,no_safe_both=0);flips[kind]={}
        for u,p in val.items():
            if 'V1:' in u or kind=='fixed' and p['kind']=='reference':continue
            v=val[u.replace('V0:','V1:')]
            for key in ['alive','safe','raw']:
                flag=sign(p[key])*sign(v[key]);c[key+'_'+{0:'tie',1:'same',-1:'flip'}[flag]]+=1
                if flag==-1:flips[kind].setdefault(u,{})[key]=[p[key],v[key]]
        for base,sets in meta['safe_sets'].items():
            left,right=[[b for b in range(int(kind=='fixed'),5) if arm[base+'-V'+str(j),b]['safe']] for j in [0,1]]
            assert sets==[left,right]
            if len(left)==len(right)==1:c['unique_same' if left==right else 'unique_swap']+=1
            c['no_safe_both']+=int(not left and not right)
        assert dict(c)==meta['counts']
    assert len(val)==len(pairs)
    a=r['arms'];b0=a['0']
    decision='NOT_ESTIMABLE' if not b0['safe'] or not b0['rear'] else 'FAIL'
    if decision=='FAIL' and not early and sum(r['outside'])==0 and r['groups']['all']['alive']['n'] and r['groups']['all']['safe']['n']:
        if any(z['rear_to_safe'] and sum(z[j] for j in ['rear','lost','new_contact'])==0 for z in a.values()):decision='PASS'
    assert decision==r['engineering']
    x.write(o/'INDEPENDENT.json',dict(status='PASS_RECOMPUTATION',engineering=decision,steps=steps,early=early,
      clusters=clusters,flips=flips,commands=len(dist),cases=len(obs),pairs=len(val),max_error=err,source=x.sha(Path(__file__).resolve()),
      inputs={f:x.sha(o/f) for f in ['PLAN.json','RESULT.json','CASES.json','PAIRS.json']},resources=g.stats(),**x.identity(),**x.BASE))
    print(decision,err,flips['fixed'])
if __name__=='__main__':
    s=x.RUNS/sys.argv[1]
    assert s.name in ('t1111_early','t1110_natural','t1111_early')
    with x.locked():
        try:main(s,x.Guard())
        except Exception:
            x.write(s/'analysis'/f'AUDIT_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc()));raise
