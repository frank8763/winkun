"""Recompute action support, outcome conflicts, and split contrasts from native records."""
import t1091_r1_exporter as x
from pathlib import Path
import statistics,collections,math,itertools,json,gzip,time,traceback
O=x.RUNS/'t1108_support';S=x.RUNS/'t1107_transfer';H=x.RUNS/'t1098_readout'
def main(g):
    reg=x.read(O/'REGISTRATION.json')
    for k,v in reg['inputs'].items():assert x.sha(x.ROOT/k)==v
    r=x.read(O/'RESULT.json')
    records=[json.loads(l) for l in (H/'preflight/manifest.jsonl').open()]
    rows=[q for q in records if q['split']=='TRAIN']
    train=sorted({tuple(q['action_normalized']) for q in rows if q['eligible_regression']})
    ss=statistics.pstdev(q['label']['rtg'] for q in rows if q['decision_index']==5)
    diam=sorted(min(math.dist(a,b) for b in train if a!=b) for a in train)[math.ceil(len(train)*.95)-1]
    assert abs(ss-r['gscale'])<1e-12 and abs(diam-r['d_max'])<1e-12
    commands=x.read(O/'COMMANDS.json');pairs=x.read(O/'PAIRS.json');alias=x.read(O/'ALIASES.json');sp=x.read(O/'SPLITS.json')
    hist=collections.defaultdict(list);verified={};same=[];residual={};skip=[];maxerr=0
    for i,n in enumerate(sorted(x.read(S/'REGISTRATION.json')['cards'])):
        seq={};audit={}
        for b in range(5):
            g.check()
            key=n+'-B'+str(b)
            root=S/'physical'/f'slot{i%16}'/key
            ds=[json.loads(l) for l in (root/'decisions.jsonl').open()]
            for k,d in enumerate(ds):
                ref=commands[key+':'+str(k)]
                a=d['command']['a'];u=d['query']
                dist=min(math.dist(a,v) for v in train)
                query=min(math.dist(u,v) for v in train)
                assert ref['a']==a and ref['query']==u and ref['k']==k and abs(dist-ref['distance'])<1e-12 and abs(query-ref['query_distance'])<1e-12
                for attr in ['all','k'+str(k),d['command']['source']]+([str(tuple(a))] if d['command']['source']=='fixed' else []):
                    hist[attr].append((dist,query))
            if b==0:continue
            with gzip.open(root/'ticks.jsonl.gz','rt') as f:t=list(map(json.loads,f))
            seq[b]=t
            for k in [7,9]:
                if len(t)<=100*k:continue
                d=ds[k];a=d['command']['a'];u=d['query']
                v=t[k*100:];h=v[:300]
                vals=sp[key+':'+str(k)]
                dist=min(math.dist(a,w) for w in train)
                price=sum(z['reward'] for z in v)
                def margin(arr):return min(m for z in arr for m in z['gap'])*1000
                def hit(arr):return bool(arr[-1]['contact'])
                def penalty(arr):
                    if hit(arr):return 15.
                    return max(50-min(50,max(0,margin(arr))),0)**2/250
                anchor=sum((y-z)**2 for y,z in zip(a,u))
                value=price/ss-(anchor+max(0.,dist-diam)**2)/10
                comp=dict(g=price,value=value,short=value-penalty(h),remaining=value-penalty(v),
                    once=price-sum(z['terms'][6] for z in v)+min(z['terms'][6] for z in v),
                    motion=sum(sum(z['terms'][:2]) for z in v))
                assert vals['prior']==(margin(t[:k*100])<50) and vals['start']==x.digest([z['frame']['packet'] for z in ds[k-5:k+1]])
                assert vals['action']==x.digest(a) and vals['short_full']==(len(h)==300) and vals['short_hit']==hit(h) and vals['hit']==hit(v)
                assert abs(margin(h)-vals['short_gap'])<1.e-10 and abs(margin(v)-vals['remaining_gap'])<1.e-10
                audit[b,k]=(comp,dist,hit(v),hit(h),margin(t)>=50 and not hit(v),not hit(h) and margin(h)>=50,d,vals['prior'],len(h)==300)
                for z in comp:maxerr=max(maxerr,abs(comp[z]-vals[z]))
        for a,b,k in [(1,2,7),(1,3,7),(2,3,7),(1,4,9),(1,4,7)]:
            assert seq[a][:k*100]==seq[b][:k*100]
            if (a,k) not in audit:
                assert (b,k) not in audit
                skip.append([n,k,a,b]);continue
            l,m=audit[a,k],audit[b,k]
            assert l[6]['frame']==m[6]['frame'] and l[6]['query']==m[6]['query']
            if l[6]['command']['a']==m[6]['command']['a']:
                assert (a,b,k)==(1,4,7)
                def lab(z):
                    f=seq[z][700:1000]
                    return (len(f),bool(f[-1]['contact']),*[min(p['gap'][j] for p in f) for j in [0,1]])
                obs=[lab(a)!=lab(b),abs(l[0]['g']-m[0]['g'])>1e-10,l[2]!=m[2],l[4]!=m[4]]
                assert obs==[alias[n][z] for z in ['short_conflict','return_conflict','end_diff','safe_diff']]
                same.append(obs);continue
            tkey=f'{n}:{k}:{a}-{b}';q=pairs[tkey]
            for z in l[0]:maxerr=max(maxerr,abs(l[0][z]-m[0][z]-q[z]))
            assert [q[z] for z in ['hit_diff','short_hit_diff','safe_diff','short_safe_diff','prior','full_both','both_inside']]==[
              m[2]-l[2],m[3]-l[3],l[4]-m[4],l[5]-m[5],l[7],l[8] and m[8],max(l[1],m[1])<=diam]
            verified[tkey]=q
            if q['residual']:
                assert not m[2] and l[2] and (a,b,k)==(1,2,7)
                costs=[]
                for idx in [a,b]:
                    v=seq[idx][400:]
                    costs.append([sum(z['terms'][j] for z in v) if j!=6 else min(z['terms'][6] for z in v) for j in range(10)])
                delta=[y-z for y,z in zip(*costs)]
                assert sum(delta)>1e-10
                residual[tkey]=dict(once=sum(delta),terms=delta,without_distance_and_step=sum(delta)-sum(delta[2:4]))
    assert maxerr<1e-8 and skip==r['skips'] and len(verified)==len(pairs) and len(hist['all'])==len(commands)
    assert [sum(col) for col in zip(*same)]==[r['alias'][k] for k in ['short_conflict','return_conflict','end_diff','safe_diff']]
    for key,items in hist.items():
        u=r['support'][key]
        assert [len(items),sum(a>diam for a,b in items),sum(b>diam for a,b in items)]==[u['n'],u['outside'],u['query_outside']]
    for tag,u in r['comparisons'].items():
        rows=[a for n,a in verified.items() if n.endswith(tag)]
        assert [len(rows),sum(a['prior'] for a in rows),sum(a['both_inside'] for a in rows)]==[u['n'],u['prior'],u['inside']]
        for label,idx in [('collision','hit_diff'),('clearance','safe_diff')]:
            ev=[a for a in rows if a[idx]!=0];v=u[label]
            assert [len(ev),sum(a['prior'] for a in ev),sum(a['short_'+idx]!=0 for a in ev)]==[v['n'],v['prior'],v['short_distinct']]
            for key in ['g','value','short','remaining','once']:
                signs=collections.Counter((a[key]*a[idx]>1e-10)-(a[key]*a[idx]< -1e-10) for a in ev)
                assert [signs[i] for i in [1,0,-1]]==v[key]
    assert len(residual)==sum(1 for p in x.read(S/'analysis/PAIRS.json').values() if p['survive']*p['once']< -1e-10)
    x.write(O/'INDEPENDENT.json',dict(status='PASS_RECOMPUTATION',commands=len(commands),unique_train_actions=len(train),scale=ss,d_max=diam,
      aliases=len(same),skipped=len(skip),verified_pairs=len(verified),residual_401=residual,mean_terms=[statistics.mean(a) for a in zip(*(r['terms'] for r in residual.values()))],
      max_error=maxerr,source=x.sha(Path(__file__).resolve()),resources=g.stats(),**x.identity(),**x.BASE))
    print(len(verified),len(same),maxerr)
if __name__=='__main__':
    with x.locked():
        try:main(x.Guard())
        except Exception:
            x.write(O/f'AUDIT_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc()));raise
