"""Scalar verification from original logs. Does not call simulators, policy or the primary scorer."""
from pathlib import Path
import gzip,math,json,statistics,time,traceback
import t1091_r1_exporter as x
S=x.RUNS/'t1111_early'; O=x.RUNS/'t1124_two'; A=O/'analysis'
def sign(v):
    return 0 if abs(v)<=1e-10 else 1 if v>0 else -1

def verify(g):
    plan=x.read(A/'PLAN.json')
    for path,sha in plan['inputs'].items():assert x.sha(x.ROOT/path)==sha
    case=x.read(A/'CASES.json'); pair=x.read(A/'PAIRS.json'); summary=x.read(A/'RESULT.json')
    cards=x.read(S/'REGISTRATION.json')['cards']
    assert cards==x.read(O/'REGISTRATION.json')['cards'] and len(cards)==32
    limit=.0618029965255788
    ref=x.read(x.RUNS/'t1098_readout/preflight/support_contract.json')
    assert ref['d_max']==limit and len(ref['train_actions'])==677
    refs=ref['train_actions']
    outcome={};errors=[];costs={};starts={};support={};source_rows=0;new_ticks=0
    def check(u,v,eps=1e-8):
        diff=abs(u-v)
        assert diff<=eps,(u,v,diff)
        errors.append(diff)
    for i,(name,card) in enumerate(sorted(cards.items())):
        assert card['split']=='TRAIN' and card['limit']==1800
        out=outcome[name]={}
        ledgers={};cmd={}
        for arm,src,b in [('R',O,1),('H',O,0),('B4',S,4),('B0',S,0)]:
            g.check()
            root=src/'physical'/('slot%d'%(i%16))/(name+'-B%d'%b)
            with gzip.open(root/'ticks.jsonl.gz','rb') as f: t=[json.loads(line) for line in f]
            steps=len(t);source_rows+=steps
            if src==O:new_ticks+=steps
            with (root/'decisions.jsonl').open() as f: ds=[json.loads(line) for line in f]
            z=case[name][arm]; assert z['steps']==steps and len(ds)==len(z['support'])
            ledgers[arm]=t;cmd[arm]=ds
            assert all(row['step']==j and abs(row['time']-j/500)<1e-9 for j,row in enumerate(t,1))
            assert all(row['status']=='running' and not row['contact'] for row in t[:-1])
            assert t[-1]['status']==z['status'] and t[-1]['status'] in ('collision','arrival','timeout','offroad')
            hit=t[-1]['contact']
            assert len(hit)<=1
            who=int(hit[0].rsplit('_',1)[1]) if hit else None
            assert who==z['hit'] and (who is not None)==(t[-1]['status']=='collision')
            if who is not None:
                xx,yy,_,w,u,v,h=t[-2]['qpos'][:7]
                px,py=[r+steps*s/500 for r,s in zip(card['origin'][who],card['velocity'][who])]
                forward=(px-xx)*(w*w+u*u-v*v-h*h)+(py-yy)*2*(u*v+w*h)
                check(forward,z['hit_x'])
                assert (forward>0)==(who==0)
            crossing=round(500*(card['origin'][1][1]-card['origin'][0][1])/(card['velocity'][0][1]-card['velocity'][1][1]))
            assert crossing==z['meeting_step'] and z['aligned']==(steps>=crossing) and z['observed_to_tail']==(steps>=crossing+300)
            mins=[];first=[]
            for j in (0,1):
                values=[0. if j==who and k==steps else r['surface'][j] for k,r in enumerate(t,1)]
                assert values==[r['gap'][j] for r in t]
                mins.append(min(values)*1000)
                first.append(next((p for p,a in enumerate(values,1) if a<.05),None))
            assert mins==z['mins'] and first==z['first']
            safe=min(mins)>=50 and not hit and steps==1800 and t[-1]['status']=='timeout'
            assert z['full50']==safe
            assert z['short_safe']==(steps>=700 and all(min(s['gap'])>=.05 and not s['contact'] for s in t[400:700]))
            out[arm]=dict(safe=safe,hit=who,steps=steps,first=first,mins=mins,crossing=crossing,status=t[-1]['status'])
            for k,d in enumerate(ds):
                g.check()
                assert d['k']==k and d['command']['a']==t[100*k]['entered']
                if k==4 and arm!='B0' or k==5 and src==O or k==6 and arm=='R':
                    exp=(.16,.07) if k==6 else (.76,-.90)
                    assert d['command']['source']=='fixed' and math.dist(exp,d['command']['a'])<1e-7
                else:assert d['command']==dict(a=d['query'],source='frozen')
                dist=[min(math.dist(val,r) for r in refs) for val in (d['command']['a'],d['query'])]
                for observed,saved in zip(dist,z['support'][k]):check(observed,saved,1e-12)
                support.setdefault(arm,[]).append(dist)
            check(math.fsum(r['reward'] for r in t[400:]),z['G401'])
            if steps>600:check(math.fsum(r['reward'] for r in t[600:]),z['G601'])
            else:assert z['G601'] is None
            for j in range(10):check(math.fsum(r['terms'][j] for r in t[400:]),z['components'][j])
        assert set(pair[name])=={'H-B0','H-B4','R-B0','R-B4','R-H'}
        for label,row in pair[name].items():
            a,b=label.split('-')
            s,t=ledgers[a],ledgers[b];end=min(len(s),len(t))
            k0={'B0':4,'B4':5,'H':6}[b]
            assert s[:100*k0]==t[:100*k0] and cmd[a][:k0]==cmd[b][:k0]
            if end>k0*100:
                assert cmd[a][k0]['frame']==cmd[b][k0]['frame'] and cmd[a][k0]['query']==cmd[b][k0]['query']
            start=next((j for j in range(end) if s[j]['entered']!=t[j]['entered']),None)
            assert row['first_step']==(start+1 if start!=None else None)
            assert row['first_k']==(start//100 if start!=None else None)
            assert row['fork_reached']==(end>k0*100)
            assert row['tail_steps']==len(s)-len(t) and row['common_steps']==end-400
            starts.setdefault(label,[]).append((row['fork_reached'],start,k0))
            val={}
            for key,fn in [('reward',lambda r:r['reward']),('proximity',lambda r:r['terms'][6])]:
                val[key]=math.fsum(fn(l)-fn(r) for l,r in zip(s[400:end],t[400:end]))
                val['tail_'+key]=math.fsum(map(fn,s[end:]))-math.fsum(map(fn,t[end:]))
            raw=val['reward']+val['tail_reward']
            if b=='H' and end>600:
                check(row['G601'],math.fsum(z['reward'] for z in s[600:])-math.fsum(z['reward'] for z in t[600:]))
            else:assert row['G601'] is None
            quantities=dict(G=raw,common=val['reward'],tail=val['tail_reward'],common_proximity=val['proximity'],
                    tail_proximity=val['tail_proximity'],without_tail_proximity=raw-val['tail_proximity'])
            for key,v in quantities.items():check(row[key],v)
            for what,diff in [('safe',int(out[a]['safe'])-int(out[b]['safe'])),('unhit',int(out[b]['hit']!=None)-int(out[a]['hit']!=None))]:
                assert row[what]==diff
                bucket=costs.setdefault(label,{}).setdefault(what,{k:[0,0,0] for k in quantities if k!='common_proximity'})
                if diff:
                    for key in bucket:bucket[key][1-sign(quantities[key]*diff)]+=1
    for label,items in costs.items():
        z=summary['returns'][label]
        for kind,v in items.items():
            assert z[kind]==dict(n=sum(v['G']),**v)
        assert z['on_time']==sum(j==k*100 for _,j,k in starts[label]) and z['not_distinct']==sum(j is None for _,j,k in starts[label])
        assert z['reached']==sum(r for r,_,_ in starts[label])
    for arm,rows in support.items():
        st=summary['support'][arm]
        assert st['n']==len(rows) and st['outside']==[sum(d>limit for d in c) for c in zip(*rows)]
        for a,b in zip(st['max_dist'],map(max,zip(*rows))):check(a,b,1e-12)
    rear={n for n,v in outcome.items() if v['B0']['hit']==1}
    assert len(rear)==14
    def validate(stat,ns,arm):
        rs=[outcome[n][arm] for n in ns]
        assert stat['n']==len(ns)
        for item,j in [('front',0),('rear',1)]:assert stat[item]==sum(r['hit']==j for r in rs)
        for item in ('timeout','arrival','offroad'):assert stat[item]==sum(r['status']==item for r in rs)
        assert stat['missing']==0 and stat['truncated_by_contact']==sum(r['hit']!=None and r['steps']<1800 for r in rs)
        assert stat['full50']==sum(r['safe'] for r in rs)
        for key,delta in [('aligned',0),('tail',300)]:assert stat[key]==sum(r['steps']>=r['crossing']+delta for r in rs)
        for j in (0,1):
            ts=[r['first'][j]*2 for r in rs if r['first'][j]]
            assert len(ts)==stat['breach'][j]
            assert stat['median_first_ms'][j]==(statistics.median(ts) if ts else None)
            assert stat['median_min_mm'][j]==statistics.median(r['mins'][j] for r in rs)
            assert stat[['front_first','rear_first'][j]]==sum((r['first'][j] or 9999)<(r['first'][1-j] or 9999) for r in rs)
        assert stat['both_breach']==sum(None not in r['first'] for r in rs)
    passed=[]
    for a in support:
        z=summary['arms'][a]
        validate(z,cards,a)
        for key in ['all','narrow','wide','fast','slow']:
            ns=[n for n in rear if key in ('all',cards[n]['group'],('slow','fast')[cards[n]['speed']])]
            validate(z['original_rear'][key],ns,a)
        ok={n for n,r in outcome.items() if r[a]['safe']}
        hits={n for n,r in outcome.items() if r[a]['hit']!=None}
        for ref in ('B0','B4'):
            orig={n for n,r in outcome.items() if r[ref]['safe']}
            unob={n for n,r in outcome.items() if r[ref]['hit']==None}
            assert z[ref]==dict(retained=len(ok&orig),lost=sorted(orig-ok),new_contact=sorted(hits&unob))
        good=a in ('H','R') and bool(ok&rear) and not hits&rear and all(v[a]['hit']!=1 and v[a]['status']!='offroad' for v in outcome.values()) and not z['B0']['lost'] and not z['B0']['new_contact']
        assert z['passed']==good
        if good:passed.append(a)
    for tag,subset in [('all',{'H','R','B0','B4'}),('new',{'H','R'})]:
        ns={n.rsplit('-',1)[0] for n in cards}
        assert len(ns)==16
        both=summary['swaps'][tag]
        counts=[0]*3
        for p in ns:
            l,r=[{a for a in subset if outcome[p+'-V'+str(i)][a]['safe']} for i in range(2)]
            assert [l,r]==list(map(set,both['sets'][p]))
            counts[0]+=len(l)==len(r)==1 and l!=r
            counts[1]+=len(l)==len(r)==1 and l==r
            counts[2]+=not l and not r
        assert counts==[both[k] for k in ('unique_swap','unique_same','neither')]
    directions=[sign(pair[p+'-V0']['R-H']['G'])*sign(pair[p+'-V1']['R-H']['G']) for p in ns]
    assert summary['G_reversals_R_H']==directions.count(-1) and summary['G_ties_R_H']==directions.count(0)
    exceed=sum(any(a>limit for a in ds) for values in support.values() for ds in values)
    assert exceed==len(summary['outside'])
    decision='PASS' if passed and not exceed else 'FAIL'
    assert summary['engineering']==decision
    assert new_ticks==summary['new_physics']==x.read(O/'physical/END.json')['steps']<=115200
    x.write(A/'INDEPENDENT.json',dict(status='PASS_RECOMPUTATION',engineering=decision,independent_passing_sequences=passed,
        total_steps=source_rows,new_steps=new_ticks,matched_returns=160,episodes=128,decisions=sum(map(len,support.values())),over=exceed,
        numerical_checks=len(errors),max_error=max(errors),sha={p:x.sha(A/p) for p in ('RESULT.json','CASES.json','PAIRS.json')},
        actor_gate='NO-GO',resource=g.stats(),**x.identity(),**x.BASE))
if __name__=='__main__':
    with x.locked():
        try:verify(x.Guard())
        except BaseException:
            x.write(O/f'AUDIT_ERROR_{time.time_ns()}.json',dict(error=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
