"""Reconstruct endpoints, ordered comparisons, distance gates and summaries from immutable logs on CPU."""
import time,traceback,math,json,gzip,fcntl,statistics
from collections import Counter,defaultdict
import numpy as np
import t1091_r1_exporter as x
R=x.RUNS
O=R/'t1130_turn'
A=O/'analysis'
err=0.
counts=Counter()
def check(a,b):
    global err
    if type(a)==dict:
        assert a.keys()==b.keys(),(a.keys(),b.keys())
        for k in a:check(a[k],b[k])
    elif type(a) in (list,tuple):
        for u,v in zip(a,b,strict=True):check(u,v)
    elif type(a)==float:
        diff=abs(a-b)
        assert diff<=1e-8,(a,b)
        err=max(err,diff)
        counts['real']+=1
    else:
        assert a==b and type(a)==type(b),(a,b)
        counts['exact']+=1
def sign(z):return int(z>1e-10)-int(z< -1e-10)
def alignment(a,b):return {-1:'opposite',0:'tie',1:'same'}[sign(a)*sign(b)]
def orders(vals):
    hist=Counter(vals)
    return {k:hist[k] for k in ('tie','same','opposite')}
def reduce_group(group):
    ends=Counter(v['end'] for v in group)
    z={key:ends[key] for key in 'missing offroad timeout arrival front rear other both'.split()}
    z.update(n=len(group),breach=[sum(row['mm'][j]<50 for row in group) for j in range(2)],
        full=sum(v['full'] for v in group),complete_clean=sum(v['complete_clean'] for v in group),
        median_min_mm=float(statistics.median(min(row['mm']) for row in group)) if group else None)
    return z
def returns(rows):
    out={}
    for k in ('clean','full'):
        subset=[v for v in rows if v[k]!=0]
        z=out[k]={'n':len(subset),'wrong_to_right':0,'right_to_wrong':0}
        for field in ['G','common','tail','tail_proximity','G_minus_tail_proximity']:
            bucket=[0,0,0]
            for v in subset:bucket[1-sign(v[field])*v[k]]+=1
            z[field]=bucket
        for v in subset:
            t=sign(v['G'])*v[k];u=sign(v['G_minus_tail_proximity'])*v[k]
            if (t,u)==(-1,1):z['wrong_to_right']+=1
            if (t,u)==(1,-1):z['right_to_wrong']+=1
    return out
def main(g):
    plan=x.read(A/'PLAN.json')
    files=['PLAN','CASES','PAIRS','MIRRORS','SPEED','RESULT']
    hashes={n:x.sha(A/(n+'.json')) for n in files}
    x.write(A/'AUDIT_START.json',dict(sha=hashes,**x.identity(),**x.BASE))
    reg=x.read(O/'REGISTRATION.json')
    source=x.read(O/'cold/AUTH.json')['pins']
    pre=x.read(x.DOC/'T1130_TURN_AUTH.json')
    for bundle in [plan['pins'],reg['sources'],source,pre['pins']]:
        for k,h in bundle.items():
            g.check();assert x.sha(x.ROOT/k)==h,k
    paths=defaultdict(dict)
    for p in [x.ROOT/k for k in [*source,*pre['pins']] if k.endswith('/ticks.jsonl.gz')]:
        folder=p.parent
        tag,b=folder.name.rsplit('-B',1)
        run=p.parents[3].name
        if run=='t1130_turn':
            arm={0:'N',1:'L',2:'R'}[int(b)]
            assert tag.endswith('_M') or arm=='R'
        else:
            assert b=='0'
            arm={'t1109_fork':'L','t1111_early':'N'}[run]
            tag+='_O'
        assert arm not in paths[tag]
        paths[tag][arm]=folder
    cards=pre['cards']
    assert paths.keys()==cards.keys() and len(cards)==64 and all(set(p)==set('NLR') for p in paths.values())
    h=x.read(R/'t1098_readout/preflight/support_contract.json')
    xy=np.array(h['train_actions']);cap=h['d_max']
    assert xy.shape==(677,2) and cap==.0618029965255788
    snap={};base={};readouts={};deltas={};frames=steps=new_frames=over_fixed=over_free=over_pred=0
    nchecks=0;physics=0;frozen=0
    for tag,folders in sorted(paths.items()):
        res=readouts[tag]={};term={};prefix=[];cmd=[];act=[]
        for arm,p in sorted(folders.items()):
            g.check()
            with gzip.open(p/'ticks.jsonl.gz','rb') as f:seq=[json.loads(t) for t in f]
            with (p/'decisions.jsonl').open() as f:dec=[json.loads(t) for t in f]
            end=seq[-1];m=len(seq);steps+=m;frames+=len(dec)
            if O in p.parents:
                physics+=m;new_frames+=len(dec)
            prefix.append((seq[:100],dec[0],dec[1]['frame'],dec[1]['observation_hash'],dec[1]['query']))
            cmd.append(tuple(seq[100]['entered']));act.append(tuple(seq[100]['ctrl']))
            assert dec[1]['command']['a']==seq[100]['entered']
            for j,tick in enumerate(seq):
                assert j+1==tick['step'] and (not any(tick['flags']) if j<m-1 else any(tick['flags']))
            hit=end['contact']
            if hit:
                people={int(v.split('_')[-1]) for v in hit}
                cause='rear' if people=={1} else 'front' if people=={0} else 'both' if people=={0,1} else 'other'
            else:cause='offroad' if end['flags'][3] else 'arrival' if end['flags'][1] else 'timeout' if end['flags'][2] else 'missing'
            d=[[v['gap'][j] for v in seq] for j in [0,1]]
            first=[next((j for j,v in enumerate(col,1) if v<.05),None) for col in d]
            valid=not hit and not end['flags'][3] and m==1800
            terms=term[arm]=np.asarray([z['terms'] for z in seq[100:]],dtype=float).T
            assert terms.shape==(10,m-100)
            rt=math.fsum(z['reward'] for z in seq[100:])
            assert abs(rt-x.read(p/'DONE.json')['rows'][0]['rtg'])<1e-8
            distances=[]
            for k,v in enumerate(dec):
                delta=xy[:,None,:]-np.array([v['command']['a'],v['query']])
                dist=np.sqrt((delta**2).sum(axis=2).min(axis=0)).tolist()
                distances.append(dist)
                if v['command']['source']=='fixed':over_fixed+=int(dist[0]>cap)
                else:over_free+=int(dist[0]>cap)
                over_pred+=int(dist[1]>cap)
                if k in (4,5):
                    f=v['frame']
                    snap[tag,arm,k]=(f['inner'][-1]['role_ids'],np.array(f['packet']))
            if arm=='N':
                q=seq[99]['qpos']
                yaw=math.atan2(2*(q[3]*q[6]+q[4]*q[5]),1-2*(q[5]**2+q[6]**2))
                base[tag]=[q[0],q[1]-cards[tag]['pose'][1],yaw,*dec[1]['query']]
            res[arm]=dict(steps=m,end=cause,contact=hit,first=first,mm=[min(col)*1000 for col in d],complete_clean=valid,
                    full=valid and first==[None,None],G=rt,terms=[math.fsum(z) for z in terms],support=distances)
        assert prefix[0]==prefix[1]==prefix[2] and len(set(cmd))==len(set(act))==3
        deltas[tag]={}
        for a,b in [('R','L'),('L','N'),('R','N')]:
            m=min(term[a].shape[1],term[b].shape[1])
            c=[];extra=[]
            for u,v in zip(term[a],term[b],strict=True):
                c.append(math.fsum(u[:m]-v[:m]))
                extra.append(math.fsum(u[m:])-math.fsum(v[m:]))
            diff=math.fsum(c+extra)
            assert abs(res[a]['G']-res[b]['G']-diff)<1e-8
            deltas[tag][a+'-'+b]=dict(common_steps=m,extra_steps=term[a].shape[1]-term[b].shape[1],common_terms=c,tail_terms=extra,
               G=diff,common=math.fsum(c),tail=math.fsum(extra),tail_proximity=extra[6],G_minus_tail_proximity=math.fsum(c+extra[:6]+extra[7:]),
               clean=int(bool(res[b]['contact']))-int(bool(res[a]['contact'])),full=int(res[a]['full'])-int(res[b]['full']),mm=min(res[a]['mm'])-min(res[b]['mm']))
    cold=x.read(O/'cold/RESULT.json')
    assert cold['steps']==steps and frames==cold['frames'] and physics==cold['new_steps']
    check(readouts,x.read(A/'CASES.json'));check(deltas,x.read(A/'PAIRS.json'))
    summaries={};sp={};mir={};side_pass=Counter()
    for j,side in enumerate(['O','M']):
        names=sorted(k for k,c in cards.items() if c['mirror']==j)
        assert len(names)==32 and all(k.endswith('_'+side) for k in names)
        by=sp[side]={}
        for slow in names:
            if cards[slow]['speed']:continue
            fast,=[n for n in names if cards[n]['layout']==cards[slow]['layout'] and cards[n]['group']==cards[slow]['group'] and cards[n]['speed']==1]
            u=cards[slow];v=cards[fast]
            assert u['origin']==v['origin'] and u['goal']==v['goal'] and u['pose']==v['pose']
            assert u['velocity'][:1]+u['velocity'][2:]==v['velocity'][:1]+v['velocity'][2:]
            assert 0<u['velocity'][1][1]/v['velocity'][1][1]<1
            pair=by[slow]=dict(fast=fast,G_order=alignment(*(deltas[n]['R-L']['G'] for n in (slow,fast))),
                 sets={},visibility={},y_sign='-' if u['velocity'][1][1]<0 else '+')
            for opt in ['LR','NLR']:
                pair['sets'][opt]=[''.join(a for a in opt if readouts[n][a]['full']) for n in [slow,fast]]
            for k in (4,5):
                for a in ['R','L']:
                    p,q=(snap.get((n,a,k)) for n in (slow,fast))
                    val=None
                    if p and q:
                        diff=float(np.max(np.abs(p[1]-q[1])))
                        val=dict(hits=[sum(b==1 for b in z[0]) for z in (p,q)],different=diff!=0,delta=diff)
                    pair['visibility'][a+str(k)]=val
        summary=summaries[side]=dict(arms={},contrasts={},swaps={},visibility={},G_order=orders(r['G_order'] for r in by.values()))
        for opt in ['LR','NLR']:
            z=summary['swaps'][opt]=dict(swap=0,same=0,neither=0)
            for row in by.values():
                p,q=row['sets'][opt]
                if len(p)*len(q)==1:z['same' if p==q else 'swap']+=1
                if p+q=='':z['neither']+=1
        for key in ('R4','L4','L5','R5'):
            z=summary['visibility'][key]=dict(missing=0,both=0,either=0,different=0,plus_minus_diff=[0,0])
            for row in by.values():
                v=row['visibility'][key]
                if v==None:z['missing']+=1;continue
                z['both']+=int(min(v['hits'])>0);z['either']+=int(max(v['hits'])>0)
                if v['delta']>0:
                    z['different']+=1;z['plus_minus_diff'][int(row['y_sign']=='-')]+=1
        for key in ['R-L','L-N','R-N']:summary['contrasts'][key]=returns([deltas[n][key] for n in names])
        for a in 'NLR':
            z=summary['arms'][a]=reduce_group([readouts[n][a] for n in names])
            z.update(added=[],lost=[],rear_cases={})
            ds=[];rear=defaultdict(list)
            for n in names:
                r=readouts[n][a];ref=readouts[n]['N'];ds+=r['support']
                if r['contact'] and not ref['contact']:z['added'].append(n)
                if ref['full'] and not r['full']:z['lost'].append(n)
                if ref['end']=='rear':
                    for group in ['all',cards[n]['group'],'fast' if cards[n]['speed'] else 'slow']:rear[group].append(r)
            for group in 'all narrow wide slow fast'.split():z['rear_cases'][group]=reduce_group(rear[group])
            z['support']=dict(n=len(ds),outside=[sum(v>cap for v in col) for col in zip(*ds)],max=list(map(max,zip(*ds))))
            z['physical_pass']=all(not z[k] for k in ['offroad','missing','added','lost','both','other','rear']) and all(r['end']!='front' for r in rear['all']) and any(r['full'] for r in rear['all'])
            if z['physical_pass']:side_pass[a]+=1
    check(sp,x.read(A/'SPEED.json'))
    for left in cards:
        if not left.endswith('_O'):continue
        right=left[:-1]+'M'
        reg=[a-f*b for a,b,f in zip(base[left],base[right],[1,-1,-1,1,-1])]
        end=[];ok=[]
        for a,b in [('N','N'),('L','R'),('R','L')]:
            u,v=readouts[left][a],readouts[right][b]
            end.append(u['end']==v['end']);ok.append(u['full']==v['full'])
        mir[left[:-2]]=dict(same_end=end,same_full=ok,registered_delta=reg,
              gap_order=alignment(deltas[left]['R-L']['mm'],deltas[right]['R-L']['mm']),
              complete=sum(readouts[n][a]['complete_clean'] for n in [left,right] for a in 'LR')==4)
    check(mir,x.read(A/'MIRRORS.json'))
    table=list(mir.values())
    cross={key:list(map(sum,zip(*(z[key] for z in table)))) for key in ('same_end','same_full')}
    cross.update(max_abs_delta=[max(map(abs,col)) for col in zip(*(r['registered_delta'] for r in table))],
                 complete=orders(z['gap_order'] for z in table if z['complete']),all=orders(z['gap_order'] for z in table))
    f=x.read(A/'RESULT.json')
    check(summaries,f['sides']);check(cross,f['cross'])
    assert f['plan']==hashes['PLAN'] and f['limit']==cap and f['max_error']<=1e-8
    assert f['support_ok']==(over_fixed+over_free+over_pred==0)
    good=[a for a in 'LR' if side_pass[a]==2]
    assert good==f['physical_pass'] and f['engineering']==('PASS' if good and f['support_ok'] else 'FAIL')
    assert f['actor_gate']=='NO-GO' and f['actor_updates']==f['optimizer_steps']==0
    assert all(x.sha(A/(k+'.json'))==v for k,v in hashes.items())
    x.write(A/'INDEPENDENT.json',dict(status='PASS_RECOMPUTATION',sha=hashes,start=x.sha(A/'AUDIT_START.json'),real=counts['real'],exact=counts['exact'],
          max_error=err,episodes=192,steps=steps,frames=frames,new_frames=new_frames,old_frames=frames-new_frames,
          new_steps=physics,old_steps=steps-physics,distinct_forks=len(readouts),directions=good,engineering=f['engineering'],support_ok=f['support_ok'],
          out_fixed=over_fixed,out_unforced=over_free,out_query=over_pred,cross=cross,arms={s:{a:[v['front'],v['rear'],v['full']] for a,v in z['arms'].items()} for s,z in summaries.items()},
          resources=g.stats(),**x.identity(),**x.BASE))
if __name__=='__main__':
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main(x.Guard())
        except BaseException:
            x.write(O/f'AUDIT_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
