"""Continue only aggregation after failed side check. No tick parser or model calls."""
import time,traceback,math,json,fcntl,statistics,sys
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
F=O/'AUDIT_FAIL_1797597758312152399.json'
S=A/'AUDIT_START.json'
REG=A/'CONTINUATION_PLAN.json'
def verify(g):
    assert not (A/'INDEPENDENT.json').exists()
    saved=x.read(S)
    fail=x.read(F)
    assert saved['pid']==fail['pid'] and saved['ticks']==fail['ticks'] and saved['wall_ns']<fail['wall_ns']
    assert 'line 146, in main' in fail['trace'] and 'AssertionError' in fail['trace']
    src=x.HERE/'t1130_independent.py'
    assert x.sha(src)=='419102e0b6899b7013c60d63bfcfc7ad1a2032f9b7ff1d158067376355c055cd'
    assert x.sha(A/'PLAN.json')==saved['sha']['PLAN']
    inputs=[src,x.HERE/'t1130_continue.py',x.DOC/'T1130_TURN_CONTINUATION.md',S,F,R/'t1109_fork/REGISTRATION.json',O/'REGISTRATION.json',O/'cold/RESULT.json']
    for k,h in saved['sha'].items():
        p=A/(k+'.json');assert x.sha(p)==h;inputs.append(p)
    for group in [x.read(A/'PLAN.json')['pins'],x.read(O/'REGISTRATION.json')['sources'],x.read(O/'cold/AUTH.json')['pins']]:
        for k,h in group.items():
            g.check();assert x.sha(x.ROOT/k)==h
    return {str(p.relative_to(x.ROOT)):x.sha(p) for p in inputs}
def main(g):
    assert x.read(REG)['pins']==verify(g)
    x.write(A/'CONTINUATION_START.json',dict(plan_sha=x.sha(REG),**x.identity(),**x.BASE))
    hashes=x.read(S)['sha']
    reg=x.read(O/'REGISTRATION.json')
    cards=reg['cards'];old=x.read(R/'t1109_fork/REGISTRATION.json')['cards']
    readouts=x.read(A/'CASES.json');deltas=x.read(A/'PAIRS.json')
    primary=[k for k,c in cards.items() if c==old[k[:-2]]]
    assert len(primary)==32 and all(k.endswith('_O') for k in primary)
    reflected=sorted(set(cards)-set(primary))
    assert len(reflected)==32 and all(k.endswith('_M') for k in reflected)
    for group in [primary,reflected]:
        assert Counter(cards[n]['mirror'] for n in group)=={0:16,1:16}
        for tag in group:
            u=cards[tag];v=old[tag[:-2]]
            assert u['mirror']==int(u['velocity'][1][1]<0)
            if tag in primary:continue
            assert u['mirror']==1-v['mirror']
            assert all(u[k]==v[k] for k in v if k not in ['origin','velocity','mirror','goal'])
            for (a,b),(c,d) in zip(u['origin']+[u['goal']],v['origin']+[v['goal']],strict=True):
                assert a==c and abs(b+d-2*v['pose'][1])<1e-12
            assert all(a==c and b==-d for (a,b),(c,d) in zip(u['velocity'],v['velocity'],strict=True))
    cap=.0618029965255788
    frames=steps=physics=new_frames=over_fixed=over_free=over_pred=used=0
    base={};snap={}
    for tag,tbl in readouts.items():
        for arm,row in tbl.items():
            g.check()
            steps+=row['steps'];frames+=len(row['support'])
            for j,(command,query) in enumerate(row['support']):
                if arm!='N' and 0<j<6:over_fixed+=int(command>cap)
                else:over_free+=int(command>cap)
                over_pred+=int(query>cap)
            if tag in primary and arm!='R':
                root=R/('t1111_early' if arm=='N' else 't1109_fork')
                name=tag[:-2]+'-B0'
            else:
                root=O;name=tag+'-B'+str('NLR'.index(arm))
                physics+=row['steps'];new_frames+=len(row['support'])
            p,=(root/'physical').glob('slot*/'+name+'/decisions.jsonl')
            idx=str(p.relative_to(x.ROOT))
            pins=reg['sources'] if root!=O else x.read(O/'cold/AUTH.json')['pins']
            assert pins[idx]==x.sha(p)
            targets=(1,) if arm=='N' else (4,5)
            with p.open() as file:
                for k,line in enumerate(file):
                    if k in targets:
                        v=json.loads(line);f=v['frame'];used+=1
                        assert v['k']==k and f['step']==k*100
                        if k==1:
                            q=f['qpos'];yaw=math.atan2(2*(q[3]*q[6]+q[4]*q[5]),1-2*(q[5]**2+q[6]**2))
                            base[tag]=[q[0],q[1]-cards[tag]['pose'][1],yaw,*v['query']]
                        else:snap[tag,arm,k]=(f['inner'][-1]['role_ids'],np.array(f['packet']))
                    if k==max(targets):break
    assert used<=320 and len(base)==64
    cold=x.read(O/'cold/RESULT.json')
    assert cold['steps']==steps and frames==cold['frames'] and physics==cold['new_steps']
    summaries={};sp={};mir={};side_pass=Counter()
    for j,side in enumerate(['O','M']):
        names=sorted([primary,reflected][j])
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
    diag={}
    for side,ns in [('O',primary),('M',reflected)]:
        totals=diag[side]={}
        rear=[n for n in ns if readouts[n]['N']['end']=='rear']
        for group in ['narrow','wide']:
            subgroup=[n for n in rear if cards[n]['group']==group]
            totals[group]=dict(n=len(subgroup),no_full_turn=sum(not any(readouts[n][a]['full'] for a in 'LR') for n in subgroup),
                 both_turn_front=sum(all(readouts[n][a]['end']=='front' for a in 'LR') for n in subgroup))
        totals['breach_median_ms']={a:[statistics.median(2*readouts[n][a]['first'][j] for n in ns if readouts[n][a]['first'][j]!=None) for j in range(2)] for a in 'NLR'}
        totals['equal_clean']={}
        for key in ('R-L','L-N','R-N'):
            equal=[n for n in ns if deltas[n][key]['full'] and all(readouts[n][a]['complete_clean'] for a in (key[0],key[2]))]
            totals['equal_clean'][key]=dict(n=len(equal),wrong=sorted(n for n in equal if deltas[n][key]['G']*deltas[n][key]['full']< -1e-10))
    assert x.read(REG)['pins']==verify(g)
    x.write(A/'INDEPENDENT.json',dict(status='PASS_CONTINUED_AGGREGATION',first_audit='FAILED_GROUP_ASSERTION',case_pair_upper_error=1e-8,aggregation_max_error=err,decision_targets=used,continuation_plan=x.sha(REG),continuation_start=x.sha(A/'CONTINUATION_START.json'),diagnostic=diag,sha=hashes,start=x.sha(A/'AUDIT_START.json'),real=counts['real'],exact=counts['exact'],
          episodes=192,steps=steps,frames=frames,new_frames=new_frames,old_frames=frames-new_frames,
          new_steps=physics,old_steps=steps-physics,distinct_forks=len(readouts),directions=good,engineering=f['engineering'],support_ok=f['support_ok'],
          out_fixed=over_fixed,out_unforced=over_free,out_query=over_pred,cross=cross,arms={s:{a:[v['front'],v['rear'],v['full']] for a,v in z['arms'].items()} for s,z in summaries.items()},
          resources=g.stats(),**x.identity(),**x.BASE))
if __name__=='__main__':
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            g=x.Guard()
            if sys.argv[1]=='register':
                x.write(REG,dict(pins=verify(g),seconds=210,decision_targets=320,trajectory_replays=0,physics=0,resources=g.stats(),**x.identity(),**x.BASE))
            else:
                assert sys.argv[1]=='finish'
                main(g)
        except BaseException:
            x.write(O/f'CONTINUE_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
