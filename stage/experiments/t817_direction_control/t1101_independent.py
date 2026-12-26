"""Cold reconstruction of predicted contrasts, real rewards, paired outcomes and timing.
No producer features, predictions, scoring or fitting routines are called.
"""
import numpy as np,json,math,gzip,itertools,statistics,sys,time,collections,traceback
from pathlib import Path
from t1098_independent import value,gap
import t1091_r1_exporter as x
Q=x.RUNS/'t1099_value_r2'
S=x.RUNS/'t1100_timing'
O=x.RUNS/'t1101_contrast'
PREV=x.RUNS/'t1098_readout'
read=x.read
def verify(d,g):
    for name,h in d.items():
        g.check()
        assert x.sha(x.ROOT/name)==h,name
def sign(x):
    return 0 if abs(x)<=1e-10 else 1 if x>0 else -1
def check(a,b,tol=2e-9):
    assert np.allclose(a,b,rtol=0,atol=tol),(a,b)
def term(stream):
    v=np.array([z['terms'] for z in stream])
    return np.array([math.fsum(col) for col in v.T])
def rebuild(r,m):
    add,base=value(r,m['base'])
    d,s=r['action_normalized'];f=r['feature']
    u=((1+d)/2)**2
    b=[u,s,s**2,u*s,u*s**2,d,(d*s)**2]
    z=b+[s**3,s**4,d*s,d*d,d*s**3]
    for center in itertools.product([.12,.34,.55,.72],[-.9,-.55,-.25,0,.25,.55,.9]):
        z.append(math.exp(-(((center[0]-d)/.155)**2+((center[1]-s)/.23)**2)/2))
    h=.8
    for h100 in range(20,81):
        if min(gap(r,h100/100,k) for k in (4,10))<0:
            h=h100/100
            break
    trim=lambda v:min(.5,max(-.5,v))
    ctx=[1,(h-.8)*3,7*(h-.8)**2,f[8]/4,trim(4*(f[13]-.235)),trim(4*f[17]),trim(60*(f[18]-.064))]
    vec=[l*a for l in ctx for a in z]
    eff=(np.array(vec)-m['center'])@m['beta']
    A=[1]+[f[j] for j in [8,4,10,7,13,17,18]]+b+[f[8]*j for j in b]
    raw=[gap(r,.8,k) for k in (4,10)]
    risk=lambda u:1/(1+math.exp(min(60,max(-60,5*min(u)))))
    dp=risk(np.add(raw,np.dot(m['corr'],A)))-risk(raw)
    return dict(additive=add,state=base,direct=base+eff[0],split=base+sum(eff[1:])-12*dp)
def old(g):
    verify(read(Q/'REGISTRATION.json')['inputs'],g)
    verify(read(Q/'FROZEN.json')['models'],g)
    rows=[json.loads(l) for l in (PREV/'preflight/manifest.jsonl').open()]
    ix={r['episode_id']:r for r in rows if r['decision_index']==5}
    folds=sorted(set(r['layout_family_id'] for r in ix.values() if r['split']=='TRAIN'))
    data={}; raw={}; maxerr=0.
    for j in range(5):
        m=read(Q/f'model{j}.json')
        assert m['families']==[f for f in folds if j==4 or f not in folds[j::4]]
        for row in read(Q/('dev.json' if j==4 else f'oof{j}.json')):
            g.check()
            key=row['id'];r=ix[key]
            assert key not in data and r['layout_family_id'] not in m['families']
            assert r['split']==('DEVELOPMENT' if j==4 else 'TRAIN')
            p=next(k for k in r['source'] if k.endswith('.gz'))
            assert x.sha(x.ROOT/p)==r['source'][p]
            with gzip.open(x.ROOT/p,'rt') as stream:
                t=[json.loads(line) for line in itertools.islice(stream,500,None)]
            assert t[0]['step']==501 and t[-1]['status']==row['end']
            sums=term(t);check(sums,row['components'])
            check(sums.sum(),row['truth'])
            q=rebuild(r,m)
            for n,z in q.items():
                maxerr=max(maxerr,abs(z-row['pred'][n]))
                check(z,row['pred'][n])
            raw[key]=np.array([v['terms'] for v in t])
            data[key]=dict(pred=q,truth=float(sums.sum()),end=row['end'],components=sums,action=r['action_normalized'])
    result={}
    for split in ['TRAIN','DEVELOPMENT']:
        fams=sorted(set(ix[k]['layout_family_id'] for k in data if ix[k]['split']==split))
        names=sorted(set(ix[k]['start_id'] for k in data if ix[k]['split']==split))
        assert len(names)==(72 if split=='TRAIN' else 27)
        rec=collections.Counter(); flips=[]; errs=collections.defaultdict(list)
        for name in names:
            keys=[f'{name}-B{i}' for i in range(9)]
            for key in keys:
                for m,v in data[key]['pred'].items():errs[m].append(v-data[key]['truth'])
            for a,b in itertools.combinations(keys,2):
                r,s=data[a],data[b];t=r['truth']-s['truth']
                u='mixed' if r['end']!=s['end'] else 'same_end'
                delta=r['components']-s['components']
                rec['pairs']+=1;rec[u]+=1;rec['tie']+=int(not sign(t))
                rec[u+'_remove_collision_flip']+=int(sign(t)*sign(t-delta[5])<0)
                for m in ('direct','split','additive'):
                    p=r['pred'][m]-s['pred'][m]
                    yes=int(sign(t)*sign(p)>0)
                    rec[m]+=yes;rec[u+'_'+m]+=yes;rec[m+'_ties']+=int(not sign(p))
        for f in fams:
            for a,b in itertools.combinations(range(1,5),2):
                keys=[(f+'-V%d-B%d'%(v,a),f+'-V%d-B%d'%(v,b)) for v in (0,1)]
                assert all(data[u]['action']==data[v]['action'] for u,v in zip(*keys))
                d=[data[u]['truth']-data[v]['truth'] for u,v in keys]
                kind={-1:'flip',0:'paired_tie',1:'same'}[sign(d[0])*sign(d[1])]
                rec[kind]+=1
                ps={}
                for m in ('additive','direct','split'):
                    ps[m]=[data[u]['pred'][m]-data[v]['pred'][m] for u,v in keys]
                    rec[kind+'_'+m]+=int(all(sign(t)*sign(p)>0 for t,p in zip(d,ps[m])))
                decomp=[]
                for u,v in keys:
                    n=min(len(raw[u]),len(raw[v]))
                    prefix=(raw[u][:n]-raw[v][:n]).sum(0)
                    tail=raw[u][n:].sum(0)-raw[v][n:].sum(0)
                    check(prefix+tail,data[u]['components']-data[v]['components'])
                    decomp.append(dict(common_steps=n,shared_horizon=prefix.tolist(),extra_tail=tail.tolist(),total=(prefix+tail).tolist()))
                if kind=='flip':
                    flips.append(dict(family=f,branches=[a,b],truth=d,pred=ps,by_speed=decomp))
        result[split]=dict(counts=dict(rec),rmse={k:float(np.sqrt(np.mean(np.square(v)))) for k,v in errs.items()},flips=flips)
    assert len(data)==891 and result['DEVELOPMENT']['counts']['additive']==841
    return dict(results=result,max_prediction_error=maxerr,rows=len(data))
def scan(history):
    tracks=[[],[]]
    for j,f in enumerate(history):
        rays=f['packet'][:48]
        angles=np.linspace(-3*math.pi/4,3*math.pi/4,48,dtype=np.float32)
        for side in (-1,1):
            hits=[(6*r*math.cos(a),6*r*math.sin(a)) for r,a in zip(rays,angles) if 0<r<.25 and a*side>0]
            if len(hits)<2:continue
            a,b=hits[0],hits[-1]
            w=math.dist(a,b)
            if w<=.000001 or w>.44001:continue
            mid=np.mean([a,b],axis=0)
            e=np.array([a[1]-b[1],b[0]-a[0]])/w
            center=mid+e*math.copysign(math.sqrt(max(0,.0484-w*w/4)),e@mid)
            px=center[0]+.48
            tracks[int(px<.15)].append([(j-len(history)+1)/5,px,abs(center[1]),side])
    feat=[]
    for track in tracks:
        if len(track)<2:feat.extend([0,.8,0,.21,0,0]);continue
        tr=np.asarray(track)
        v,c=np.linalg.lstsq(np.c_[tr[:,0],np.ones(len(tr))],tr[:,1:3],rcond=None)[0]
        feat.extend([*c,v[0],-v[1],tr[-1,-1],len(track)/len(history)])
    r=history[-1]['packet']
    return [feat[k+1]-h*feat[k+3]-.525 for h in (.6,.8) for k in (0,6)]+feat+r[48:50]+r[53:56]+r[112:119]
def fresh(g):
    verify(read(O/'REGISTRATION.json')['inputs'],g)
    verify(read(S/'cold/AUTH.json')['pins'],g)
    cards=read(S/'REGISTRATION.json')['cards']
    z=read(O/'RESULT.json')
    cases=read(O/'CASES.json')
    model=read(Q/'model4.json')
    byid={}; pe=fe=0.; predcount=0
    names=sorted(cards); n=len(names)
    assert n==48 and len(cases)==720
    for name in names[::2]:
        a,b=cards[name],cards[name[:-1]+'1']
        assert name.endswith('V0') and x.partition(a['layout'])=='DEVELOPMENT'
        assert {k:v for k,v in a.items() if k not in ('speed','velocity')}=={k:v for k,v in b.items() if k not in ('speed','velocity')}
        assert all(i==j for idx,(i,j) in enumerate(zip(a['velocity'],b['velocity'])) if idx!=1)
        assert a['velocity'][1][0]==b['velocity'][1][0]==0 and abs(a['velocity'][1][1])<abs(b['velocity'][1][1])
    for ep in sorted((S/'physical').glob('slot*/T1100*-B*')):
        g.check()
        name,arm=ep.name.rsplit('-B',1)
        card=cards[name];b=int(arm)
        rec=cases[ep.name]
        start=500 if b in [5,6,7,8,12,13,14] else 400
        with gzip.open(ep/'ticks.jsonl.gz','rt') as stream:t=list(map(json.loads,stream))
        assert len(t)==rec['steps'] and rec['start']==start
        ds=[json.loads(l) for l in (ep/'decisions.jsonl').read_text().splitlines()]
        seq=ds[:start//100+1]
        assert seq[-1]['command']['a']==rec['action'] and seq[-1]['frame']['step']==start
        assert rec['rear_rays']==[d['frame']['role_ids'].count(1) for d in seq]
        hit=bool(t[-1]['flags'][0])
        cause='front' if 'real_circle_obs_0' in t[-1]['contact'] else 'rear' if 'real_circle_obs_1' in t[-1]['contact'] else 'timeout'
        assert cause==rec['outcome'] and (hit or (len(t)==1800 and t[-1]['flags'][2]))
        vals=np.array([s['gap'] for s in t])
        mg=np.min(vals,axis=0)
        check(mg*1000,rec['min_mm'])
        assert rec['at_min']==(np.argmin(vals,axis=0)+1).tolist()
        final=vals[-1]; check(final*1000,rec['end_mm'])
        # Displacement of each walker past the far lateral edge in world coordinates.
        passed=[]
        for j in (0,1):
            step=card['velocity'][j][1]
            yr=card['origin'][j][1]+step*(len(t)/500)-t[-1]['qpos'][1]
            passed.append(yr*np.sign(step)>.305 and final[j]>max(0.,vals[-51,j]))
        safe=bool(not hit and min(mg)>=.05)
        clear=bool(not hit and all(passed))
        assert safe==rec['safe'] and rec['clear']==clear
        parts=term(t[400:]); G=math.fsum(s['reward'] for s in t[400:])
        short=math.fsum(s['reward'] for s in t[start:start+400])
        check(parts,rec['components']);check([G,short],[rec['full_return'],rec['short']])
        assert rec['short_end']==(cause if len(t)<=start+400 else 'running')
        byid[name,b]=dict(G=G,short=short,gaps=mg,steps=len(t),end=cause,safe=safe,clear=clear,parts=parts,action=rec['action'],rays=rec['rear_rays'])
        if 1<=b<=8:
            feature=scan([d['frame'] for d in seq])
            fe=max(fe,float(max(abs(np.subtract(rec['feature'],feature)))))
            check(feature,rec['feature'])
            pq=rebuild(dict(feature=feature,action_normalized=rec['action']),model)
            for m,v in pq.items():
                pe=max(pe,abs(v-rec['pred'][m]));check(v,rec['pred'][m],1e-7)
            predcount+=1;byid[name,b]['pred']=pq
    assert len(byid)==720 and predcount==384
    def armcomp(ids,a,b,ref):
        count=collections.Counter()
        for name in ids:
            u,v=byid[name,a],byid[name,b]
            count['n']+=1;count[v['end']]+=1
            count['safe']+=v['safe'];count['clear']+=v['clear']
            count['past900']+=int(v['steps']>900 and v['end']!='timeout')
            count['plus50']+=int(v['safe'] and not u['safe'])
            count['minus50']+=int(u['safe'] and not v['safe'])
            if u['end']=='rear':
                count[dict(rear='still_rear',front='transfer',timeout='gain')[v['end']]]+=1
                count['gain50']+=v['safe']
            if u['end']=='timeout' and v['end']!='timeout':
                count['new']+=1;count['new_'+v['end']]+=1
        assert count==collections.Counter(ref),(count,ref)
    for b in range(15):
        armcomp(names,0,b,z['by_arm'][b])
        for group in ['buffer','rear','conflict']:
            armcomp([l for l in names if cards[l]['group']==group],0,b,z['groups'][group][b])
    for k in ['timing','duration']:
        for pair,ref in z[k].items():
            b,a=map(int,pair[1:].split('-vs-B'))
            armcomp(names,a,b,ref)
    flips={};diag={}; ext={}
    for first in [1,5]:
        for m in ['additive','direct','split','state']:
            errors=[a['pred'][m]-a['short'] for (l,b),a in byid.items() if first<=b<first+4]
            check(statistics.mean(v*v for v in errors)**.5,z['rmse'][f'{first}_{m}'],1.e-7)
        for key,field in [('short','short'),('full_return','G')]:
            counts=collections.Counter(); detail=[]; order=collections.Counter()
            for slow in names[::2]:
                fast=slow[:-1]+'1'
                for i in range(first,first+4):
                    for j in range(i+1,first+4):
                        pairs=[(byid[c,i],byid[c,j]) for c in [slow,fast]]
                        assert all(u['action']==v['action'] for u,v in zip(*pairs))
                        d=[a[field]-b[field] for a,b in pairs]
                        k='tie' if not all(map(sign,d)) else 'flip' if d[0]*d[1]<0 else 'same'
                        counts[k]+=1
                        cap=800 if first==1 else 900
                        def event(r):return r['end'] if field=='G' or r['steps']<=cap else 'running'
                        if k=='flip':
                            counts['flip_end_change']+=int(any(event(a)!=event(b) for a,b in pairs))
                            detail.append(dict(family=slow[:-3],arms=[i,j],delta=d,
                               component_changes=[(a['parts']-b['parts']).tolist() for a,b in pairs] if field=='G' else None))
                        if field=='short':
                            for m in ['additive','direct','split']:
                                correct=[]
                                for (a,b),t in zip(pairs,d):
                                    p=sign(a['pred'][m]-b['pred'][m])
                                    counts['pred_ties_'+m]+=int(not p)
                                    correct.append(p*sign(t)==1)
                                counts[k+'_'+m]+=int(all(correct));order[m]+=sum(correct)
                        else:
                            dc=[a['parts'][5]-b['parts'][5] for a,b in pairs]
                            if k=='flip':
                                order['flip_lost_without_penalty']+=int(sign(d[0]-dc[0])*sign(d[1]-dc[1])!=-1)
                                order['flip_no_terminal_change']+=int(all(event(a)==event(b) for a,b in pairs))
                            order['pairs_with_end_change']+=sum(event(a)!=event(b) for a,b in pairs)
                            order['direction_changes_vs_short']+=sum(sign(a['short']-b['short'])*sign(a['G']-b['G'])<0 for a,b in pairs)
                            order['mixed_exit_penalty_pivotal']+=sum(sign(t)*sign(t-pen)<0 for t,pen in zip(d,dc))
            code=f'{first}_{key}'
            assert counts==collections.Counter(z['cross'][code]['counts']),(counts,z['cross'][code]['counts'])
            assert counts['same']+counts['flip']+counts['tie']==144
            flips[code]=detail;diag[code]=dict(counts=dict(counts),extra=dict(order))
    for b in range(15):
        gains=[l for l in names if byid[l,0]['end']=='rear' and byid[l,b]['end']=='timeout']
        extra=[l for l in names if byid[l,0]['end']=='timeout' and byid[l,b]['end']!='timeout']
        ext[b]=dict(saved=gains,new=extra,saved_and_passed=sum(byid[l,b]['clear'] for l in gains),
          min_gap_mm_of_saved=[1000*min(byid[l,b]['gaps']) for l in gains],
          saved_families=len(set(l[:-3] for l in gains)),slow_fast_saved=[sum(int(l[-1])==v for l in gains) for v in (0,1)])
    coverage={}
    for b in (1,5):
        observed=[byid[l,b]['rays'] for l in names]
        coverage[b]=dict(visible_at_branch=sum(s[-1]>0 for s in observed),two_rays_at_branch=sum(s[-1]>=2 for s in observed),
          two_frames_min_two_rays=sum(sum(j>=2 for j in s)>=2 for s in observed),
          readout_available=sum(cases[f'{l}-B{b}']['feature'][15]>0 for l in names))
    return dict(records=len(byid),feature_error=fe,prediction_error=pe,predictions=predcount,covered=coverage,contrast=diag,flips=flips,by_arm=ext)
def main(g):
    assert not (O/'INDEPENDENT.json').exists()
    a=old(g);b=fresh(g)
    x.write(O/'INDEPENDENT.json',dict(status='PASS_RECOMPUTATION',t1099=a,t1100=b,actor_updates=0,
        sources={k:x.sha(x.HERE/k) for k in ['t1101_independent.py','t1098_independent.py']},
        inputs={k:x.sha(O/k) for k in ['CASES.json','RESULT.json','REGISTRATION.json']},resources=g.stats(),**x.identity()))
if __name__=='__main__':
    with x.locked():
        try:main(x.Guard())
        except Exception:
            if O.exists():x.write(O/f'AUDIT_FAIL_{time.time_ns()}.json',dict(error=traceback.format_exc()))
            raise
