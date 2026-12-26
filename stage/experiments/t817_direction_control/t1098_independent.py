"""Independent scoring from archived rows and parameters. No producer fitting, prediction or metric imports."""
import math,collections,json,itertools,hashlib,statistics,gzip
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
R=x.RUNS/'t1098_readout'
S=x.RUNS/'t1097_returns'
P=R/'preflight'
read=x.read
def same(a,b,tol=1.e-9):
    assert np.allclose(a,b,rtol=0,atol=tol,equal_nan=False),(a,b)
def mean(a):return statistics.fmean(a)
def sigmoid(z):return 1/(1+math.exp(-z))
def rms(z):return math.sqrt(mean(v*v for v in z))
def gap(r,h,k):
    x0,y,dx,v=r['feature'][k:k+4]
    px=abs(x0+dx*h)
    py=y-h*v
    # Distance to the union via clamping to both rectangles.
    return 1000*(min(math.dist((px,py),(np.clip(px,l,u),min(py,edge))) for l,u,edge in [(0,.43,.27),(.18,.42,.305)])-.22)
def basis(v,m):
    return [min(6,max(-6,(p-s)/t)) for p,s,t in zip(v,m['m'],m['s'],strict=True)]
def risk(v,m):
    f=v['feature']
    a,b=v['action_normalized']
    base=[gap(v,.6,k) for k in [4,10]]
    g=[z/1000 for z in base]+[f[k] for k in [4,5,6,7,8,10,11,12,13,14,18,20,22,23]]+[a,b,(1+a)**2/4,b*f[8],b*f[8]*(1+a)**2/4]
    z=np.array(basis(g,m))
    hidden=[math.tanh(np.dot(w,z)+c) for w,c in zip(m['w0'],m['b0'])]
    o=[np.dot(w,hidden)+c for w,c in zip(m['w1'],m['b1'])]
    mu=np.add(base,np.multiply(50,o[:2]))
    sd=[1+50*math.log1p(math.exp(s)) for s in o[2:4]]
    e=[math.exp(o[4]),math.exp(o[5]-base[0]/10),math.exp(o[6]-base[1]/10)]
    prob=[q/sum(e) for q in e]
    return mu,np.array(sd),np.array(prob),np.array(m['baseline']).T@np.r_[1,z],np.array(base)
def target(r):return np.array([r['label']['front_mm'],r['label']['rear_mm']])
def action(a,m):
    d,s=a
    p=(d+1)**2/4
    return sum(w*(v-c) for w,v,c in zip(m['beta'],[p,s,s*s,p*s,p*s*s,d,(d*s)**2],m['center'],strict=True))
def value(r,m):
    f=r['feature']
    u=[gap(r,.8,k)/1000 for k in (4,10)]
    z=f[16:19]+u+[int(j<0) for j in u]+[sigmoid(-j/.002) for j in u]+[min(j,0.) for j in u]+[f[4],f[10]]
    base=sum(v*w for v,w in zip([1]+basis(z,m),m['w'],strict=True))*m['gscale']+m['gmean']
    return base+action(r['action_normalized'],m),base
def audit(g):
    meta=read(R/'score/RESULT.json')
    pred=read(R/'score/PREDICTIONS.json')
    cal=read(R/'risk/CALIBRATION.json')
    q=read(R/'q/MODEL.json')
    m=read(R/'risk/MODEL.json')
    for k in ['risk','q']:
        d=R/k
        for p,h in read(d/'REGISTRATION.json')['files'].items():assert x.sha(x.ROOT/p)==h
        assert read(d/'FROZEN.json')['model']==x.sha(d/'MODEL.json')
    assert read(R/'q/FROZEN.json')['wall_ns']<read(R/'risk/REGISTRATION.json')['wall_ns']<read(R/'risk/FROZEN.json')['wall_ns']<cal['wall_ns']<meta['wall_ns']
    assert x.sha(x.HERE/'t1098_score.py')==meta['source']
    for k,h in cal['models'].items():assert x.sha(x.ROOT/k)==h
    for k,h in read(S/'cold/AUTH.json')['pins'].items():
        g.check()
        assert x.sha(x.ROOT/k)==h
    rows=[json.loads(l) for l in (P/'manifest.jsonl').open()]
    where={r['row_hash']:r for r in rows}
    assert len(where)==len(rows) and not any(r['split']=='HOLDOUT' for r in rows)
    counts={}
    for key in ['TRAIN','CALIBRATION','DEVELOPMENT']:
        batch=[r for r in rows if r['split']==key]
        k5=[r for r in batch if r['decision_index']==5]
        causes=collections.Counter()
        for r in k5:
            g.check()
            done=read(next(x.ROOT/p for p in r['source'] if p.endswith('DONE.json')))
            if done['status']=='collision':causes[done['rows'][-1]['horizons'][0]['cause']]+=1
        c=dict(trajectories=len(k5),rows=len(batch),layouts=len({r['layout_family_id'] for r in batch}),
          contacts=dict(causes),terminal=dict(collections.Counter(r['label']['end'] for r in k5)),
          known_positive=sum(r['label']['y']==1 for r in batch),full=sum(r['label']['observed_steps']==300 for r in batch),
          full_positive=sum(r['label']['hit_step']==300 for r in batch),censored=sum(r['label']['censored']!=None for r in batch),
          known_cause=dict(collections.Counter(r['label']['cause'] or 'negative' for r in batch if r['label']['y']!=None)))
        assert all(meta['counts'][key][k]==v for k,v in c.items())
        counts[key]=c
    fam={}
    for r in rows:
        if r['split']!='CALIBRATION' or not r['label']['full']:continue
        g.check()
        mu,sd,*_=risk(r,m)
        f=r['layout_family_id']
        fam[f]=max(fam.get(f,-1e9),max((mu-target(r))/sd))
    assert len(fam)==20==cal['k']
    for f,v in fam.items():same(v,cal['scores'][f])
    z=max(0.,max(fam.values()))
    same(z,cal['q95'])
    tr=[r for r in rows if r['split']=='TRAIN']
    dev=[r for r in rows if r['split']=='DEVELOPMENT']
    trq=[r['label']['rtg'] for r in tr if r['decision_index']==5]
    same([mean(trq),statistics.pstdev(trq)],[q['gmean'],q['gscale']])
    turns=[r for r in dev if r['decision_index']==5]
    assert [r['row_hash'] for r in turns]==pred['qkeys']
    qs=[];vs=[];ys=[];vec=[];names=[];comps={};maxdiff=0.
    for r in turns:
        g.check()
        a,b=value(r,q)
        qs.append(a)
        vs.append(b)
        path=next(x.ROOT/p for p in r['source'] if p.endswith('.gz'))
        with gzip.open(path,'rt') as fh:
            ticks=[json.loads(l) for i,l in enumerate(fh) if i>=500]
        rt=math.fsum(t['reward'] for t in ticks)
        ys.append(rt)
        maxdiff=max(maxdiff,abs(rt-r['label']['rtg']))
        vec.append([math.fsum(t['terms'][j] for t in ticks) for j in range(10)])
        same(sum(vec[-1]),rt)
        if r['branch']==0:
            a=np.array(r['query'])
            names.append([ (action(a+delta,q)-action(a-delta,q))/(2.e-5*q['gscale']) for delta in 1.e-5*np.eye(2)])
    assert maxdiff<1e-9
    same(qs,pred['q'])
    same(vs,pred['v'])
    same(names,pred['gradient'])
    qrm=rms(np.subtract(qs,ys))
    vrm=rms(np.subtract(vs,ys))
    qr=meta['q']
    same([qrm,vrm,qrm/q['gscale'],vrm/q['gscale']],[qr[t] for t in ['q_rmse','v_rmse','normalized_q','normalized_v']])
    cloud=set(tuple(r['action_normalized']) for r in tr if r['label']['full'])
    nearest=sorted(min(math.dist(a,b) for b in cloud if a!=b) for a in cloud)
    dm=nearest[(len(nearest)*95+99)//100-1]
    same(dm,qr['d_max'])
    for field,items,k in [('query',dev,'actor_all'),('action_normalized',dev,'behavior_all'),('query',[r for r in turns if not r['branch']],'actor_unique')]:
        dists=[min(math.dist(r[field],p) for p in cloud) for r in items]
        assert sum(b<=dm for b in dists)==qr[k]['inside'] and len(items)==qr[k]['n']
    pairs=collections.defaultdict(list)
    errors=collections.Counter()
    cases=[]
    for i,r in enumerate(turns):
        for j in range(i):
            s=turns[j]
            if s['observation_hash']!=r['observation_hash']:continue
            assert s['start_id']==r['start_id']
            u,v=r['branch'],s['branch']
            dy=ys[i]-ys[j]
            dq=qs[i]-qs[j]
            assert min(abs(dy),abs(dq))>1e-10
            correct=int(dy*dq>0)
            diff=r['label']['end']!=s['label']['end']
            keys=['all',r['layout_family_id'],'V'+str(r['speed_variant_id']),'different_terminal' if diff else 'same_terminal']
            if u<=4:keys.append('wide+B0')
            if u>=5 and (v>=5 or not v):keys.append('local+B0')
            if not diff and r['label']['end']=='collision':keys.append('both_collide')
            for k in keys:pairs[k].append(correct)
            ds=np.subtract(vec[i],vec[j])
            if not correct:
                errors['mixed_terminal' if diff else 'same_terminal']+=1
                if not diff and abs(dy)<.1:errors['same_abs_delta_lt_0.1']+=1
                if not diff and abs(dy)<.01:errors['same_abs_delta_lt_0.01']+=1
                if not diff and ds[1]*dy<0:errors['same_heading_opposes_total']+=1
                if not diff and ds[0]*dy>0:errors['same_progress_agrees_total']+=1
            if diff:
                cases.append(dict(start=r['start_id'],b=u,c=v,rtg_delta=dy,q_delta=dq,term_delta=ds.tolist(),correct=correct))
    for k,v in pairs.items():
        assert sum(v)==qr['pairs'][k]['correct'] and len(v)==qr['pairs'][k]['n']
    eligible=[r for r in dev if r['label']['y']!=None]
    assert [r['row_hash'] for r in eligible]==pred['riskkeys']
    stats=collections.defaultdict(list)
    err=[];err0=[];lower=[];decisions=collections.Counter();fails=[];issue=collections.Counter()
    maxerr=0.
    for i,r in enumerate(eligible):
        g.check()
        mu,sd,p,base,gap0=risk(r,m)
        for v,w in zip([mu,sd,p,base],pred['risk']):
            maxerr=max(maxerr,float(np.max(np.abs(v-w[i]))))
        lab=r['label']
        y=[None,'front','rear'].index(lab['cause'])
        yhat=0 if p[0]>.5 else (1 if p[1]>=p[2] else 2)
        groups=['known']
        if lab['full']:
            groups.append('full')
            C=target(r)
            err.extend(mu-C)
            err0.extend(base-C)
            L=mu-z*sd
            lower.append(bool((L<=C).all()))
            decisions['retained']+=int(min(L)>=50 and min(C)>=50)
            decisions['unsafe_pass']+=int(min(L)>=50 and min(C)<50)
            decisions['safe_complete']+=int(min(C)>=50)
        if r['decision_index']==5 and not any(lab['prior_below']):
            groups.append('early_k5')
            guess=0 if min(gap0)>0 else 1+int(np.argmin(gap0))
            issue['geometry_only_correct']+=int(guess==y)
            issue['early_n']+=1
        for key in groups:stats[key].append((y,yhat,1-p[0]))
        if yhat!=y:
            fails.append(dict(episode=r['episode_id'],k=r['decision_index'],truth=y,guess=yhat,risk=1-p[0],hit=lab['hit_step'],full=lab['full'],prior=lab['prior_below']))
    assert maxerr<1.e-9
    riskmeta=meta['risk']
    for key,triples in stats.items():
        mm=riskmeta[key]
        conf=[[sum(t==u and v==w for t,v,_ in triples) for w in range(3)] for u in range(3)]
        assert conf==mm['confusion']
        rate=mean(r['label']['y'] for r in tr if r['label']['full'] or (key!='full' and r['label']['y'] is not None))
        brier=mean((p-int(y>0))**2 for y,_,p in triples)
        const=mean((rate-int(y>0))**2 for y,_,p in triples)
        ece=sum(abs(sum(p-int(y>0) for y,_,p in triples if min(9,int(10*p))==j)) for j in range(10))/len(triples)
        same([brier,const,ece],[mm['brier'],mm['constant_brier'],mm['ece']])
    for errors_mm,key in [(err,'regression'),(err0,'direct')]:
        same([rms(errors_mm),mean(map(abs,errors_mm))],[riskmeta[key]['rmse_mm'],riskmeta[key]['mae_mm']])
    assert sum(lower)==riskmeta['covered'] and decisions['unsafe_pass']==riskmeta['false_permit']
    assert all(decisions[k]==riskmeta[k] for k in ['safe_complete','retained'])
    assert qr['passed']==(qrm<=vrm and mean(pairs['all'])>=.95 and qr['actor_all']['fraction']>=.95 and all(np.isfinite(a).all() and np.linalg.norm(a)>0 for a in names))
    assert meta['decision']=='NO-GO' and not qr['passed'] and not qr['strict_support']
    assert not meta['actor_updates'] and not meta['actor_optimizer_steps']
    return dict(status='PASS_RECOMPUTATION',decision=meta['decision'],actor_updates=0,actor_optimizer_steps=0,
         labels=counts,dev_rtg_from_raw_max_error=maxdiff,model_replay_max_error=maxerr,rmse_q=qrm,rmse_v=vrm,
         q_correct=sum(pairs['all']),q_pairs=len(pairs['all']),q_gradient_finite_difference_rows=len(names),
         calibration_q95=z,covered=sum(lower),full=len(lower),risk_errors=fails,permission=decisions,
         posthoc=dict(error_attribution=errors,geometry_prior=issue,mixed_starts=sorted({c['start'] for c in cases}),mixed_pairs=cases),
         inputs={k:x.sha(R/k) for k in ['score/RESULT.json','score/PREDICTIONS.json','risk/MODEL.json','q/MODEL.json','risk/CALIBRATION.json']},
         source=x.sha(Path(__file__)),resources=g.stats(),remote='NOT_VERIFIED',**x.identity())
if __name__=='__main__':
    with x.locked():
        result=audit(x.Guard())
        x.write(R/'INDEPENDENT.json',result)
        print({k:v for k,v in result.items() if k not in ('posthoc','inputs','labels')})
        print({k:v for k,v in result['posthoc'].items() if k!='mixed_pairs'})
