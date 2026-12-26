"""T968. Fixed split by pair, one fit per view, one-sided simultaneous calibration."""
import math,hashlib
import numpy as np
import t967_readout as prev
from t952_trial import fixed,read
ARMS=prev.ARMS

def category(v):
    b,d=any(v[:2]),any(v[2:])
    return 'both' if b and d else 'brake' if b else 'drive' if d else 'neither'

def describe(data,d,cold):
    roots=data['roots'];labels={};pairs={};arms={}
    for k in sorted(roots):
        r=roots[k];a=[r['arms'][j] for j in ARMS]
        v=[o['clear'] for o in a]
        hold=[o['forced_min']>=.05 and o['hold_completed'] and not(o['hit'] and not o['continued']) for o in a]
        labels[k]=dict(category=category(v),during=category(hold),pattern=''.join(map(str,map(int,v))),
            prefix_below=min(i['pre_gap'] for i in a)<.05)
        if cold:
            assert [min(i['gap'])>=.05 and not i['hit'] for i in a]==v
            assert all(v0<=h0 for v0,h0 in zip(v,hold))
    for i in range(128):
        k=f'P{i:03d}';a,b=[roots[k+j] for j in 'ab'];u,v=[z['signatures'] for z in (a,b)]
        checks={t:u[t]==v[t] for t in ('body','anchors','last','other')}
        checks['history']=u['earlier']!=v['earlier']
        def flip(field):return {labels[k+j][field] for j in 'ab'}=={'brake','drive'}
        pairs[k]=dict(checks=checks,matched=all(checks.values()),opposite=flip('category'),
            during=flip('during'),memory_changed=u['memory']!=v['memory'],split=d['cards'][k+'a']['split'],
            layout=a['layout'])
    for j in ARMS:
        a=[v['arms'][j] for v in roots.values()]
        arms[j]=dict(contacts=sum(bool(o['hit']) for o in a),completed=sum(o['outcome']=='timeout' for o in a),
          stopped=sum(o['stopped'] for o in a),clear=sum(o['clear'] for o in a),continued=sum(o['continued'] for o in a),
          steps=sum(o['steps'] for o in a),contact_in_hold=sum(bool(o['hit']) and not o['continued'] for o in a))
    groups={}
    for name in ['all','fit','calibrate','test','flank','cross_front','cross_back']:
        keys=[k for k,a in pairs.items() if name in ('all',a['split'],a['layout'])]
        v=[labels[k+j] for k in keys for j in 'ab']
        groups[name]=dict(pairs=len(keys),matched=sum(pairs[k]['matched'] for k in keys),
           opposite=sum(pairs[k]['opposite'] for k in keys),during=sum(pairs[k]['during'] for k in keys),
           both_stages=sum(pairs[k]['opposite'] and pairs[k]['during'] for k in keys),
           prefix_below=sum(z['prefix_below'] for z in v),
           **{cat:sum(z['category']==cat for z in v) for cat in ('brake','drive','both','neither')})
    return dict(labels=labels,pairs=pairs,arms=arms,groups=groups,quality=groups['all']['matched']==128)

def calibrated(y,p):
    e=np.maximum(0,(p-y).reshape(32,8).max(1))
    return float(np.sort(e)[29]),e.tolist()

def stats(y,p,contact,opposite,cold):
    safe=y>=.05;ok=p>=.05
    can=safe.any(1);both=(safe&ok).any(1)
    diff=p[:,2:].max(1)-p[:,:2].max(1)
    choice=(diff>1.e-10).astype(int)-(diff< -1.e-10).astype(int)
    need=safe[:,2:].any(1).astype(int)-safe[:,:2].any(1).astype(int)
    right=(choice==need)&(need!=0)
    pair_right=right.reshape(-1,2).all(1)&opposite
    sel=np.repeat(opposite,2)
    m=dict(rmse_cm=float(np.sqrt(np.mean(((y-p)*100)**2))),miss=int((~safe&ok).sum()),
        contact_miss=int((contact&ok).sum()),false_alarm=int((safe&~ok).sum()),
        rejected=int((~ok.any(1)).sum()),retained=int(both.sum()),false_release=int((~can&ok.any(1)).sum()),
        pair_correct=int(pair_right.sum()),drive_correct=int((sel&right&(need==1)).sum()),
        brake_correct=int((sel&right&(need==-1)).sum()),coverage=int((p<=y).reshape(32,8).all(1).sum()))
    if cold:
        z=list(zip(y.tolist(),p.tolist(),contact.tolist()))
        mistakes=[(t,u,c) for tr,pr,co in z for t,u,c in zip(tr,pr,co) if t<.05<=u]
        assert (len(mistakes),sum(c for _,_,c in mistakes))==(m['miss'],m['contact_miss'])
        assert sum(max(t)<.05<=max(u) for t,u,_ in z)==m['false_release']
        assert sum(any(min(t,u)>=.05 for t,u in zip(tr,pr)) for tr,pr,_ in z)==m['retained']
        assert sum(any(t>=.05>u for t,u in [(v,w)]) for tr,pr,_ in z for v,w in zip(tr,pr))==m['false_alarm']
        expect=[]
        for tr,pr,_ in z:
            cat=category([t>=.05 for t in tr]);delta=max(pr[2:])-max(pr[:2])
            expect.append((cat=='drive' and delta>1.e-10) or (cat=='brake' and delta< -1.e-10))
        assert sum(bool(opposite[i] and expect[2*i] and expect[2*i+1]) for i in range(32))==m['pair_correct']
        assert abs(math.sqrt(math.fsum((a-b)**2 for t,u,_ in z for a,b in zip(t,u))/256)*100-m['rmse_cm'])<1.e-10
    return m,dict(pred=p.tolist(),choice=choice.tolist(),pair_correct=pair_right.tolist(),
       pair_miss=(~safe&ok).reshape(32,8).sum(1).tolist(),pair_retained=both.reshape(32,2).sum(1).tolist())

def evaluate(out,d,record,cold,guard):
    report=record['analysis']
    if not report['quality']:
        return dict(gate=dict(quality=False),solves=0,passed=False,reason='PAIR_INPUT_MISMATCH')
    roots=record['data']['roots'];keys=sorted(roots)
    assert keys==[f'P{i:03d}'+tag for i in range(128) for tag in 'ab']
    packets=[];truth=[];contacts=[]
    for i,k in enumerate(keys):
        guard()
        # The audit uses a different arm, checked against the within-root prefix digest.
        j=i+(768 if cold else 0)
        ep=out/'measure'/f'slot{j%16}'/str(j//16)
        r=read(ep/'DONE.json')
        assert r['key']==k and fixed.sha(ep/'trace.npz')==r['hashes']['trace.npz']
        with np.load(ep/'trace.npz',allow_pickle=False) as f:packets.append(f['states'][:11].copy())
        ar=[roots[k]['arms'][a] for a in ARMS]
        truth.append([0. if a['hit'] else min(.25,max(0.,min(a['gap']))) for a in ar])
        contacts.append([bool(a['hit']) for a in ar])
        assert category([x>=.05 for x in truth[-1]])==report['labels'][k]['category']
        assert d['cards'][k]['split']==('fit' if i<128 else 'calibrate' if i<192 else 'test')
    h=np.stack(packets);y=np.array(truth);hit=np.array(contacts)
    switched=h[192:].copy();switched[:,:10,:48]=h[192:][np.arange(64)^1,:10,:48]
    assert np.array_equal(switched[:,-1,:57],h[192:,-1,:57])
    yt=y[192:];ct=hit[192:];feasible=(yt>=.05).any(1)
    opp=np.array([report['pairs'][f'P{i:03d}']['opposite'] for i in range(96,128)])
    n=int(opp.sum());nf=int(feasible.sum())
    denom=dict(pairs=32,opposite=n,feasible=nf,none=64-nf,unsafe=int((yt<.05).sum()),
        safe=int((yt>=.05).sum()),contacts=int(ct.sum()))
    details={};metrics={};models={};calibration={}
    for view in ['history','last']:
        guard();x=np.stack([prev.features(row,view) for row in h])
        if view=='last':assert np.array_equal(x[::2],x[1::2])
        z=x[128:]
        if view=='history':z=np.vstack([z,np.stack([prev.features(row,view) for row in switched])])
        model,est=prev.infer(x[:128],y[:128],z,guard,cold)
        models[view]=model;pred=np.asarray(est['conditioned']);assert np.isfinite(pred).all()
        cut,residual=calibrated(y[128:192],pred[:64])
        if cold:
            vals=sorted(max([0.]+[float(pred[2*i+k,j]-y[128+2*i+k,j]) for k in range(2) for j in range(4)]) for i in range(32))
            assert cut==vals[29]
        calibration[view]=dict(cut_m=cut,scores=residual,pred=pred[:64].tolist())
        test=pred[64:128]
        if view=='last':np.testing.assert_allclose(test[0::2],test[1::2],atol=1.e-12,rtol=0)
        else:np.testing.assert_allclose(pred[128:],test[np.arange(64)^1],atol=1.e-12,rtol=0)
        for tag,arr in [(view,test),(view+'_cal',test-cut)]+([('swapped',pred[128:])] if view=='history' else []):
            metrics[tag],details[tag]=stats(yt,arr,ct,opp,cold)
    assert metrics['last']['pair_correct']==0
    a=metrics['history_cal'];b=metrics['last_cal']
    gate=dict(quality=True,enough_pairs=n>=8,enough_none=64-nf>=4,pair_success=n>0 and 2*a['pair_correct']>=n,
        drive=n>0 and 4*a['drive_correct']>=3*n,brake=n>0 and 4*a['brake_correct']>=3*n,
        history_contrast=a['pair_correct']>metrics['swapped']['pair_correct'],
        fewer_misses=a['miss']<b['miss'],zero_contact_miss=a['contact_miss']==0,
        no_false_release=a['false_release']==0,retention=nf>0 and 5*a['retained']>=4*nf)
    rng=np.random.default_rng(968);idx=rng.integers(0,32,(10000,32))
    def ci(num,den):
        v=np.asarray(num)[idx].sum(1);z=np.asarray(den)[idx].sum(1);ok=z>0
        return dict(valid=int(ok.sum()),limits=np.quantile(v[ok]/z[ok],[.025,.975]).tolist() if ok.any() else None)
    interval=dict(pair_accuracy=ci(details['history']['pair_correct'],opp),
       retained=ci(details['history_cal']['pair_retained'],feasible.reshape(32,2).sum(1)),
       fewer_misses=ci(np.subtract(details['last_cal']['pair_miss'],details['history_cal']['pair_miss']),(yt<.05).reshape(32,8).sum(1)))
    return dict(gate=gate,passed=all(gate.values()),denom=denom,metrics=metrics,interval=interval,keys=keys,
       calibration=calibration,models=models,solves=2,truth=truth,contacts=contacts,details=details)

def test():
    h=np.zeros((11,120));z=h.copy();z[0,5]=.1
    assert np.array_equal(prev.features(h,'last'),prev.features(z,'last'))
    assert not np.array_equal(prev.features(h,'history'),prev.features(z,'history'))
    a=np.arange(32.).repeat(8).reshape(64,4)
    assert calibrated(np.zeros_like(a),a)[0]==29.
    y=np.tile([[0.,.02,.06,.09],[.07,.08,.02,.04]],(32,1))
    m,_=stats(y,y,y==0,np.ones(32,bool),True)
    assert m['pair_correct']==32 and m['miss']==0 and m['retained']==64
    return dict(synthetic_only=True,rank=30,views=['history','last'])
