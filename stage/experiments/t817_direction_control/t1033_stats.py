"""Prespecified layout-level estimates. Never used for screening actions."""
import numpy as np
from t1006_readback import IdleGPU
def ids(x):return np.flatnonzero(x).tolist()
def nf(x):return len(set(k//8 for k in ids(x)))
def quant(x):
    return np.quantile(x,[.1,.5,.9],axis=0).tolist() if len(x) else None
def sign(x):return np.where(abs(x)<=1e-9,0,np.sign(x)).astype(int)
def speed_analysis(delta,clear,gaps):
    # Each row shares all observations before the switch.
    groups=np.arange(128).reshape(16,4,2).transpose(0,2,1).reshape(32,4)
    y=sign(delta)[groups];vals=delta[groups];safe=clear[groups]
    pos=(y>0).sum(1);neg=(y<0).sum(1);rev=(pos>0)&(neg>0)
    gain=~safe[:,:,1]&safe[:,:,2];loss=safe[:,:,1]&~safe[:,:,2]
    crossed=gain.any(1)&loss.any(1)
    unres=np.minimum(pos,neg)
    counts=safe.sum(1)
    effects={}
    for k,pairs in [('front',[(0,2),(1,3)]),('rear',[(0,1),(2,3)])]:
        slow=np.r_[groups[:,pairs[0][0]],groups[:,pairs[1][0]]]
        fast=np.r_[groups[:,pairs[0][1]],groups[:,pairs[1][1]]]
        flip=sign(delta[slow])*sign(delta[fast])<0
        direction=clear[:,2].astype(int)-clear[:,1].astype(int)
        effects[k]=dict(n=len(slow),flips=ids(flip),flip_layouts=len(set(slow[flip]//8)),
            threshold_reversal=ids(direction[slow]*direction[fast]<0),safe_flip=(clear[slow]!=clear[fast]).sum(0).tolist(),
            gain=(~clear[slow]&clear[fast]).sum(0).tolist(),loss=(clear[slow]&~clear[fast]).sum(0).tolist(),
            delta_mm=quant(1000*(delta[fast]-delta[slow])),gap_mm=quant(1000*(gaps[fast]-gaps[slow])))
    return dict(groups=groups.tolist(),reversal=ids(rev),reversal_layouts=len(set(np.flatnonzero(rev)//2)),
        supported=len(set(np.flatnonzero(rev)//2))>=4,threshold_reversal=ids(crossed),threshold_layouts=len(set(np.flatnonzero(crossed)//2)),
        directional_floor=int(unres.sum()),nonzero=int((y!=0).sum()),safe_floor=np.minimum(counts,4-counts).sum(0).tolist(),
        safe_flip=((counts>0)&(counts<4)).sum(0).tolist(),mae_floor_mm=float(abs(vals-np.median(vals,1)[:,None]).mean()*1000),
        effects=effects)
def mechanics(rows):
    pair=[[rows[8*f+j]['clone'] for j in (0,1)] for f in range(16)]
    use=np.array([not any(any(x['hit']) for x in c) for c in pair])
    m=np.array([[x['mirror_max'] for x in p] for p in pair])
    p=np.array([[q['xy'] for q in v] for v in pair])[use].reshape(-1,2,4,3,3,2)
    z=p[:,:,:,1:]-p[:,:,:,:1]
    test=[]
    for src in (0,1):
        for j in range(2):
            base=z[:,src,0,j,:,0]
            ds=[]
            for k in range(4):
                residual=base-z[:,1-src,k,j,:,0]
                ds.append(dict(signed=quant(residual),absolute=quant(abs(residual)),source=quant(base),
                    destination=quant(z[:,1-src,k,j,:,0]),per_pair=residual[:,2].tolist()))
            for v in ds:
                good=bool(use.sum()>=12 and ds[0]['absolute'][1][2]>=1 and v['absolute'][1][2]<.2*ds[0]['absolute'][1][2])
                v['retained']=good
            test.append(dict(source=src,sign=j,blocks=ds))
    angle=np.array([[q['steer'][1] for q in v] for v in pair])
    return dict(valid=ids(use),censored=ids(~use),err=max(x['err'] for v in pair for x in v),
        absolute_max=m[use].max((0,1,2)).tolist() if use.any() else None,strict=bool(use.all() and m.max()<=.1),
        same_sign=ids(np.prod(angle,axis=1)>0),steering=quant(angle),contrasts=test,
        passed=[all(r['blocks'][k]['retained'] for r in test) for k in range(4)])
def evaluate(rows,pred):
    assert [r['i'] for r in rows]==[p['i'] for p in pred]==list(range(128))
    def arr(k):return np.array([[v[k] for v in r['arms']] for r in rows])
    gaps=arr('gap');clear=arr('clear');front=arr('contact')==0;rear=arr('contact')==1;arrived=arr('outcome')=='arrival'
    assert np.array_equal(clear,arrived&(gaps.min(2)>=.05))
    assert np.array_equal(arr('outcome')=='collision',front|rear)
    gpu=IdleGPU()
    m=np.arange(128);mask=np.ones(128,bool)
    strata=np.asarray([r['layout'] for r in rows])
    rng=np.random.default_rng(1032)
    choices=[np.flatnonzero(strata[::8]==key) for key in ('ordinary','transition','stress')]
    assert [len(v) for v in choices]==[4,4,8]
    indices=np.hstack([rng.choice(v,(10000,len(v)),replace=True) for v in choices])
    weight=np.zeros((10000,16),dtype=np.int32)
    np.add.at(weight,(np.arange(10000)[:,None],indices),1)
    W=np.repeat(weight,8,axis=1).astype('f8')
    numeric=[]
    def interval(x,v=mask):
        numeric.extend([v.astype(float),np.asarray(x,dtype=float)*v])
        den=W@v.astype(float);ok=den>0
        num=W@(np.array(x,dtype='f8')*v)
        return dict(bounds=np.quantile(num[ok]/den[ok],[.025,.975]).tolist() if ok.any() else [None,None],empty=int(sum(~ok)))
    def pos(c):return c['bounds'][0] is not None and c['bounds'][0]>0
    def tab(v):
        return dict(n=int(v.sum()),layouts=nf(v),**{k:q[v].sum(0).tolist() for k,q in dict(safe=clear,front=front,rear=rear,arrival=arrived,
            short=arrived&~clear,timeout=arr('outcome')=='timeout',boundary=arr('outcome')=='boundary').items()})
    conditions=dict(all=mask,positive=m%2==0,negative=m%2==1,ordinary=strata=='ordinary',transition=strata=='transition',stress=strata=='stress',
        policy1=m%16<8,policy2=m%16>=8,original_rear=rear[:,0],original_safe=clear[:,0],base_safe=clear[:,1])
    conditions.update({f'v{k}':(m//2)%4==k for k in range(4)})
    tables={k:tab(v) for k,v in conditions.items()}
    def contrast(i,j):
        delta=clear[:,j].astype(int)-clear[:,i]
        return dict(gain=ids(delta>0),loss=ids(delta<0),extra_front=ids(front[:,j]&~front[:,i]),extra_rear=ids(rear[:,j]&~rear[:,i]),
            rear_to_front=ids(rear[:,i]&front[:,j]),rear_to_safe=ids(rear[:,i]&clear[:,j]),original_gain=ids((delta>0)&rear[:,0]),original_loss=ids((delta<0)&rear[:,0]),
            safe_ci=interval(delta),original_ci=interval(delta,rear[:,0]),removed_front=ids(front[:,i]&~front[:,j]))
    paired={f'{i}_{j}':contrast(i,j) for i,j in [(0,1),(0,2),(0,3),(1,2),(3,2)]}
    q=paired['1_2'];z=tables['all']
    gates=dict(support=nf(rear[:,0])>=6,original_gain=pos(q['original_ci']),overall=pos(q['safe_ci']),no_new_front=not q['extra_front'],
        no_new_rear=not q['extra_rear'],no_loss=not q['loss'],timeouts=z['timeout'][2]<=z['timeout'][1],boundary=z['boundary'][2]<=z['boundary'][1])
    speed=speed_analysis(gaps[:,2].min(1)-gaps[:,1].min(1),clear,gaps)
    history=arr('pre')[:,2]
    available=np.array([all(r['arms'][j]['future'] is not None for j in (3,2)) for r in rows])
    future=np.array([[r['arms'][j]['future'] or [0.,0.] for j in (3,2)] for r in rows])
    assert np.array_equal(np.minimum(history[:,None],future)[available],gaps[:,[3,2]][available])
    forecasts={};checks=[]

    for task,i in [('early',1),('late',3)]:
        ok=np.array([p[task] is not None for p in pred])
        if i==3:ok&=available
        def get(k,shape=(2,)):
            return np.array([v[task][k] if a else np.zeros(shape) for a,v in zip(ok,pred)])
        truth=gaps[:,[i,2]].min(2);safe=clear[:,[i,2]]
        delta=truth[:,1]-truth[:,0];y=sign(delta)
        gain=~safe[:,0]&safe[:,1];loss=safe[:,0]&~safe[:,1]
        both=safe.all(1)
        metrics={};errors={}
        def measure(pair,y0=y,d0=delta,eligible=safe,valid=ok):
            x=pair[:,1]-pair[:,0];p=sign(x);p[~valid]=0
            allow=(pair>=.05)&valid[:,None]
            diff=1000*(x-d0)
            def cross(cond):
                return dict(n=int(cond.sum()),layouts=nf(cond),right=ids(cond&(p==y0)&(p!=0)),wrong=ids(cond&(p*y0<0)),tie=ids(cond&(p==0)))
            both=eligible.all(1);joint=allow.all(1)
            return dict(correct=ids((p==y0)&(y0!=0)),opposite=ids(p*y0<0),missed=ids((p==0)&(y0!=0)),
                tied=ids((p==0)&(y0==0)),spurious=ids((p!=0)&(y0==0)),gain=cross(~eligible[:,0]&eligible[:,1]),loss=cross(eligible[:,0]&~eligible[:,1]),
                rear=cross(rear[:,0]&(y0!=0)),both_safe=ids(both),kept=ids(both&joint),false_both=ids(~both&joint),
                unsafe_release=ids(allow[:,1]&~eligible[:,1]),rear_unsafe=ids(rear[:,0]&allow[:,1]&~eligible[:,1]),clear_found=ids(allow[:,1]&eligible[:,1]),
                mae=float(abs(diff[valid]).mean()) if valid.any() else None,rmse=float(np.sqrt((diff[valid]**2).mean())) if valid.any() else None,
                magnitude=quant(abs(x[valid])*1000),actual=quant(abs(d0[valid])*1000))
        models={k:get(k) for k in ['constant','direct','blind','split']}
        extras={}
        if task=='late':
            h=get('history');f=get('future',(2,2))
            hw=history.min(1);fw=future.min(2)
            models.update(temporal=get('temporal'),known_H=np.minimum(hw[:,None],f.min(2)),known_F=np.minimum(h.min(1)[:,None],fw))
            assert np.array_equal(np.minimum(h.min(1)[:,None],f.min(2))[ok],models['temporal'][ok])
            fd=fw[:,1]-fw[:,0]
            extras=dict(history_dominant=ids(available&(hw<=fw.min(1))),history_dominant_ties=ids(available&(hw<=fw.min(1))&(y==0)),
                history_hides_change=ids(available&(y==0)&(sign(fd)!=0)),early_short=ids(available&(hw<.05)),
                future_only=measure(f.min(2),sign(fd),fd,fw>=.05,ok),
                history_mae_mm=(abs(h-history)[ok].mean(0)*1000).tolist() if ok.any() else None,
                future_mae_mm=(abs(f-future)[ok].mean(0)*1000).tolist() if ok.any() else None)
        for k,vals in models.items():
            metrics[k]=measure(vals)
            errors[k]=1000*abs(vals[:,1]-vals[:,0]-delta)
        test=metrics['temporal' if i==3 else 'split']
        thresholds=dict(gain_layouts=nf(gain)>=4,loss_layouts=nf(loss)>=4,gain_accuracy=bool(gain.any() and len(test['gain']['right'])>=.8*gain.sum()),
            loss_accuracy=bool(loss.any() and len(test['loss']['right'])>=.8*loss.sum()))
        obj=dict(metrics=metrics,valid=ids(ok),missing=ids(~ok),ties=ids(y==0),tie_layouts=nf(y==0),gain=ids(gain),loss=ids(loss),
            delta_mm=(1000*delta).tolist(),directions={k:np.where(ok,sign(z[:,1]-z[:,0]),0).tolist() for k,z in models.items()},
            bidirectional=thresholds,two_way=all(thresholds.values()),direct_minus_split=interval(errors['direct']-errors['split'],ok),
            blind_minus_split=interval(errors['blind']-errors['split'],ok),**extras)
        if i==3:
            d=errors['split']-errors['temporal'];ci=interval(d,ok)
            orig=metrics['split']
            criteria=dict(coverage=bool(ok.mean()>=.95),tie_support=nf(y==0)>=4,
                tie_accuracy=bool((y==0).any() and len(test['tied'])>=.8*(y==0).sum()),changes=len(test['correct'])>=len(orig['correct']),
                keep=len(test['kept'])>=len(orig['kept']),false_both=len(test['false_both'])<=len(orig['false_both']),mae=pos(ci))
            obj.update(criteria=criteria,strict=all(criteria.values()),split_minus_temporal=ci,per_layout=[float(np.mean(x[v])) if v.any() else None for x,v in zip(d.reshape(16,8),ok.reshape(16,8))],
                fixes=sorted(set(test['correct'])-set(orig['correct'])),regressions=sorted(set(orig['correct'])-set(test['correct'])))
        forecasts[task]=obj
    M=np.stack(numeric,axis=1);B=W@M
    gpu.check()
    if gpu.meta['enabled']:
        import torch
        gpu.check()
        alt=(torch.as_tensor(W,device='cuda',dtype=torch.float64)@torch.as_tensor(M,device='cuda',dtype=torch.float64)).cpu().numpy()
        np.testing.assert_allclose(alt,B,atol=1e-7,rtol=1e-10)
        gpu.meta.update(cells=int(B.size),peak_bytes=torch.cuda.max_memory_allocated())
        gpu.check()
    return dict(tables=tables,paired=paired,physical_gate=gates,physical_pass=all(gates.values()),speed=speed,mechanics=mechanics(rows),
        risk=forecasts,gpu=gpu.meta,bootstrap=10000,ncontrol=int(arr('ncontrol').sum()))
