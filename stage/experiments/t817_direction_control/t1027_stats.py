"""Rebuild H risk scores with scalar monomials. Paired inference by independent layout."""
import math,os
import numpy as np
from t1006_readback import IdleGPU
NAMES=['original','late_small','late_large','early','steer_same','steer_opposite','joint_same','joint_opposite']
MODELS=['split','direct','no_speed','majority']
def ids(mask):return np.flatnonzero(mask).tolist()
def ratio(a,b):return float(a/b) if b else None
def recompute(row,m):
    if row['x'] is None:return [0.,0.,0.,0. if m['majority'] else .1]
    def run(mode):
        a=m[mode]
        v=[x for j,x in enumerate(row['x']) if mode=='full' or j not in (3,4,8,9)]
        u=[(q-w)/b for q,w,b in zip(v,a['m'],a['sd'],strict=True)]
        design=[1.,*u,*[x*y for j,x in enumerate(u) for y in u[j:]]]
        return [math.fsum(x*y for x,y in zip(design,weights,strict=True)) for weights in zip(*a['w'])]
    p=run('full');q=run('blind')
    def best(v):return max(min(v[0],v[1]),min(v[2],v[3]),min(v[4],v[5]))
    return [best(p),p[6],best(q),0. if m['majority'] else .1]
def metrics(y,p,cohort,rear,small):
    tp=ids(y&p&cohort);fn=ids(y&~p&cohort);fp=ids(~y&p&cohort);tn=ids(~y&~p&cohort)
    rec=ratio(len(tp),len(tp)+len(fn));spec=ratio(len(tn),len(tn)+len(fp))
    return dict(n=int(cohort.sum()),cm=list(map(len,[tp,fn,fp,tn])),recall=rec,specificity=spec,
                ppv=ratio(len(tp),len(tp)+len(fp)),balanced=(rec+spec)/2 if rec!=None and spec!=None else None,
                rear_hits=ids(cohort&rear&p),rear_missed=ids(cohort&rear&~p),unique_small=ids(cohort&small),
                false_small=ids(cohort&small&p),fn=fn,fp=fp)
def evaluate(rows,pred,model):
    assert len(rows)==80 and model['n']==960
    scores=np.asarray([recompute(r,model) for r in rows])
    np.testing.assert_allclose(scores,pred['scores'],rtol=1e-7,atol=1e-7)
    obs=np.asarray(pred['observed']);alarm=scores<.05
    assert np.array_equal(alarm,np.asarray(pred['scores'])<.05)
    assert obs.tolist()==[r['x'] is not None for r in rows]
    stress=np.array([r['layout']=='stress' for r in rows]);all0=np.ones(80,bool)
    assert stress.sum()==40
    # Same and opposite refer to the sign of the steering perturbation, not measured lateral motion.
    order=[list(range(4))+([5,4,7,6] if r['side']==1 else [4,5,6,7]) for r in rows]
    a=[[r['arms'][k] for k in ix] for r,ix in zip(rows,order)]
    def collect(key):return np.asarray([[v[key] for v in vs] for vs in a])
    safe=collect('clear');rear=collect('contact')==1;front=collect('contact')==0
    speeds=collect('speed');gap=1000*collect('gap');xy=collect('xy12')
    assert rear.shape==front.shape==(80,8)
    y=~safe[:,:3].any(1)
    assert y.tolist()==[all(not u['clear'] for u in r['arms'][:3]) for r in rows]
    small=~safe[:,0]&safe[:,1]&~safe[:,2]
    masks=dict(all=all0,ordinary=~stress,stress=stress,original_controller=np.arange(80)%4<2,alternate=np.arange(80)%4>=2)
    perf={k:{name:metrics(y,alarm[:,j],mask,rear[:,0],small) for j,name in enumerate(MODELS)} for k,mask in masks.items()}
    # Shared stratified resamples for both tasks. Verify the categorical counts by two implementations.
    rng=np.random.default_rng(1027)
    idx=np.column_stack([rng.choice(np.flatnonzero(b),(10000,40),replace=True) for b in (~stress,stress)])
    w=np.zeros((10000,80),dtype=np.int32);np.add.at(w,(np.arange(10000)[:,None],idx),1)
    mat=np.column_stack([y,alarm&y[:,None],(~alarm)&(~y[:,None]),rear,front,safe]).astype('i4')
    boot=w@mat;gpu=IdleGPU()
    if gpu.meta['enabled']:
        import torch
        gpu.check()
        ref=(torch.as_tensor(w,device='cuda',dtype=torch.float64)@torch.as_tensor(mat,device='cuda',dtype=torch.float64)).cpu().numpy()
        assert np.array_equal(boot,ref)
        gpu.meta.update(peak_bytes=torch.cuda.max_memory_allocated(),matched_cells=int(ref.size))
    for i in range(0,10000,250):
        gpu.check()
        assert np.array_equal(mat[idx[i:i+250]].sum(1),boot[i:i+250])
    def ci(x):
        v=x[np.isfinite(x)]
        return np.quantile(v,[.025,.975]).tolist() if len(v) else [None,None]
    with np.errstate(invalid='ignore',divide='ignore'):
        br=boot[:,1:5]/boot[:,0:1];bs=boot[:,5:9]/(80-boot[:,0:1])
        ba=.5*(br+bs)
    for j,name in enumerate(MODELS):
        p=perf['all'][name]
        p.update(recall_ci=ci(br[:,j]),specificity_ci=ci(bs[:,j]),balanced_ci=ci(ba[:,j]),split_minus_ci=ci(ba[:,0]-ba[:,j]))
    b_rear,b_front,b_safe=np.split(boot[:,9:],3,axis=1)
    p=perf['all']['split']
    gates=dict(positive=int(y.sum())>=15,negative=int((~y).sum())>=15,observed=bool(obs.mean()>=.95),
        recall=(p['recall'] or 0)>=.85,specificity=(p['specificity'] or 0)>=.85,
        rear_support=int(rear[:,0].sum())>=6,zero_missed=not p['rear_missed'])
    adv=perf['all']['direct']['split_minus_ci'][0]
    def pair(i,j):
        rescued=ids(rear[:,i]&~rear[:,j]);added=ids(~rear[:,i]&rear[:,j])
        diff=ci((b_rear[:,i]-b_rear[:,j])/80.)
        gain=ids(safe[:,j]&~safe[:,i]);loss=ids(safe[:,i]&~safe[:,j])
        new_front=ids(~front[:,i]&front[:,j])
        return dict(base=NAMES[i],target=NAMES[j],rear_rescued=rescued,rear_added=added,new_front=new_front,
             saved_to_clear=ids(rear[:,i]&safe[:,j]),rear_net_ci=diff,safe_gain=gain,safe_loss=loss,safe_net_ci=ci((b_safe[:,j]-b_safe[:,i])/80.),
             front_rear_mm_median=np.median(gap[:,j]-gap[:,i],axis=0).tolist(),matched_speed_delta_mps=np.median(speeds[:,j]-speeds[:,i],axis=0).tolist(),
             passed=bool(rear[:,i].sum()>=6 and diff[0]>0 and not new_front and not loss))
    pairs={NAMES[i]+'__'+NAMES[j]:pair(i,j) for i,j in [(2,3),(3,6),(4,6),(3,7),(5,7),(0,1),(0,2),(0,3),(0,4),(0,5),(0,6),(0,7)]}
    syngate=dict(timing=pairs['late_large__early']['passed'],combined=pairs['early__joint_same']['passed'],
                 better_than_steer=bool(rear[:,6].sum()<rear[:,4].sum()))
    def counts(mask):
        return {name:dict(n=int(mask.sum()),safe=int((mask&safe[:,j]).sum()),rear=int((mask&rear[:,j]).sum()),front=int((mask&front[:,j]).sum()),
            arrival=sum(v[j]['outcome']=='arrival' for v,m in zip(a,mask) if m),
            median_mm=np.median(gap[mask,j],axis=0).tolist() if mask.any() else None) for j,name in enumerate(NAMES)}
    base_rear=rear[:,0]
    panels={name:counts(mask) for name,mask in {**masks,'failed_three':y,'rear_collision':base_rear,'alarm':alarm[:,0],'no_alarm':~alarm[:,0]}.items()}
    detail={}
    for k,name in enumerate(NAMES):
        j=2 if k in (1,2) else 1
        dv=speeds[:,k,j]-speeds[:,k,j-1];dc=speeds[:,k,j]-speeds[:,0,j]
        detail[name]=dict(speed_pre_post_median=np.median(speeds[:,k,[j-1,j]],axis=0).tolist(),later_faster=int((dv>1e-9).sum()),
             later_slower=int((dv< -1e-9).sum()),relative_faster=int((dc>1e-9).sum()),relative_slower=int((dc< -1e-9).sum()),
             diff_mm_s=float(1000*np.median(dc)),xy12_mm=np.median(1000*(xy[:,k]-xy[:,0])*np.c_[np.ones(80),[r['side'] for r in rows]],axis=0).tolist(),
             safe_fail_ids=ids(y&safe[:,k]),rear_on_original=ids(base_rear&rear[:,k]),front_on_original=ids(base_rear&front[:,k]))
    inter={}
    for steer,joint in [(4,6),(5,7)]:
        def effect(a):
            v=(a[:,joint]-a[:,steer]-a[:,3]+a[:,0])/80.
            return dict(mean=float(v.mean()),ci=ci(v))
        inter[NAMES[joint]]=dict(rear=effect(b_rear),safe=effect(b_safe),
                gap_median=np.median(gap[:,joint]-gap[:,steer]-gap[:,3]+gap[:,0],axis=0).tolist())
    cases=dict(three_failed=ids(y),any_early_clear=ids(y&safe[:,3:].any(1)),all_eight_fail=ids(~safe.any(1)),original_rear=ids(base_rear),
        rear_all_eight=ids(rear.all(1)),rear_three=ids(rear[:,:3].all(1)),rear_some_early_clear=ids(base_rear&safe[:,3:].any(1)),
        rear_some_early_no_contact=ids(base_rear&(~(rear|front)[:,3:]).any(1)),rear_all_early=ids(base_rear&rear[:,3:].all(1)),
        rear_any_late=ids(rear[:,:3].any(1)),early_all_clear=ids(y&safe[:,3:].all(1)),
        split_wrong_direct_right=ids((alarm[:,0]!=y)&(alarm[:,1]==y)),split_right_direct_wrong=ids((alarm[:,0]==y)&(alarm[:,1]!=y)))
    return dict(performance=perf,recognition=gates,warning_pass=all(gates.values()),superior=adv is not None and adv>0,valid=int(obs.sum()),
        panels=panels,paired=pairs,interaction=inter,synergy=syngate,synergy_pass=all(syngate.values()),cases=cases,detail=detail,
        forecast_max_abs=float(np.max(abs(scores-pred['scores']))),gpu=gpu.meta,bootstrap=10000,bootstrap_valid_balanced=int(np.isfinite(ba[:,0]).sum()))
