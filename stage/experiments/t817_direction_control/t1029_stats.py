"""Paired, layout-stratified counts on independently reconstructed I records."""
import numpy as np
from t1006_readback import IdleGPU
NAMES=['center','drive','match_minus','match_plus','sustain','return','pair_minus','pair_plus']
def ids(m):return np.flatnonzero(m).tolist()
def qa(v):
    if len(v)==0:return None
    return np.quantile(v,[.1,.5,.9],axis=0).tolist()
def interval(x):
    x=x[np.isfinite(x)]
    return np.quantile(x,[.025,.975]).tolist() if len(x) else [None,None]
def evaluate(rows):
    assert len(rows)==64
    arms=[r['arms'] for r in rows]
    side=np.array([r['side'] for r in rows])
    groups=np.array([r['layout'] for r in rows])
    crops={k:groups==k for k in ['ordinary','transition','stress']}
    assert [int(v.sum()) for v in crops.values()]==[32,16,16]
    match=np.array([r['matched'] for r in rows]);mask=np.ones(64,bool)
    def field(k):return np.array([[v[k] for v in row] for row in arms])
    safe=field('clear');front=field('contact')==0;rear=field('contact')==1;arr=field('outcome')=='arrival'
    noend=(field('outcome')=='timeout')|(field('outcome')=='boundary')
    assert np.all((front.astype(int)+rear+arr+noend)==1)
    assert np.all(safe<=arr)
    g=1000*field('gap')
    # Post hoc sign alignment. Keep both native directions in every table.
    order=np.broadcast_to(np.arange(8),(64,8)).copy()
    order[side==1]=[0,1,3,2,4,5,7,6]
    def tab(m,mirror=False):
        def count(mat):
            data=np.take_along_axis(mat,order,axis=1) if mirror else mat
            return data[m].sum(0).astype(int).tolist()
        return dict(n=int(m.sum()),safe=count(safe),arrival=count(arr),rear=count(rear),front=count(front),other=count(noend),
            insufficient=count(arr&~safe))
    base=rear[:,0]
    cohorts={'all':mask,**crops,'matched':match,'missed':~match,'base_rear':base,'base_safe':safe[:,0],
             'before_switch':field('early_end')[:,4],'after_switch':~field('early_end')[:,4],
             'original_actor':np.arange(64)%4<2,'alternate_actor':np.arange(64)%4>=2}
    tables={k:tab(m) for k,m in cohorts.items()};mirror={k:tab(m,True) for k,m in cohorts.items()}
    rng=np.random.default_rng(1029)
    ix=np.column_stack([rng.choice(ids(m),(10000,int(m.sum())),replace=True) for m in crops.values()])
    weight=np.zeros((10000,64),dtype='i4');np.add.at(weight,(np.arange(10000)[:,None],ix),1)
    mat=np.column_stack([rear,front,safe]).astype('i4')
    design=np.column_stack([mat,mat*match[:,None],match]).astype('i4')
    boot=weight@design
    gpu=IdleGPU()
    if gpu.meta['enabled']:
        import torch
        gpu.check()
        v=(torch.tensor(weight,device='cuda',dtype=torch.float64)@torch.tensor(design,device='cuda',dtype=torch.float64)).cpu().numpy()
        assert np.array_equal(v,boot)
        gpu.meta.update(cells=int(boot.size),peak_bytes=torch.cuda.max_memory_allocated())
    for k in range(0,10000,200):
        gpu.check()
        assert np.array_equal(design[ix[k:k+200]].sum(1),boot[k:k+200])
    def compare(i,j,use=False):
        m=match if use else mask
        zm=boot[:,24:48] if use else boot[:,:24]
        n=boot[:,-1] if use else 64
        def ci(off,sign=1):
            with np.errstate(divide='ignore',invalid='ignore'):
                return interval(sign*(zm[:,off+i]-zm[:,off+j])/n)
        r=ci(0);f=ci(8);h=ci(16,-1)
        def plist(a):return ids(m&a)
        result=dict(i=i,j=j,n=int(m.sum()),rear_removed=plist(rear[:,i]&~rear[:,j]),rear_added=plist(~rear[:,i]&rear[:,j]),
            front_removed=plist(front[:,i]&~front[:,j]),front_added=plist(~front[:,i]&front[:,j]),
            switch_to_front=plist(rear[:,i]&front[:,j]),gain=plist(~safe[:,i]&safe[:,j]),loss=plist(safe[:,i]&~safe[:,j]),
            rear_to_safe=plist(rear[:,i]&safe[:,j]),rear_ci=r,front_ci=f,safe_ci=h,
            margin_change=qa(g[m,j]-g[m,i]),delta_timeouts=int(np.sum(m&(field('outcome')[:,j]=='timeout'))-np.sum(m&(field('outcome')[:,i]=='timeout'))),
            delta_boundary=int(np.sum(m&(field('outcome')[:,j]=='boundary'))-np.sum(m&(field('outcome')[:,i]=='boundary'))))
        checks=dict(support=int((m&rear[:,i]).sum())>=6,rear_rate=r[0] is not None and r[0]>0,no_front_gain=not result['front_added'],no_safe_loss=not result['loss'])
        result['direction_gate']=bool(all(checks.values()) and (not use or match.mean()>=.90))
        checks.update(safe_rate=h[0] is not None and h[0]>0,rear_qualify=bool(result['rear_to_safe']),no_extra_timeout=result['delta_timeouts']<=0,no_extra_boundary=result['delta_boundary']<=0)
        result.update(checks=checks,strict=all(checks.values()))
        return result
    comps={f'{i}_{j}':compare(i,j) for i,j in [(0,1),(1,2),(1,3),(1,4),(4,5),(0,4),(0,5),(0,6),(0,7),(5,6),(5,7)]}
    subset={f'1_{j}':compare(1,j,True) for j in (2,3)}
    # Time-locked plant decomposition (front only, rear only, full, interaction).
    w=np.array([r['windows'] for r in rows]);assert w.shape==(64,8,5)
    mechanical={}
    for name,idx in [('minus',1),('plus',4)]:
        f=w[:,idx]-w[:,0];d=w[:,idx+1]-w[:,0];both=w[:,idx+2]-w[:,0]
        q={}
        for k,v0 in [('front',f),('diff',d),('both',both),('interaction',both-f-d)]:
            v=v0[:,0];ratio=float(np.median(v)/abs(np.median(both[:,0]))) if np.median(both[:,0]) else None
            q[k]=dict(quantiles=qa(v0),dx_pos=int((v>0).sum()),dx_neg=int((v<0).sum()),relative=ratio,
                    dominant=bool(ratio is not None and abs(ratio)>.7 and max((v>0).mean(),(v<0).mean())>.90))
        mechanical[name]=q
    dx=np.asarray([r['dx'] for r in rows])*1000
    cal=np.asarray([r['cal'] for r in rows])
    xy=np.array([[u['xy'][:2] for u in x] for x in arms])*1000
    clone_err=np.array([[v['clone_error'] for v in row[:4]] for row in arms])
    checks=dict(ok=ids(match),failed=ids(~match),coverage=bool(match.mean()>=.9),bracket=cal[:,:,2].sum(0).astype(int).tolist(),
            drive_offset=qa(cal[:,:,0]),err_max=np.abs(dx).max(0).tolist(),err_median=np.median(abs(dx),axis=0).tolist(),
            abs_peak_100=qa(1000*field('peak_x')[:,2:4]),later_dx=qa(xy[:,2:4,1,0]-xy[:,1:2,1,0]),lateral=qa(xy[:,2:4,0,1]-xy[:,1:2,0,1]),
            clone_max=float(clone_err.max()),clone_rows=int(np.sum(clone_err<=1e-9)))
    assert np.array_equal(match,(abs(dx)<=.1).all(1)&(cal[:,:,2]>0).all(1))
    assert checks['clone_rows']==256,checks
    cases=dict(rear=ids(base),rear_to_clear=ids(base&safe[:,5]),rear_to_front=ids(base&front[:,5]),rear_any_clear=ids(base&safe[:,4:].any(1)),
        all_eight_fail=ids(~safe.any(1)),before_switch=ids(field('early_end')[:,4]),seq_reached=ids(~field('early_end')[:,4]),
        sustained_front_to_clear=ids(front[:,4]&safe[:,5]),paired_neither=ids(~safe[:,6]&~safe[:,7]&safe[:,5]),
        steering_only_gain=ids(~safe[:,5]&safe[:,6:].any(1)),same_switch=ids(safe[:,5]&safe[:,4]))
    # Timing check compares whole windows only where both branches were still running.
    def response(i,j,k):
        ds=[1000*(r[j]['xy'][k][0]-r[i]['xy'][k][0]) for r in arms if r[i]['xy'][k] is not None and r[j]['xy'][k] is not None]
        return dict(n=len(ds),delta_mm=qa(ds))
    times={f'{i}_{j}':[response(i,j,k) for k in [2,3,4,5]] for i,j in [(0,4),(4,5),(5,6),(5,7)]}
    # Additional descriptive cross-tabs. They do not enter the original gates.
    outcome=np.select([rear,front,arr&~safe,safe],[0,1,2,3],4)
    def transition(m,i,j):
        return np.bincount(5*outcome[m,i]+outcome[m,j],minlength=25).reshape(5,5).tolist()
    cross={label:{f'{i}_{j}':transition(m,i,j) for i,j in [(0,5),(4,5),(5,6),(5,7),(1,2),(1,3)]}
           for label,m in [('all',mask),('base_rear',base),('base_safe',safe[:,0])]}
    def contacts(j,m,who):
        a=m&(outcome[:,j]==who)
        secs=field('steps')[a,j]/500.
        return dict(n=int(a.sum()),time_s=qa(secs),by_3_6=int(sum(secs<=3.6)),after_6=int(sum(secs>6)))
    temporal={name:[dict(front=contacts(j,m,1),rear=contacts(j,m,0)) for j in range(8)]
                  for name,m in [('all',mask),('base_rear',base)]}
    # When can a change after 3.6 s still preserve the full-run threshold?
    pre=np.asarray([x[4]['pre_min'] for x in arms])
    pre2=np.asarray([x[5]['pre_min'] for x in arms])
    assert np.array_equal(pre,pre2)
    invalid=(pre<.05).any(1)
    assert not ((safe[:,4]|safe[:,5])&invalid).any()
    timing={}
    for name,m in [('all',mask),('base_rear',base),('sustained_front',front[:,4]),('switched_to_front',base&front[:,5]),('base_safe',safe[:,0])]:
        timing[name]=dict(n=int(m.sum()),early_front=ids(m&(pre[:,0]<.05)),early_rear=ids(m&(pre[:,1]<.05)),early_either=ids(m&invalid),
            still_eligible=ids(m&~invalid&~field('early_end')[:,4]),completed_early=ids(m&field('early_end')[:,4]&~invalid),
            sustained_front_first_s=qa([x[4]['first_below'][0]/500 for i,x in enumerate(arms) if m[i] and x[4]['first_below'][0] is not None]),
            switched_front_first_s=qa([x[5]['first_below'][0]/500 for i,x in enumerate(arms) if m[i] and x[5]['first_below'][0] is not None]))
    # Descriptive failure modes, separated from the preregistered joint criterion.
    detail={}
    for label,m in [('base_rear',base),('stress',crops['stress']),('all',mask)]:
        def one(j):
            sub=m&arr[:,j]&~safe[:,j]
            return dict(under=ids(sub),limited_front=ids(sub&(g[:,j,0]<g[:,j,1])),limited_rear=ids(sub&(g[:,j,1]<g[:,j,0])),
                gap_min_mm=qa(g[sub,j,:].min(1)),gap_min_max_mm=float(g[sub,j,:].min(1).max()) if sub.any() else None,
                rear_margin_mm=qa(g[m,j,1]),front_margin_mm=qa(g[m,j,0]),
                rear_closest_time_s=qa(field('min_time')[m,j,1]),front_closest_time_s=qa(field('min_time')[m,j,0]),
                rear_first_below_s=qa([r[j]['first_below'][1]/500 for i,r in enumerate(arms) if m[i] and r[j]['first_below'][1] is not None]),
                vx_mps=[qa([r[j]['speed04'][k] for i,r in enumerate(arms) if m[i] and r[j]['speed04'][k] is not None]) for k in range(5)])
        detail[label]=[one(j) for j in range(8)]
    return dict(detail=detail,timing=timing,cross=cross,temporal=temporal,mechanical=mechanical,matching=checks,tables=tables,mirror=mirror,paired=comps,subset=subset,cases=cases,
        main_pass=comps['0_5']['strict'],gpu=gpu.meta,bootstrap=10000,times=times,controls=int(field('ncontrol').sum()))
