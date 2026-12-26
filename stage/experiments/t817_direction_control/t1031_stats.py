"""Layout-paired, mirror-aware statistics for the prespecified J/K test."""
import numpy as np
from t1006_readback import IdleGPU
def ids(x):return np.flatnonzero(x).tolist()
def quant(x):
    return np.quantile(x,[.1,.5,.9],axis=0).tolist() if len(x) else None
def bootweights(rows,gpu):
    strata=np.asarray([r['layout'] for r in rows[::2]])
    rng=np.random.default_rng(1030)
    groups=[np.flatnonzero((strata==s)&(np.arange(48)//24==part)) for part in (0,1) for s in ('ordinary','transition','stress')]
    assert [len(g) for g in groups]==[6,6,12,6,6,12]
    ix=np.hstack([rng.choice(g,size=(10000,len(g)),replace=True) for g in groups])
    weights=np.zeros((10000,48),dtype=np.int32)
    np.add.at(weights,(np.arange(10000)[:,None],ix),1)
    assert np.all(weights.sum(1)==48)
    gpu.check()
    return np.repeat(weights,2,axis=1),ix
def evaluate(rows,preds):
    assert [r['i'] for r in rows]==list(range(96)) and [r['i'] for r in preds]==list(range(48,96))
    gpu=IdleGPU();W,ix=bootweights(rows,gpu)
    def matrix(k):return np.array([[v[k] for v in r['arms']] for r in rows])
    code=matrix('outcome');rear=matrix('contact')==1;front=matrix('contact')==0;arr=code=='arrival'
    eligible=matrix('clear');short=arr&~eligible
    assert np.all(eligible==(arr&(matrix('gap').min(2)>=.05)))
    assert np.array_equal(code=='collision',front|rear)
    allrows=np.ones(96,bool);layout=np.asarray([r['layout'] for r in rows])
    masks=dict(all=allrows,J=np.arange(96)<48,K=np.arange(96)>=48,ordinary=layout=='ordinary',transition=layout=='transition',
        stress=layout=='stress',positive=np.arange(96)%2==0,negative=np.arange(96)%2==1,
        policy_A=np.arange(96)%4<2,policy_B=np.arange(96)%4>=2,original_rear=rear[:,0],original_clear=eligible[:,0],base_clear=eligible[:,1])
    def tab(m):
        return dict(n=int(sum(m)),families=len(set(np.flatnonzero(m)//2)),**{k:x[m].sum(0).tolist() for k,x in dict(safe=eligible,front=front,rear=rear,arrival=arr,
                    short=short,timeout=code=='timeout',boundary=code=='boundary').items()})
    tabs={k:tab(m) for k,m in masks.items()}
    def interval(v,m=allrows):
        g=W@m.astype(float);ok=g>0
        d=(W@(np.array(v,dtype='f8')*m))[ok]/g[ok]
        return dict(bounds=np.quantile(d,[.025,.975]).tolist() if len(d) else [None,None],empty=int(sum(~ok)))
    numeric=np.hstack((eligible,front,rear,eligible&rear[:,0,None],matrix('gap').min(2)*1000)).astype('f8')
    b=W@numeric
    if gpu.meta['enabled']:
        import torch
        gpu.check();out=(torch.tensor(W,device='cuda',dtype=torch.float64)@torch.tensor(numeric,device='cuda',dtype=torch.float64)).cpu().numpy()
        np.testing.assert_allclose(b,out,atol=1e-8,rtol=1e-12)
        gpu.meta.update(cells=int(b.size),peak_bytes=torch.cuda.max_memory_allocated())
    for j in range(0,len(ix),200):
        gpu.check()
        np.testing.assert_allclose(numeric.reshape(48,2,-1).sum(1)[ix[j:j+200]].sum(1),b[j:j+200],atol=1e-8,rtol=1e-12)
    def compare(i,j):
        flags=dict(gain=~eligible[:,i]&eligible[:,j],loss=eligible[:,i]&~eligible[:,j],
            extra_front=~front[:,i]&front[:,j],removed_front=front[:,i]&~front[:,j],
            extra_rear=~rear[:,i]&rear[:,j],removed_rear=rear[:,i]&~rear[:,j],
            rear_to_front=rear[:,i]&front[:,j],rear_to_clear=rear[:,i]&eligible[:,j],
            original_rear_gain=rear[:,0]&~eligible[:,i]&eligible[:,j],original_rear_loss=rear[:,0]&eligible[:,i]&~eligible[:,j])
        delta=eligible[:,j].astype(int)-eligible[:,i]
        return dict(i=i,j=j,**{k:ids(v) for k,v in flags.items()},
            safe_ci=interval(delta),original_rear_ci=interval(delta,rear[:,0]),rear_ci=interval(rear[:,i].astype(int)-rear[:,j]),
            front_ci=interval(front[:,i].astype(int)-front[:,j]),delta_timeout=int(sum(code[:,j]=='timeout')-sum(code[:,i]=='timeout')),
            delta_boundary=int(sum(code[:,j]=='boundary')-sum(code[:,i]=='boundary')))
    pairs={f'{i}_{j}':compare(i,j) for i,j in [(1,2),(0,1),(0,2),(3,2),(2,3),(1,4),(1,5),(0,4),(0,5)]}
    p=pairs['1_2']
    def positive(ci):return ci['bounds'][0]!=None and ci['bounds'][0]>0
    conditions=dict(support=tabs['original_rear']['families']>=6,original_rear_gain=positive(p['original_rear_ci']),
        total_gain=positive(p['safe_ci']),no_new_front=not p['extra_front'],no_new_rear=not p['extra_rear'],
        no_clear_loss=not p['loss'],timeout=p['delta_timeout']<=0,boundary=p['delta_boundary']<=0)
    timings={}
    for label in ('all','original_rear','original_clear'):
        m=masks[label];cells=[]
        for j in range(6):
            selected=[r['arms'][j] for i,r in enumerate(rows) if m[i]]
            cells.append(dict(first_s=[quant([v['threshold'][k]*.002 for v in selected if v['threshold'][k] is not None]) for k in (0,1)],
                min_mm=quant(matrix('gap')[m,j]*1000),upper_mm=quant(matrix('upper')[m,j]*1000),short_before_36=(matrix('pre')[m,j]<.05).sum(0).tolist(),
                front_s=quant(matrix('steps')[m&front[:,j],j]/500),rear_s=quant(matrix('steps')[m&rear[:,j],j]/500),
                speed=[quant([v['velocity'][k] for v in selected if v['velocity'][k] is not None]) for k in range(7)],
                uncertain=[i for i in ids(m&arr[:,j]) if min(rows[i]['arms'][j]['gap'])<.05<=min(rows[i]['arms'][j]['upper'])],
                limited_rear=ids(m&short[:,j]&(matrix('gap')[:,j,1]<matrix('gap')[:,j,0])),
                limited_front=ids(m&short[:,j]&(matrix('gap')[:,j,0]<matrix('gap')[:,j,1]))))
        timings[label]=cells
    full_xyz=matrix('xy');clone=np.array([r['clone']['xy'] for r in rows])
    me=np.asarray([r['mechanical_max_mm'] for r in rows[::2]])
    hits=np.array([r['clone']['hits'] for r in rows])
    good=~(hits>0).any(1)
    valid=good.reshape(48,2).all(1)
    def stats(v):return dict(n=len(v),q=quant(v),mean=np.mean(v,0).tolist() if len(v) else None)
    motion={}
    for label,m in [(s,masks[s]&good) for s in ('positive','negative','all')]:
        motion[label]=[]
        for j in (4,5):
            auto=full_xyz[m,j]-full_xyz[m,1];rep=clone[m,j]-clone[m,3]
            base=float(np.median(abs(auto[:,2,0]))) if len(auto) else None
            diff=float(np.median(abs(auto[:,2,0]-rep[:,2,0]))) if len(auto) else None
            motion[label].append(dict(auto=stats(auto),rep=stats(rep),feedback=stats(auto-rep),base_abs=base,residual_abs=diff,
                preserved=bool(base is not None and base>=1. and diff<.2*base),rate=stats(matrix('rate')[m,j]-matrix('rate')[m,1]),
                cmd=stats(matrix('mean_cmd')[m,j]-matrix('mean_cmd')[m,1])))
    mirror=[]
    for i,j in [(4,5),(5,4)]:
        def dev(mat,k):
            pos=(mat[::2,i]-mat[::2,k])[valid]
            neg=(mat[1::2,j]-mat[1::2,k])[valid]
            return pos-neg*[1,-1]
        auto=dev(full_xyz,1);rep=dev(clone,3)
        mirror.append(dict(positive=i,negative=j,auto=stats(auto),rep=stats(rep),feedback=stats(auto-rep),
            front_pos_only=ids(front[::2,i]&~front[1::2,j]),front_neg_only=ids(~front[::2,i]&front[1::2,j]),
            both_front=ids(front[::2,i]&front[1::2,j]),both_clear=ids(eligible[::2,i]&eligible[1::2,j])))
    mechanics=dict(max_mm=me[valid].max(0).tolist() if valid.any() else None,symmetric=bool(valid.all() and me.max()<=.10),
        valid_pairs=int(valid.sum()),censored=ids(~good),replay_error=max(r['clone']['err'] for r in rows),motion=motion,mirror=mirror)
    # Fully paired counterfactual contingency tables and threshold timing (descriptive).
    cat=np.select([eligible,short,front,rear,code=='timeout'],[0,1,2,3,4],5)
    def cross(m,i,j):
        return np.bincount(6*cat[m,i]+cat[m,j],minlength=36).reshape(6,6).tolist()
    flows={k:{label:cross(m,pair['i'],pair['j']) for label,m in masks.items() if label in ('all','original_rear','base_clear')} for k,pair in pairs.items()}
    geometry=matrix('gap')*1000.
    response={}
    for label in ('all','original_rear','stress','K'):
        sub=masks[label]
        values={}
        for i,j in [(1,2),(3,2)]:
            def disp(k):
                ar=[(r['arms'][j]['xy'][k][0]-r['arms'][i]['xy'][k][0]) for r in rows if sub[r['i']]]
                return quant(ar)
            def speeds(k):
                return quant([w['velocity'][k]-u['velocity'][k] for u,w in ((r['arms'][i],r['arms'][j]) for r in rows if sub[r['i']]) if w['velocity'][k]!=None and u['velocity'][k]!=None])
            values[f'{i}_{j}']=dict(disp_28_mm=disp(2),changes_mm=quant(geometry[sub,j,:]-geometry[sub,i,:]),
                  dv=[speeds(k) for k in range(7)],both_safe=ids(sub&eligible[:,i]&eligible[:,j]),
                  both_collide=ids(sub&(front[:,i]|rear[:,i])&(front[:,j]|rear[:,j])))
        response[label]=values
    risk={}
    def risk_task(task,i,j):
        labels=matrix('gap')[:,[i,j],:]
        targets=labels.min(2)
        delta=targets[:,1]-targets[:,0]
        ok=np.r_[np.zeros(48,bool),np.array([r[task] is not None for r in preds],bool)]
        m=masks['K'];gain=m&~eligible[:,i]&eligible[:,j];loss=m&eligible[:,i]&~eligible[:,j]
        safe_both=m&eligible[:,i]&eligible[:,j];center_rear=m&rear[:,0]
        def nfamilies(x):return len(set(np.flatnonzero(x)//2))
        metrics={};errors={}
        for mode in ('split','direct','blind','constant'):
            y=np.zeros((96,2))
            for r in preds:
                if r[task]!=None:y[r['i']]=r[task][mode]
            v=y[:,1]-y[:,0];guess=np.where(abs(v)<=1.e-9,0,np.sign(v))
            actual=np.where(abs(delta)<=1.e-9,0,np.sign(delta));reco=y>=.05
            def rates(selected,want):
                return dict(n=int(selected.sum()),families=nfamilies(selected),right=ids(selected&(guess==want)),tie=ids(selected&(guess==0)),wrong=ids(selected&(guess==-want)))
            errors[mode]=abs(v-delta)
            true_change=m&(actual!=0)
            res=dict(gain=rates(gain,1),loss=rates(loss,-1),correct=ids(true_change&(guess==actual)),n_direction=int(true_change.sum()),
                tie=ids(true_change&(guess==0)),opposite=ids(true_change&(guess==-actual)),true_tie=ids(m&(actual==0)),false_move=ids(m&(actual==0)&(guess!=0)),
                original_rear=ids(center_rear),rear_clear_pred=ids(center_rear&reco[:,1]),rear_unsafe_release=ids(center_rear&reco[:,1]&~eligible[:,j]),
                both_safe=ids(safe_both),kept=ids(safe_both&reco.all(1)),pred_both=ids(m&reco.all(1)),
                false_both=ids(m&reco.all(1)&~safe_both),unsafe_release=ids(m&reco[:,1]&~eligible[:,j]),
                clear_found=ids(m&reco[:,1]&eligible[:,j]),clear_true=ids(m&eligible[:,j]),
                mae=float(np.mean(errors[mode][ok])*1000) if ok.any() else None,rmse=float(np.mean((v[ok]-delta[ok])**2)**.5*1000) if ok.any() else None,
                magnitude=quant(abs(v[ok])*1000),actual_magnitude=quant(abs(delta[ok])*1000))
            metrics[mode]=res
        r=metrics['split'];test=dict(coverage=ok.sum()>=.95*m.sum(),gains=nfamilies(gain)>=4,losses=nfamilies(loss)>=4,
              gain_accuracy=len(r['gain']['right'])>=.8*gain.sum() and gain.any(),loss_accuracy=len(r['loss']['right'])>=.8*loss.sum() and loss.any())
        adv=interval((errors['direct']-errors['split'])*1000,ok)
        people=[r for r in preds if r[task] is not None]
        person_err={}
        for side,key in enumerate(['front','rear']):
            z=np.array([r[task]['people'][1][side]-r[task]['people'][0][side] for r in people])
            u=labels[ok,1,side]-labels[ok,0,side]
            x=np.where(abs(z)<=1e-9,0,np.sign(z));y=np.where(abs(u)<=1e-9,0,np.sign(u))
            person_err[key]=dict(n=int((y!=0).sum()),right=int(((y!=0)&(x==y)).sum()),wrong=int((x*y<0).sum()),
                 tie=int(((y!=0)&(x==0)).sum()),mae=float(abs(u-z).mean()*1000) if len(u) else None)
        return dict(people=person_err,metrics=metrics,criteria={k:bool(z) for k,z in test.items()},passed=all(test.values()),valid=ids(ok),missing=ids(m&~ok),
            direct_minus_split_mae_mm=adv,advantage=positive(adv),diff_mae_mm=float(np.mean((errors['direct']-errors['split'])[ok])*1000) if ok.any() else None)
    for name,i in [('early',1),('late',3)]:risk[name]=risk_task(name,i,2)
    return dict(flows=flows,response=response,tables=tabs,timing=timings,paired=pairs,conditions=conditions,physical_pass=all(conditions.values()),mechanics=mechanics,
        risk=risk,bootstrap=10000,gpu=gpu.meta,ncontrol=int(matrix('ncontrol').sum()))
