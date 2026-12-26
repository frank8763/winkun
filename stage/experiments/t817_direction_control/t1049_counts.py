"""T1049 predeclared paired metrics. True and estimated clearances are in metres."""
import numpy as np
from t990_confirm import _counts
def pairs(step):
    x=np.arange(64);a=x[(x&step)==0];return a,a+step
def synthetic():
    u,v=pairs(2)
    assert len(u)==32 and (u//8==v//8).all() and (u%2==v%2).all()
    assert len(set(u)|set(v))==64
    g=np.array([[-.1,.1],[.2,.2]])
    assert np.array_equal(sign(g[:,1]-g[:,0]),[1,0])
    assert np.array_equal(sign(np.array([-1e-10,1e-10,-.01,.01])),[0,0,-1,1])
    return True
def sign(x):return (x>1e-9).astype(int)-(x< -1e-9).astype(int)
def ids(x):return np.flatnonzero(x).tolist()
def rms(e):return float(np.sqrt(np.mean(e**2))) if e.size else None
def evaluate(rows,pred,gpu):
    assert [r['i'] for r in rows]==list(range(64))
    arms=[r['arms'] for r in rows]
    z=np.array([[min(a[j]['gap']) for j in (3,2)] for a in arms])
    m=np.array([[a[j]['clear'] for j in (3,2)] for a in arms])
    c=np.array([[a[j]['contact'] is not None for j in (3,2)] for a in arms])
    diff=(z[:,1]-z[:,0]);y=sign(diff)
    ok=np.array([r['late'] is not None and all(a[j]['future'] is not None for j in (2,3)) for r,a in zip(pred['base'],arms)])
    used=np.array(pred['used'])&ok
    by={rows[0]['arms'][j]['arm']:_counts([a[j] for a in arms]) for j in range(4)}
    rear0=np.array([a[0]['contact']==1 for a in arms]);safe0=np.array([a[0]['clear'] for a in arms])
    phys=dict(by_arm=by,rear_n=int(rear0.sum()),initial_safe_n=int(safe0.sum()),
         rear_to_front=[[i for i,a in enumerate(arms) if rear0[i] and a[j]['contact']==0] for j in range(4)],
         rear_to_safe=[[i for i,a in enumerate(arms) if rear0[i] and a[j]['clear']] for j in range(4)],
         safe_loss=[[i for i,a in enumerate(arms) if safe0[i] and not a[j]['clear']] for j in range(4)])
    meta=dict(n=int(ok.sum()),missing=ids(~ok),used=ids(used),true_ties=ids(ok&(y==0)),
              history_limit=[i for i,a in enumerate(arms) if ok[i] and min(a[2]['pre'])<=min(*a[2]['future'],*a[3]['future'])])
    vis={}
    for j,key in enumerate(['front','rear']):
        for k in [4,5,6,18]:
            seq=[r['visibility'][j][k] for r in rows if len(r['visibility'][j])>k]
            vis[f'{key}_{k}']=dict(n=len(seq),outside=sum(int(v['outside']) for v in seq),echo=sum(v['n']>0 for v in seq),two=sum(v['n']>=2 for v in seq))
    models={};directions={};error={};safety={};samples={}
    for name in ('base','update'):
        vals=[r['late'] for r in pred[name]]
        def arr(k,default):return np.array([v[k] if v is not None else default for v in vals])
        score=arr('joint',[0.,0.]);hit=arr('hit',[0.,0.])>=.5;breach=arr('breach',0.)>=.5
        allow=(score>=.05)&~hit&~breach[:,None]&ok[:,None]
        x=score[:,1]-score[:,0];p=sign(x);p[~ok]=0
        error[name]=e=1000*(x-diff);directions[name]=p;safety[name]=allow
        v=dict(rmse=rms(e[ok]),mae=float(np.abs(e[ok]).mean()) if ok.any() else None,
           right=ids((p==y)&(y!=0)),opposite=ids(p*y<0),missed=ids((p==0)&(y!=0)),ties=ids((p==0)&(y==0)&ok),spurious=ids((p!=0)&(y==0)),
           kept=[ids(allow[:,j]&m[:,j]) for j in range(2)],unsafe=[ids(allow[:,j]&~m[:,j]) for j in range(2)],
           contact_release=[ids(allow[:,j]&c[:,j]) for j in range(2)],safe=m.sum(0).tolist(),
           alarms=[dict(tp=ids(hit[:,j]&c[:,j]),fp=ids(hit[:,j]&~c[:,j]),fn=ids(~hit[:,j]&c[:,j])) for j in range(2)])
        models[name]=v
        samples[name]=dict(delta_mm=(x*1000).tolist(),allow=allow.tolist())
    pairdata={};layout_count=0;interval=None
    for label,step in [('rear',2),('front',4)]:
        a,b=pairs(step);mask=ok[a]&ok[b];a,b=a[mask],b[mask]
        truth=(diff[b]-diff[a])*1000
        opp=y[a]*y[b]<0;same=y[a]*y[b]>0
        rec=dict(n=len(a),reverse=int(opp.sum()),same=int(same.sum()),informative_layouts=sorted(set((a[abs(truth)>1]//8).tolist())))
        for name,p in directions.items():
            e=error[name];d=e[b]-e[a];both=(p[a]==y[a])&(p[b]==y[b])
            rec[name]=dict(rmse=rms(d),reverse_both=int((both&opp).sum()),same_both=int((both&same).sum()),
               by_side=[rms(d[a%2==i]) for i in (0,1)])
        pairdata[label]=rec
        if label=='rear':
            rng=np.random.default_rng(1048)
            ix=np.column_stack([rng.choice(g,(10000,len(g))) for g in ([0,1],[2,3],[4,5,6,7])])
            numerator=np.stack([np.bincount(a//8,weights=(e[b]-e[a])**2,minlength=8) for e in error.values()])
            count=np.bincount(a//8,minlength=8);den=count[ix].sum(1);keep=den>0
            boot=np.sqrt(numerator[:,ix].sum(2)[:,keep]/den[keep]);dist=boot[0]-boot[1]
            interval=np.quantile(dist,[.025,.975]).tolist() if dist.size else None
            gpu.check()
            if gpu.meta['enabled'] and len(a):
                import torch
                idx=torch.tensor(ix,device='cuda');weights=torch.nn.functional.one_hot(idx,8).sum(1).double()
                denom=weights@torch.tensor(count,dtype=torch.float64,device='cuda')
                v=((weights@torch.tensor(numerator.T,device='cuda'))[denom>0]/denom[denom>0,None]).sqrt()
                np.testing.assert_allclose((v[:,0]-v[:,1]).cpu().numpy(),dist,rtol=0,atol=1e-9)
                gpu.check()
            draw=dict(bounds=interval,empty=int((~keep).sum()),n=10000)
            samples['rear']=dict(slow=a.tolist(),fast=b.tolist(),observed_mm=truth.tolist(),
                **{k:(truth+e[b]-e[a]).tolist() for k,e in error.items()})
    b,u=models.values();r=pairdata['rear']
    gates=dict(coverage=bool(ok.mean()>=.95),speed=bool(used.mean()>=.95),pairs=r['n']>=30,support=len(r['informative_layouts'])>=3,
       interval=bool(interval and interval[0]>0),full=bool(ok.any() and u['rmse']<=b['rmse']),
       non_ties=len(u['right'])>=len(b['right']),ties=len(u['ties'])>=len(b['ties']),
       keep=all(len(u['kept'][j])>=len(b['kept'][j]) for j in (0,1)),
       no_new=all(set(u['unsafe'][j])<=set(b['unsafe'][j]) for j in (0,1)),no_collision=not any(u['contact_release']))
    return dict(physical=phys,meta=meta,models=models,pairs=pairdata,visibility=vis,bootstrap=draw,gates=gates,
                gpu=gpu.meta,samples=samples,observed_mm=(1000*diff).tolist())

