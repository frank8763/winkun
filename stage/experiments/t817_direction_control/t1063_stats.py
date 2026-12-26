"""Two independent recounts of pair support, rankings and exact permission sets. Units m."""
import math
import numpy as np

def vector(rows,pred,gpu=None):
    i=np.arange(16);x=i[i%4<2];y=x+2
    truth=np.array([[v['clear'] for v in r['arms'][3:1:-1]] for r in rows],bool)
    obs=np.array([[min(v['gap']+[v['third']]) for v in r['arms'][3:1:-1]] for r in rows])
    state=truth[:,1].astype(int)-truth[:,0]
    swap=state[x]*state[y]==-1;stable=state[x]*state[y]==1
    mask=lambda a:np.stack([x[a],y[a]],axis=1).tolist()
    groups=dict(swap=mask(swap),stable=mask(stable),families=np.unique(x[swap]//8).tolist())
    tables={}
    for name in ('allow','point','adaptive'):
        dec=np.array([p[name] for p in pred],bool)
        good=(truth==dec).all(1);both=good[x]&good[y]
        tables[name]=dict(kept=(truth&dec).sum(0).tolist(),false=(~truth&dec).sum(0).tolist(),
                          lost=[i[truth[:,j]&~dec[:,j]].tolist() for j in (0,1)],
                          unsafe=[i[~truth[:,j]&dec[:,j]].tolist() for j in (0,1)],
                          exact=i[good].tolist(),swap=mask(swap&both),stable=mask(stable&both))
    diff=lambda z:z[:,1]-z[:,0]
    sign=lambda z:np.where(abs(z)<=1.e-9,0,np.sign(z))
    target=diff(obs);sg=sign(target);prod=sg[x]*sg[y]
    ranks={};missing=[]
    for k in ('old','joint'):
        a=np.array([p[k] if p[k] is not None else [np.nan]*2 for p in pred])
        h=diff(a);ok=np.isfinite(h);missing.extend(i[~ok].tolist())
        hit=sign(h)==sg;both=hit[x]&hit[y];valid=ok[x]&ok[y]
        err=(h[y]-h[x])-(target[y]-target[x])
        if gpu is not None and gpu.meta['enabled'] and ok.all():
            import torch
            gpu.check()
            with torch.no_grad():
                q=torch.as_tensor(np.stack([a,obs]),device='cuda',dtype=torch.float64)
                u=q[:,:,1]-q[:,:,0];e=u[0]-u[1];v=e.reshape(4,2,2)
                np.testing.assert_allclose((v[:,1]-v[:,0]).flatten().cpu().numpy(),err,atol=1e-12,rtol=0)
                np.testing.assert_array_equal((q[1]>=.05).cpu().numpy(),obs>=.05)
            gpu.check()
        ranks[k]=dict(reverse=mask((prod<0)&both),same=mask((prod>0)&both),ties=i[sign(h)==0].tolist(),
                      valid=int(valid.sum()),rmse=float(np.sqrt(np.mean(err[valid]**2))) if valid.any() else None)
    return dict(front=front_matrix(rows,truth),errors=errors_matrix(obs,pred,truth),safe=truth.sum(0).tolist(),truth=truth.tolist(),tables=tables,**groups,
                reverse=mask(prod<0),same=mask(prod>0),ties=mask(prod==0),ranks=ranks,missing=sorted(set(missing)))

def scalar(rows,pred):
    by={(r['family'],r['relief'],r['side'],r['variant']):r['i'] for r in rows}
    pairs=[[by[f,h,s,0],by[f,h,s,1]] for f in (0,1) for h in (0,1) for s in (1,-1)]
    truth=[];delta=[];methods={k:[] for k in ('allow','point','adaptive')}
    for r,p in zip(rows,pred,strict=True):
        u,a=[next(x for x in r['arms'] if x['arm']==k) for k in ('unbraked','advance')]
        truth.append([x['outcome']=='arrival' and all(v>=.05 for v in [*x['gap'],x['third']]) for x in [u,a]])
        delta.append(min(*a['gap'],a['third'])-min(*u['gap'],u['third']))
        methods['adaptive'].append([c['adaptive'] for c in p['control']])
        for k in ['point','allow']:
            def choose(ids):
                if p['components'] is None:return False
                return all(p['components'][j]-(p['margin'][j] if k=='allow' else 0.)>=.05 for j in ids)
            d=[choose([0,1,2,3]),choose([0,1,4,5])];assert d==p[k]
            methods[k].append(d)
    singles=[[i,j] for i,j in pairs if sum(truth[i])==sum(truth[j])==1]
    swap=[[i,j] for i,j in singles if truth[i]!=truth[j]]
    stable=[z for z in singles if z not in swap]
    tables={};safe=[sum(t[j] for t in truth) for j in [0,1]]
    for k,m in methods.items():
        exact=[i for i,t in enumerate(truth) if t==m[i]]
        lost=[[i for i,t in enumerate(truth) if t[j] and not m[i][j]] for j in [0,1]]
        unsafe=[[i for i,t in enumerate(truth) if not t[j] and m[i][j]] for j in [0,1]]
        tables[k]=dict(kept=[s-len(v) for s,v in zip(safe,lost)],false=list(map(len,unsafe)),lost=lost,unsafe=unsafe,
                       exact=exact,swap=[z for z in swap if all(i in exact for i in z)],
                       stable=[z for z in stable if all(i in exact for i in z)])
    def sign(x):return 1 if x>1.e-9 else -1 if x< -1.e-9 else 0
    ties=[pair for pair in pairs if any(sign(delta[i])==0 for i in pair)]
    same=[[i,j] for i,j in pairs if [i,j] not in ties and sign(delta[i])==sign(delta[j])]
    reverse=[z for z in pairs if z not in ties+same];ranks={};missing=set()
    for k in ('old','joint'):
        v={i:p[k][1]-p[k][0] for i,p in enumerate(pred) if p[k] is not None}
        missing.update(set(range(16))-v.keys())
        def count(group):return [pair for pair in group if all(i in v and sign(v[i])==sign(delta[i]) for i in pair)]
        sq=[((v[j]-delta[j])-(v[i]-delta[i]))**2 for i,j in pairs if i in v and j in v]
        ranks[k]=dict(reverse=count(reverse),same=count(same),ties=[i for i,u in v.items() if not sign(u)],
                      valid=len(sq),rmse=math.sqrt(math.fsum(sq)/len(sq)) if sq else None)
    return dict(front=front_scalar(rows,truth),errors=errors_scalar(rows,pred),safe=safe,truth=truth,tables=tables,swap=swap,stable=stable,families=sorted({rows[i]['family'] for i,j in swap}),
                reverse=reverse,same=same,ties=ties,ranks=ranks,missing=sorted(missing))

def gates(x):
    q=x['tables']['allow'];old=x['ranks']['old']['same'];new=x['ranks']['joint']['same']
    return dict(complete=not x['missing'],unique_support=len(x['families'])==2,
        unique_correct=bool(x['swap']) and x['swap']==q['swap'],zero=not any(q['false']),
        retention=all(s>0 and 10*n>=9*s for n,s in zip(q['kept'],x['safe'],strict=True)),
        same_support=bool(old),same_retained=bool(old) and all(pair in new for pair in old))

def front_matrix(rows,truth):
    starts=np.arange(16);x=starts[starts%8<4];y=x+4
    u=[r['arms'][3] for r in rows]
    g=np.array([a['gap']+[a['third']] for a in u])
    isolated=np.array([a['outcome']=='arrival' for a in u])&(g[:,0]<.05)&(g[:,1:]>=.05).all(1)
    gain=isolated[x]&truth[y,0]
    loss=truth[x,0]&~truth[y,0]
    return dict(gain=x[gain].tolist(),loss=x[loss].tolist(),families=np.unique(x[gain]//8).tolist(),
                delta=(g[y,:2]-g[x,:2]).tolist())

def front_scalar(rows,truth):
    index={(r['family'],r['side'],r['variant'],r['relief']):r['i'] for r in rows}
    gain=[];loss=[];families=set();delta=[]
    for r in rows:
        if r['relief']:continue
        i=r['i'];j=index[r['family'],r['side'],r['variant'],1]
        a,b=[next(v for v in rows[q]['arms'] if v['arm']=='unbraked') for q in (i,j)]
        if a['outcome']=='arrival' and a['gap'][0]<.05<=min(a['gap'][1],a['third']) and truth[j][0]:
            gain.append(i);families.add(r['family'])
        if truth[i][0] and not truth[j][0]:loss.append(i)
        delta.append([b['gap'][k]-a['gap'][k] for k in (0,1)])
    return dict(gain=gain,loss=loss,families=sorted(families),delta=delta)

def errors_matrix(obs,pred,truth):
    methods={}
    for name in ('geometry','old','joint'):
        if name=='geometry':
            feat=np.array([[v[0] for v in p['features']] if p['features'] is not None else [np.nan]*6 for p in pred])
            estimates=np.stack([feat[:,[0,1,j,j+1]].min(1) for j in (2,4)],axis=1)
        else:estimates=np.array([p[name] if p[name] is not None else [np.nan]*2 for p in pred])
        methods[name]=[]
        for sl in (slice(None),slice(0,8),slice(8,None)):
            e=np.abs(estimates[sl]-obs[sl]);a=e[np.isfinite(e)]
            methods[name].append(dict(n=int(len(a)),mae=float(a.mean()) if len(a) else None,
                peak=float(a.max()) if len(a) else None,false=int(((estimates[sl]>=.05)&(~truth[sl])).sum())))
    return methods

def errors_scalar(rows,pred):
    res={}
    for name in ('geometry','old','joint'):
        res[name]=[]
        for group in (None,0,1):
            errors=[];false=0
            for r,p in zip(rows,pred,strict=True):
                if group is not None and r['family']!=group:continue
                for j,arm in enumerate(['unbraked','advance']):
                    if name=='geometry':
                        if p['features'] is None:continue
                        value=min(p['features'][q][0] for q in ((0,1,2,3) if j==0 else (0,1,4,5)))
                    else:
                        if p[name] is None:continue
                        value=p[name][j]
                    a=next(k for k in r['arms'] if k['arm']==arm)
                    actual=min(*a['gap'],a['third'])
                    errors.append(abs(value-actual))
                    false+=int(value>=.05 and (actual<.05 or a["outcome"]!="arrival"))
            res[name].append(dict(n=len(errors),mae=math.fsum(errors)/len(errors) if errors else None,
                                  peak=max(errors,default=None),false=false))
    return res
