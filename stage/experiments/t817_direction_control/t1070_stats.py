"""Two independent recounts of pair support, rankings and exact permission sets. Units m."""
import math
import numpy as np

def vector(rows,pred,gpu=None):
    i=np.arange(64);x=i[i%4<2];y=x+2
    truth=np.array([[v['clear'] for v in r['arms'][3:1:-1]] for r in rows],bool)
    obs=np.array([[min(v['gap']+[v['third']]) for v in r['arms'][3:1:-1]] for r in rows])
    state=truth[:,1].astype(int)-truth[:,0]
    swap=state[x]*state[y]==-1;stable=state[x]*state[y]==1
    mask=lambda a:np.stack([x[a],y[a]],axis=1).tolist()
    groups=dict(swap=mask(swap),stable=mask(stable),families=np.unique(x[swap]//8%4).tolist())
    tables={}
    for name in ('allow','point','adaptive','calibrated','geo','prior_point'):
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
                u=q[:,:,1]-q[:,:,0];e=u[0]-u[1];v=e.reshape(-1,2,2)
                np.testing.assert_allclose((v[:,1]-v[:,0]).flatten().cpu().numpy(),err,atol=1e-12,rtol=0)
                np.testing.assert_array_equal((q[1]>=.05).cpu().numpy(),obs>=.05)
            gpu.check()
        ranks[k]=dict(reverse=mask((prod<0)&both),same=mask((prod>0)&both),ties=i[sign(h)==0].tolist(),
                      valid=int(valid.sum()),rmse=float(np.sqrt(np.mean(err[valid]**2))) if valid.any() else None)
    events=orientation_matrix(x,y,swap,prod,pred)
    return dict(events=events,safe=truth.sum(0).tolist(),truth=truth.tolist(),tables=tables,**groups,
                reverse=mask(prod<0),same=mask(prod>0),ties=mask(prod==0),ranks=ranks,missing=sorted(set(missing)))

def scalar(rows,pred):
    by={(r['family'],r['controller'],r['side'],r['variant']):r['i'] for r in rows}
    pairs=[[by[f,h,s,0],by[f,h,s,1]] for f in range(8) for h in (0,1) for s in (1,-1)]
    truth=[];delta=[];methods={k:[] for k in ('allow','point','adaptive','calibrated','geo','prior_point')}
    for r,p in zip(rows,pred,strict=True):
        u,a=[next(x for x in r['arms'] if x['arm']==k) for k in ('unbraked','advance')]
        truth.append([x['outcome']=='arrival' and all(v>=.05 for v in [*x['gap'],x['third']]) for x in [u,a]])
        delta.append(min(*a['gap'],a['third'])-min(*u['gap'],u['third']))
        for k in methods:
            def choose(ids):
                if p['components'] is None:return False
                if k=='geo':return all(p['features'][j][0]>=.05 for j in ids)
                if k=='calibrated':return all(p['components'][j]-p['buffer'][j]>.05+1e-12 for j in ids)
                if k=='point':return all(p['components'][j]>=.05 for j in ids)
                prev=p['reference'];vals=prev['components']
                if k=='allow':return all(vals[j]-prev['buffer'][j]>.05+1e-12 for j in ids)
                if k=='adaptive':return all(vals[j]-prev['margin'][j]>=.05 for j in ids)
                assert k=='prior_point'
                return all(vals[j]>=.05 for j in ids)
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
        missing.update(set(range(64))-v.keys())
        def count(group):return [pair for pair in group if all(i in v and sign(v[i])==sign(delta[i]) for i in pair)]
        sq=[((v[j]-delta[j])-(v[i]-delta[i]))**2 for i,j in pairs if i in v and j in v]
        ranks[k]=dict(reverse=count(reverse),same=count(same),ties=[i for i,u in v.items() if not sign(u)],
                      valid=len(sq),rmse=math.sqrt(math.fsum(sq)/len(sq)) if sq else None)
    events=orientation_scalar(pairs,swap,reverse,ties,pred)
    return dict(events=events,safe=safe,truth=truth,tables=tables,swap=swap,stable=stable,families=sorted({rows[i]['family']%4 for i,j in swap}),
                reverse=reverse,same=same,ties=ties,ranks=ranks,missing=sorted(missing))

def orientation_matrix(x,y,swap,prod,pred):
    sets=np.asarray([v['calibrated'] for v in pred],int)
    st=sets[:,1]-sets[:,0]
    d=np.array([v['joint'][1]-v['joint'][0] if v['joint'] is not None else 0. for v in pred])
    sg=np.where(abs(d)<=1e-9,0,np.sign(d))
    out={}
    for k,m,t,z in [('swap',np.ones(len(x),bool),swap,st[x]*st[y]<0),('reverse',prod!=0,prod<0,sg[x]*sg[y]<0)]:
        def cells(bins):
            return [[int(np.sum(m&(bins==a)&t)),int(np.sum(m&(bins==a)&~t))] for a in np.unique(bins)]
        side=cells(x%2);ctrl=cells((x//4)%2);cross=cells((x%2)+2*((x//4)%2))
        out[k]=dict(side=side,ctrl=ctrl,cross=cross,ceiling=sum(map(max,side)),joint_ceiling=sum(map(max,cross)),
            correct=int(np.sum(m&(t==z))),n=int(m.sum()),false=int((m&~t&z).sum()),miss=int((m&t&~z).sum()))
    return out
def orientation_scalar(pairs,swap,reverse,ties,pred):
    out={}
    for name,events in [('reverse',reverse),('swap',swap)]:
        sides=[[0,0] for i in range(2)];ctrl=[[0,0] for i in range(2)];both=[[0,0] for i in range(4)]
        false=miss=ok=0
        for pair in pairs:
            if name=='reverse' and pair in ties:continue
            i,j=pair;actual=pair in events
            if name=='swap':
                a,b=[pred[t]['calibrated'] for t in pair];yes=sum(a)==sum(b)==1 and a!=b
            else:
                a,b=[pred[t]['joint'] for t in pair]
                yes=a is not None and b is not None and abs(a[0]-a[1])>1e-9 and abs(b[0]-b[1])>1e-9 and (a[0]>a[1])!=(b[0]>b[1])
            false+=int(yes and not actual);miss+=int(actual and not yes);ok+=int(actual==yes)
            h=(i%8>=4);r=i%2
            for cell in [sides[r],ctrl[int(h)],both[2*int(h)+r]]:cell[int(not actual)]+=1
        out[name]=dict(side=sides,ctrl=ctrl,cross=both,ceiling=sum(max(v) for v in sides),joint_ceiling=sum(max(v) for v in both),
             correct=ok,n=ok+miss+false,false=false,miss=miss)
    return out
def gates(x):
    q=x['tables']['calibrated'];old=x['tables']['allow']
    def beats(k):
        z=x['events'][k]
        return all(min(row)>0 for row in z['side']) and z['correct']>z['ceiling']
    return dict(complete=not x['missing'],unique_support=len(x['families'])>=2 and all(c[0]>0 for c in x['events']['swap']['side']),
        unique_correct=bool(x['swap']) and q['swap']==x['swap'],zero=not any(q['false']),
        retention=all(s>0 and 10*n>=9*s for n,s in zip(q['kept'],x['safe'],strict=True)),
        mirror_reverse=beats('reverse'),mirror_swap=beats('swap'))
def improved(x):
    a=x['tables']['calibrated'];b=x['tables']['allow']
    return (all(p>=q for p,q in zip(a['kept'],b['kept'])) and sum(a['kept'])>sum(b['kept'])
           and all(p<=q for p,q in zip(a['false'],b['false'])))
