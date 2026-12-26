"""Fixed decision, paired and coverage measures for panel G. No fitting."""
import numpy as np,math
EPS=1e-12
N=192
METHODS=('split','mlp','joint','independent')
def panels():
    return {'all':list(range(N)),**{name:[i for i in range(N) if (i//stride)%2==v] for stride,labels in [(8,['original','alternate']),(16,['standard','shift'])] for v,name in enumerate(labels)},
        **{f'cell{q}{j}':[i for i in range(N) if (i//8)%2==q and (i//16)%2==j] for q in range(2) for j in range(2)}}
def error(p,y,cold):
    if cold:
        e=[float(u)-float(v) for u,v in zip(p,y,strict=True)]
        return math.fsum(map(abs,e))/len(e),math.sqrt(math.fsum(t*t for t in e)/len(e))
    return float(np.mean(abs(p-y))),float(np.mean((p-y)**2)**.5)
def paired(num,den,cold):
    # Averages retain variable numbers of valid direction labels per layout.
    n=num.reshape(-1,4).sum(1);d=den.reshape(-1,4).sum(1)
    ids=np.random.default_rng(2026121625).integers(0,48,(2000,48))
    if cold:
        cnt=np.stack([np.bincount(z,minlength=48) for z in ids])
        a=cnt@n;b=cnt@d
    else:a=n[ids].sum(1);b=d[ids].sum(1)
    assert np.min(b)>0
    return dict(delta=float(n.sum()/d.sum()),ci=np.quantile(a/b,[.025,.975]).tolist())
def scoring(rows,pred,law,missing,cold):
    y=np.array([r['cost'][0]-r['cost'][1] for r in rows])
    active=(abs(y)>=.01)&(np.array([r['prefix'] for r in rows])>=.05)
    lo=np.array([r['safe']==[True,False] for r in rows]);hi=np.array([r['safe']==[False,True] for r in rows])
    center=np.array([r['center'] for r in rows])
    sets={'active':active,'small':active&(y<0),'large':active&(y>0),'low':lo,'low_nominal':lo&center,
          'unique':lo&~center,'high':hi}
    methods={};scores={};success={}
    for k,p in pred.items():
        assert len(p)==N
        conf=abs(2*law['p' if k=='joint' else 'ind']-1) if k in ('joint','independent') else abs(p)
        conf=np.round(conf,12);conf[missing]=-1
        methods[k]=conf
        hit={}
        for name,group in sets.items():
            want=(-np.ones(N) if name in ['low','low_nominal','unique'] else np.ones(N) if name=='high' else np.sign(y))
            hit[name]=p*want>EPS
        success[k]=hit
    for tag,indices in panels().items():
        ix=np.array(indices);z={}
        for k,p in pred.items():
            conf=methods[k];valid=success[k]
            if cold:keep=sorted(indices,key=lambda i:(-float(conf[i]),i))[:len(ix)*9//10]
            else:keep=ix[np.lexsort((ix,-conf[ix]))[:len(ix)*9//10]].tolist()
            selected=np.zeros(N,bool);selected[keep]=True
            mae,rms=error(p[ix],y[ix],cold)
            info=dict(mae=mae,rmse=rms,kept=sorted(keep),n=len(ix),abstain=sorted(set(indices)-set(keep)))
            for name,group in sets.items():
                ids=ix[group[ix]];take=ids[selected[ids]];hit=valid[name]
                def count(idx):
                    ties=idx[abs(p[idx])<=EPS];wrong=idx[(abs(p[idx])>EPS)&(~hit[idx])]
                    return dict(n=len(idx),hit=int(hit[idx].sum()),miss=wrong.tolist(),ties=ties.tolist())
                info[name]=dict(full=count(ids),accepted=count(take),abstained=ids[~selected[ids]].tolist())
            if k in ['joint','independent']:
                prob=law['p' if k=='joint' else 'ind'];j=ix[active[ix]]
                info['brier']=float(np.mean((prob[j]-(y[j]>0))**2)) if len(j) else None
                info['variance']=float(law['var' if k=='joint' else 'indvar'][ix].mean())
            z[k]=info
        cover=(law['lo'][ix]<=y[ix])&(law['hi'][ix]>=y[ix])
        z['interval']=dict(covered=int(cover.sum()),n=len(ix),width=float(np.mean(law['hi'][ix]-law['lo'][ix])))
        scores[tag]=z
    pairs={}
    for side,j in [('front',0),('rear',1)]:
        sub=pairs[side]={}
        for label,combos in [('primary',[(0,2),(1,3),(0,1),(2,3)]),('speed',[(0,1),(2,3)]),('distance',[(0,2),(1,3)]),('conflict',[(1,2)])]:
            for typ in ('reverse','same'):
                pair=[(4*f+a,4*f+b) for f in range(j,48,2) for a,b in combos
                      if active[4*f+a] and active[4*f+b] and ((y[4*f+a]*y[4*f+b]<0)==(typ=='reverse'))]
                sub[label+'_'+typ]=dict(n=len(pair),layouts=len(set(a//4 for a,b in pair)),indices=pair)
                q=sub[label+'_'+typ]
                for k in METHODS:
                    good=success[k]['active']
                    q[k]=sum(int(good[a] and good[b]) for a,b in pair)
                q['kept']=sum(int(all(success[k]['active'][i] for k in ('split','joint') for i in (a,b))) for a,b in pair)
    result=dict(scores=scores,pairs=pairs,missing=missing)
    result['vs']={k:paired(abs(pred['joint']-y)-abs(pred[k]-y),np.ones(N),cold) for k in ['split','mlp']}
    diff=(law['p']-(y>0))**2-(law['ind']-(y>0))**2
    result['vs']['brier']=paired(diff*active,active.astype(float),cold)
    return result
def gate(data):
    clean=data['clean'];noisy=data['noise'];a=clean['scores']['all'];j=a['joint'];o=a['split'];u=clean['vs']
    def failures(m,k):
        z=m[k]['full'];return set(z['miss']+z['ties'])
    def retained(group):
        b=group['joint'];c=group['split']
        return b['active']['full']['hit']>=c['active']['full']['hit'] and failures(b,'unique')<=failures(c,'unique')
    def rate(z):
        q=z['active']['accepted'];return 1-q['hit']/q['n'] if q['n'] else 1.
    p=clean['pairs'];b=p['rear']['speed_reverse']
    groups=[clean['scores'][k] for k in ('alternate','shift')]+[noisy['scores']['all']]
    return dict(complete=not clean['missing'] and not noisy['missing'],
        probability=u['brier']['ci'][1]<0,
        selective=rate(j)<min(rate(o),rate(a['independent'])) and rate(j)<=rate(a['mlp']) and len(j['unique']['abstained'])<=len(o['unique']['abstained']),
        average=u['mlp']['ci'][1]<0 and u['split']['delta']<=0 and j['rmse']<=o['rmse'] and j['active']['full']['hit']>=o['active']['full']['hit'],
        pairs=b['layouts']>=6 and b['joint']>b['split'] and b['joint']>=b['mlp'] and all(p[h][k]['joint']>=p[h][k]['split'] for h,k in [('front','primary_reverse'),('front','primary_same'),('rear','primary_same')]),
        safety=all(failures(j,k)<=failures(o,k) for k in ['small','low','high','unique']) and all(j[k]['full']['n']>=4 for k in ['low','high','unique']),
        transfer=all(retained(z) for z in groups),
        interval=all(z['interval']['covered']>=.85*z['interval']['n'] for z in [a,*groups]))

