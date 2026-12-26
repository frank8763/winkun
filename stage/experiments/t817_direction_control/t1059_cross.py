"""T1059. Exact set prediction and clearance ranking have distinct endpoints."""
import math
import numpy as np
from t1057_risk import predict
from t1035_risk import confirm

def package(pred):
    p=[];q=[]
    for r,x in zip(pred['update'],pred['split']):
        v=x['components']
        ok=v is not None and r['late'] is not None
        p.append(dict(late=r['late'] if ok else None))
        q.append(dict(late=dict(joint=x['joint'],hit=[0.,0.],breach=0.,history=v[:2],free=[v[2:4],v[4:]]) if ok else None))
    return dict(base=p,update=q,used=pred['used'])

def vector(rows,pred):
    i=np.arange(64)
    good=np.array([[a['clear'] for a in r['arms'][3:1:-1]] for r in rows],bool)
    state=good[:,1].astype(int)-good[:,0]
    methods={k:np.array([[b[k] for b in v] for v in pred['controls']],bool) for k in ['raw','adaptive']}
    methods.update({k:np.array([z[k] for z in pred['split']],bool) for k in ['geometry','point','allow']})
    group=dict(all=i>=0,positive=i%2==0,negative=i%2==1,slower=i%4<2,faster=i%4>=2,
               onlyU=state==-1,onlyA=state==1,neither=~good.any(1),both=good.all(1))
    pair={'rear':(i[i&2==0],2),'front':(i[i&4==0],4),'joint':(i[i%8<2],6),'opposed':(i[i%8//2==1],6)}
    table={};flips={};totals={}
    for name,(x,bit) in pair.items():
        y=x^bit
        flips[name]={}
        for kind,z in [('swap',-1),('stable',1)]:
            a=x[state[x]*state[y]==z];b=a^bit
            pairs=np.column_stack([a,b])
            by={}
            for k,m in methods.items():
                hit=(m==good).all(1)
                by[k]=pairs[hit[a]&hit[b]].tolist()
            flips[name][kind]=dict(pairs=pairs.tolist(),layouts=np.unique(a//8).tolist(),correct=by)
    for name,m in methods.items():
        table[name]={}
        for title,mask in group.items():
            val=mask[:,None]
            table[name][title]=dict(n=int(mask.sum()),safe=(good&val).sum(0).tolist(),
                keep=(good&m&val).sum(0).tolist(),false=(~good&m&val).sum(0).tolist(),
                exact=int((mask&(m==good).all(1)).sum()))
        totals[name]=dict(unsafe=[i[~good[:,j]&m[:,j]].tolist() for j in range(2)],
            lost=[i[good[:,j]&~m[:,j]].tolist() for j in range(2)])
    return dict(groups=table,pairs=flips,errors=totals,missing=[i for i,z in enumerate(pred['split']) if z['joint'] is None])

def scalar(rows,pred,features,model):
    decisions={k:[] for k in ('geometry','point','allow','adaptive','raw')}
    groups={k:[] for k in ('all','positive','negative','slower','faster','onlyU','onlyA','neither','both')}
    truth=[];missing=[];lookup={}
    for r in rows:
        i=r['i'];lookup[r['family'],r['side'],r['variant']]=i
        u,a=[next(x for x in r['arms'] if x['arm']==k) for k in ['unbraked','advance']]
        c=[v['outcome']=='arrival' and all(g>=.05 for g in v['gap']) for v in (u,a)]
        truth.append(c)
        for key in ['all','negative' if r['side']==-1 else 'positive',
                    'slower' if r['variant'] in (0,2) else 'faster',
                    ('neither','onlyU','onlyA','both')[int(c[0])+2*int(c[1])]]:
            groups[key].append(i)
        x=features[i]['cold']['trajectory']
        s=predict(x,model,True)
        z=pred['split'][i]
        confirm(s,{k:z[k] for k in s})
        if not x:missing.append(i)
        for k in ('raw','adaptive'):decisions[k].append([v[k] for v in pred['controls'][i]])
        for key in ('geometry','point','allow'):
            def permitted(ids):
                if x is None:return False
                for j in ids:
                    if key=='geometry':value=x[j][0]
                    else:value=s['components'][j]-(s['margin'][j] if key=='allow' else 0.)
                    if value<.05:return False
                return True
            arm=[permitted(ids) for ids in [(0,1,2,3),(0,1,4,5)]]
            assert z[key]==arm
            decisions[key].append(arm)
    table={};totals={}
    for k,d in decisions.items():
        table[k]={}
        for g,ids in groups.items():
            table[k][g]=dict(n=len(ids),safe=[sum(truth[i][j] for i in ids) for j in (0,1)],
                keep=[sum(truth[i][j] and d[i][j] for i in ids) for j in (0,1)],
                false=[sum(not truth[i][j] and d[i][j] for i in ids) for j in (0,1)],
                exact=sum(d[i]==truth[i] for i in ids))
        totals[k]=dict(unsafe=[[i for i,v in enumerate(d) if v[j] and not truth[i][j]] for j in (0,1)],
                       lost=[[i for i,v in enumerate(d) if not v[j] and truth[i][j]] for j in (0,1)])
    flips={}
    for group,choices in [('rear',[(0,1),(2,3)]),('front',[(0,2),(1,3)]),('joint',[(0,3)]),('opposed',[(1,2)])]:
        flips[group]={}
        for kind in ['swap','stable']:
            pairs=[]
            for f in range(8):
                for side in (1,-1):
                    for a,b in choices:
                        i,j=lookup[f,side,a],lookup[f,side,b]
                        if sum(truth[i])==sum(truth[j])==1 and (truth[i]==truth[j])==(kind=='stable'):
                            pairs.append([i,j])
            pairs.sort()
            by={k:[[i,j] for i,j in pairs if d[i]==truth[i] and d[j]==truth[j]] for k,d in decisions.items()}
            flips[group][kind]=dict(pairs=pairs,layouts=sorted({rows[i]['family'] for i,j in pairs}),correct=by)
    return dict(groups=table,pairs=flips,errors=totals,missing=missing)

def gates(cross,compare):
    u=cross['groups']['allow']['all'];r=cross['pairs']['rear']['swap']
    p=compare['pairs']['rear'];a=p['base'];b=p['update']
    return dict(complete=not cross['missing'] and not compare['meta']['missing'],
        zero=not any(u['false']),retention=all(s>0 and n>=.9*s for n,s in zip(u['keep'],u['safe'])),
        unique_support=len(r['layouts'])>=2,unique_correct=bool(r['pairs']) and len(r['correct']['allow'])==len(r['pairs']),
        rank_support=p['reverse']>0,rank_reverse=b['reverse_both']>=a['reverse_both'],
        rank_same=b['same_both']>=a['same_both'],rank_rmse=b['rmse'] is not None and b['rmse']<=a['rmse'])
