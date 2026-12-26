"""Cold audit from uncombined forecasts, action outcomes and the scalar calibration."""
import math,statistics
import numpy as np
from t1053_uncertainty import inference
from t1035_risk import confirm
def verify(rows,pred,old,cal,guard):
    def sign(d):return 1 if d>1e-9 else -1 if d< -1e-9 else 0
    def points(v):
        if v is None:return [0.,0.]
        return [min(list(v['history'])+([0.] if v['hit'][j]>=.5 else v['free'][j])) for j in [0,1]]
    lookup={};safe=[];obs=[];valid=[];ua=[];used=[]
    methods=('raw','legacy','matched','adaptive')
    decisions={k:[] for k in methods};direction={'base':[],'update':[]}
    margin=[[],[]]
    groups={k:[] for k in ['all','positive','negative','slower','faster']}
    for i,row in enumerate(rows):
        assert row['i']==i
        lookup[row['family'],row['variant'],row['side']]=i
        arm={v['arm']:v for v in row['arms']}
        u,a=arm['unbraked'],arm['advance'];ua.append([u,a])
        safe.append([v['outcome']=='arrival' and min(v['gap'])>=.05 for v in [u,a]])
        obs.append(min(a['gap'])-min(u['gap']))
        v=pred['update'][i]['late'];ok=bool(v and u['future'] and a['future'])
        valid.append(ok)
        if ok and pred['used'][i]:used.append(i)
        groups['all'].append(i);groups['positive' if row['side']==1 else 'negative'].append(i)
        groups['slower' if row['variant'] in (0,2) else 'faster'].append(i)
        for k in direction:
            w=points(pred[k][i]['late'])
            direction[k].append(sign(w[1]-w[0]) if ok else 0)
        check=inference(v,cal,True);confirm(check,pred['controls'][i])
        for k in decisions:decisions[k].append([])
        for j,x in enumerate(points(v)):
            good=ok and v['breach']<.5 and v['hit'][j]<.5
            s=check[j]['s']
            flags=dict(raw=good and x>=.05,legacy=good and x-pred['q']>=.05,
                       matched=good and x>.05+cal['fixed'][j]+1.e-12,
                       adaptive=good and x>.05+cal['coef'][j]*s+1.e-12)
            if flags['raw']:margin[j].append(cal['coef'][j]*s*1000)
            for k in methods:
                decisions[k][i].append(flags[k])
                if ok:assert flags[k]==(check[j][k] if k!='legacy' else pred['bounded'][i]['allow'][j])
    assert len(lookup)==64 and used==old['meta']['used']
    permission={}
    for k,permit in decisions.items():
        permission[k]={}
        for group,ids in groups.items():
            summary=[]
            for j in range(2):
                eligible=[i for i in ids if safe[i][j]]
                wrong=[i for i in ids if not safe[i][j] and permit[i][j]]
                summary.append(dict(safe=len(eligible),keep=[i for i in eligible if permit[i][j]],unsafe=wrong,
                    contact=[i for i in wrong if ua[i][j]['outcome']=='collision'],
                    front=[i for i in wrong if ua[i][j]['gap'][0]<.05],rear=[i for i in wrong if ua[i][j]['gap'][1]<.05]))
            permission[k][group]=summary
    pair={k:dict(slow=[],layouts=[],positive=0,base=[],update=[]) for k in ['reverse','same','material','tie','exclusive']}
    for method in methods:pair['exclusive'][method]=[]
    def advantage(v):return int(v[1])-int(v[0])
    count=0
    for family in range(8):
        for f in (0,2):
            for side in (1,-1):
                i=lookup[family,f,side];l=lookup[family,f+1,side]
                if not(valid[i] and valid[l]):continue
                count+=1
                a,b=sign(obs[i]),sign(obs[l])
                kinds=['tie' if not (a and b) else ('same' if a==b else 'reverse')]
                if 'reverse' in kinds and min(abs(obs[i]),abs(obs[l]))>.001:kinds.append('material')
                if advantage(safe[i])*advantage(safe[l])==-1:kinds.append('exclusive')
                for k in kinds:
                    part=pair[k];part['slow'].append(i)
                    if family not in part['layouts']:part['layouts'].append(family)
                    if side==1:part['positive']+=1
                    for tag,d in direction.items():
                        if d[i]==a and d[l]==b:part[tag].append(i)
                    if k=='exclusive':
                        for tag,d in decisions.items():
                            if all(advantage(d[h])==advantage(safe[h]) for h in (i,l)):part[tag].append(i)
    # Resample intact layout counts, then recompute the ratio, including empty draws.
    rng=np.random.default_rng(1048)
    blocks=[rng.integers(a,b,(10000,b-a)).tolist() for a,b in [(0,2),(2,4),(4,8)]]
    counts={}
    for k in ['truth',*methods]:
        counts[k]=[]
        for f in range(8):
            v=[sum(safe[i][j] and (k=='truth' or decisions[k][i][j]) for i,r in enumerate(rows) if r['family']==f) for j in (0,1)]
            counts[k].append(v+[sum(v)])
    draws={k:[[],[],[]] for k in ('matched','legacy','raw')}
    for n in range(10000):
        if not n%500:guard()
        group=blocks[0][n]+blocks[1][n]+blocks[2][n]
        for j in range(3):
            den=sum(counts['truth'][f][j] for f in group)
            if not den:continue
            num=sum(counts['adaptive'][f][j] for f in group)
            for k,x in draws.items():x[j].append(100*(num-sum(counts[k][f][j] for f in group))/den)
    def limits(x):
        x.sort()
        def quant(p):
            h=(len(x)-1)*p;i=math.floor(h)
            return x[i]+(h-i)*(x[math.ceil(h)]-x[i])
        return dict(empty=10000-len(x),bounds=[quant(.025),quant(.975)] if x else None)
    ci={k:[limits(x) for x in draws[k]] for k in draws}
    u=permission['adaptive']['all'];b=permission['matched']['all']
    diff=[len(u[j]['keep'])-len(b[j]['keep']) for j in range(2)]
    enough=sum(valid)>=61 and len(used)>=61 and count>=30
    g=dict(coverage=enough,safe_support=min(v['safe'] for v in u)>=8,zero=sum(len(v['unsafe']) for v in u)==0,
           retention=all(v['safe']>0 and len(v['keep'])/v['safe']>=.9 for v in u),no_drop=min(diff)>=0,extra=max(diff)>0,
           no_new=not any(i not in b[j]['unsafe'] for j in (0,1) for i in u[j]['unsafe']))
    rev=pair['reverse'];same=pair['same'];r=old['pairs']['rear']
    def improved(j):
        b,u=[r[k]['by_side'][j] for k in ['base','update']]
        return None not in (b,u) and b>u
    h=dict(coverage=enough,layouts=len(rev['layouts'])>=3,count=len(rev['slow'])>=4,
           sides={rows[i]['side'] for i in rev['slow']}=={-1,1},same_support=len(same['slow'])>=8,
           reverse_rate=bool(rev['slow']) and len(rev['update'])/len(rev['slow'])>=.75,
           reverse_gain=len(rev['base'])<len(rev['update']),same=len(same['base'])<=len(same['update']),
           both_rmse=improved(0) and improved(1),interval=bool(old['bootstrap']['bounds'] and old['bootstrap']['bounds'][0]>0),
           non_ties=len(old['models']['update']['right'])>=len(old['models']['base']['right']),
           ties=len(old['models']['update']['ties'])>=len(old['models']['base']['ties']))
    return dict(permission=permission,pairs=pair,margin_mm=[[min(v),statistics.median(v),max(v)] if v else None for v in margin],
                retention_gates=g,reversal_gates=h,interval_pp=ci)
