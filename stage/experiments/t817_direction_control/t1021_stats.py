"""Locked paired endpoints. Fitted probes never see IDs, future geometry or neighbors."""
import math
from statistics import median
import numpy as np
from t1007_model import EPS,N

def sign(x):
    return int(float(x)>EPS)-int(float(x)<-EPS)

def quant(xs,q,cold):
    if not len(xs):return None
    if not cold:return float(np.quantile(xs,q))
    v=sorted(map(float,xs));i=(len(v)-1)*q;k=math.floor(i)
    return v[k]+(i-k)*(v[math.ceil(i)]-v[k])

def errors(v,cold):
    if not len(v):return {}
    xs=list(map(abs,map(float,v)))
    if cold:
        mae=math.fsum(xs)/len(xs);rms=math.sqrt(math.fsum(z*z for z in xs)/len(xs))
    else:mae=float(np.mean(xs));rms=float(np.sqrt(np.mean(np.square(xs))))
    return dict(mae=mae,rmse=rms,p50=quant(xs,.5,cold),p95=quant(xs,.95,cold),maximum=max(xs))

def paired(err,ref,inds,cold):
    a=(np.abs(err[inds])-np.abs(ref[inds])).reshape(-1,4)
    draws=np.random.default_rng(2026121621).integers(0,len(a),(2000,len(a)))
    if cold:
        means=np.array([math.fsum(row)/4 for row in a])
        replicates=np.stack([np.bincount(row,minlength=len(a)) for row in draws])@means/len(a)
        leave=[math.fsum(v for k,v in enumerate(means) if k!=i)/(len(means)-1) for i in range(len(means))]
    else:
        means=a.mean(1);replicates=means[draws].mean(1)
        leave=(means.sum()-means)/(len(means)-1)
    return dict(delta=float(means.mean()),ci=[quant(replicates,q,cold) for q in (.025,.975)],
                leave_out=[float(min(leave)),float(max(leave))],layouts=len(a))

def pairs(test,truth,cold):
    out=[]
    for i in range(N):
        f,k=divmod(i,4);side=f%2;dim=k//2
        if cold:
            a=4*f+(k%2)*(1+dim);b=a+2-dim
        else:a,b=[4*f+j for j in ((0,2),(1,3),(0,1),(2,3))[k]]
        left,right=test[a],test[b]
        if cold:
            changed=any((u==side)!=(v==side) for aa,bb in zip(left['ids'][1:5],right['ids'][1:5],strict=True)
                        for u,v in zip(aa,bb,strict=True))
            code=math.prod(int(truth[x]>=.01)-int(truth[x]<=-.01) for x in (a,b)) if min(left['prefix'],right['prefix'])>=.05 else 0
            group={-1:'reverse',1:'same',0:'weak'}[code]
        else:
            changed=bool(((np.array(left['ids'])[1:5]==side)^(np.array(right['ids'])[1:5]==side)).any())
            valid=min(abs(truth[a]),abs(truth[b]))>=.01 and min(left['prefix'],right['prefix'])>=.05
            group=('reverse' if truth[a]*truth[b]<0 else 'same') if valid else 'weak'
        out.append(dict(edge=i,family=f,side=('front','rear')[side],factor=('distance','speed')[dim],a=a,b=b,switched=changed,
                        group=group,target=float((truth[b]-truth[a])*.5)))
    return out

def pair_report(sub,truth,by,cold):
    r=dict(n=len(sub),layouts=len({e['family'] for e in sub}),ids=[e['edge'] for e in sub],
           far_small=sum(truth[e['a']]<-EPS for e in sub),near_large=sum(truth[e['b']]>EPS for e in sub))
    if not sub:return r
    y=[e['target'] for e in sub]
    r['truth']=quant(list(map(abs,y)),.5,cold)
    r['shortcut_both']=sum(truth[e['a']]<-EPS and truth[e['b']]>EPS for e in sub)
    r['fixed_small']=sum(max(truth[e['a']],truth[e['b']])<-EPS for e in sub)
    r['fixed_large']=sum(min(truth[e['a']],truth[e['b']])>EPS for e in sub)
    success={}
    for name,p in by.items():
        if cold:
            pred=[float(p[e['b']]-p[e['a']])*.5 for e in sub]
            both=[e['edge'] for e in sub if all(sign(p[j])!=0 and sign(p[j])==sign(truth[j]) for j in (e['a'],e['b']))]
        else:
            ix=np.array([[q['a'],q['b']] for q in sub])
            pred=(np.diff(p[ix],axis=1).ravel()/2).tolist()
            good=np.all((np.abs(p[ix])>EPS)&(np.abs(truth[ix])>EPS)&(p[ix]*truth[ix]>0),axis=1)
            both=[e['edge'] for e,ok in zip(sub,good) if ok]
        success[name]=set(both)
        amp=quant([abs(v) for v in pred],.5,cold)
        delta=[x-t for x,t in zip(pred,y)]
        sse=np.bincount([e['family'] for e in sub],weights=np.square(delta),minlength=48)
        r[name]=dict(both=len(both),correct_order=sum(int(sign(x)*sign(t)>0) for x,t in zip(pred,y)),
          ties=sum(int(sign(x)==0) for x in pred),near_zero=sum(int(abs(x)<.01*abs(t)) for x,t in zip(pred,y) if abs(t)>EPS),
          zero_target=sum(int(abs(t)<=EPS) for t in y),median=amp,ratio=amp/r['truth'] if r['truth']>EPS else None,
          max_layout_share=float(max(sse)/sum(sse)) if sum(sse)>EPS else None,**errors(delta,cold))
    for k in ('direct','T998','sorted','mlp','split'):
        old,new=success[k],success['response']
        r['vs_'+k]=dict(kept=sorted(old&new),lost=sorted(old-new),gained=sorted(new-old))
    return r

def describe(test,truth,by,inds,cold):
    res={'n':len(inds),'arms':{},'vs':{}}
    ix=np.array(inds,dtype=int);active=[i for i in inds if abs(truth[i])>=.01 and test[i]['prefix']>=.05]
    groups=dict(active=active,small=[i for i in active if truth[i]<0],large=[i for i in active if truth[i]>0],
        low_only=[i for i in inds if test[i]['safe']==[True,False]],
        high_only=[i for i in inds if test[i]['safe']==[False,True]])
    groups['low_center_safe']=[i for i in groups['low_only'] if test[i]['center']]
    groups['low_alone']=[i for i in groups['low_only'] if not test[i]['center']]
    res['fixed']={'small':len(groups['small']),'large':len(groups['large']),'total':len(active)}
    for name,p in by.items():
        err=p[ix]-truth[ix]
        sse=np.square(err).reshape(-1,4).sum(1)
        a=dict(**errors(err,cold),ties=sum(sign(p[i])==0 for i in inds),
               max_layout_share=float(max(sse)/sum(sse)) if sum(sse)>EPS else None)
        for key,ii in groups.items():
            expected=lambda i: -1 if key.startswith('low') else 1 if key.startswith('high') else sign(truth[i])
            good=[i for i in ii if sign(p[i])==expected(i)]
            wrong=[i for i in ii if sign(p[i])==-expected(i)]
            ties=[i for i in ii if not sign(p[i])]
            assert len(good)+len(wrong)+len(ties)==len(ii)
            a[key]=dict(n=len(ii),correct=len(good),wrong=len(wrong),ties=len(ties))
            if key.startswith('low'):a[key].update(misses=wrong,tied=ties)
        res['arms'][name]=a
    for name in ('direct','speed_only','sorted','no_motion','T998','mlp','split','matched'):
        res['vs'][name]=paired(by['response']-truth,by[name]-truth,ix,cold)
    return res

def gap_stats(test,raw,cold):
    actual=np.array([row['gaps'] for row in test]);out={}
    for name in ('response','split','no_motion','speed_only','sorted'):
        g=np.array(raw[name]).reshape(N,2,2)
        obs=np.sort(actual,2) if name=='sorted' else actual
        rows={}
        for col,key in enumerate(('first','second') if name=='sorted' else ('front','rear')):
            rows[key]=errors((g[:,:,col]-obs[:,:,col]).ravel(),cold)
        if name=='sorted':rows['crossed']=int((g[:,:,0]>g[:,:,1]).sum())
        else:
            identity=g.argmin(2)==actual.argmin(2)
            rows['limiter_correct']=int(identity.sum());rows['both_limiters']=int(identity.all(1).sum())
        out[name]=rows
    return out

def speed_stats(test,by):
    full=[];low=[]
    for i,row in enumerate(test):
        c,a,b=row['speed_windows']
        if not any(v is None for v in (c,a,b)):
            assert max(abs(c[0]-x[0]) for x in (a,b))<1e-10
            full.append(dict(i=i,down=a[1]<c[0]-1e-10,up=b[1]>c[0]+1e-10,
                             ordered=a[1]<c[1]-1e-10 and c[1]<b[1]-1e-10))
        if row['safe']==[True,False]:
            low.append(dict(i=i,key=row['key'],center=row['center'],speed=[c,a,b],cost=row['cost'],gaps=row['gaps'],
                            prediction={k:float(v[i]) for k,v in by.items()}))
    return dict(full=len(full),missing=N-len(full),down=sum(x['down'] for x in full),up=sum(x['up'] for x in full),
                down_up=sum(x['down'] and x['up'] for x in full),ordered=sum(x['ordered'] for x in full),low=low)

def evaluate(test,by,raw,cold,guard):
    assert [row['index'] for row in test]==list(range(N))
    truth=np.array([float(x['cost'][0])-float(x['cost'][1]) for x in test])
    edges=pairs(test,truth,cold)
    out={'sides':{},'start':{},'speed':speed_stats(test,by),'gaps':gap_stats(test,raw,cold)}
    gate={};out['gate']=gate
    for sub in ('all',):
        guard()
        inds=list(range(N))
        out['start'][sub]=describe(test,truth,by,inds,cold)
    total=out['start']['all'];arms=total['arms'];low=arms['response']['low_only']
    gate['rmse']=arms['response']['rmse']<min(arms[k]['rmse'] for k in ('direct','speed_only','sorted','mlp'))
    gate['paired_mae']=all(total['vs'][k]['ci'][1]<0 for k in ('direct','sorted','speed_only','mlp'))
    gate['low']=low['n']>=4 and 4*low['correct']>=3*low['n'] and low['correct']>=max(arms[k]['low_only']['correct'] for k in ('direct','mlp'))
    gate['complete']=out['speed']['missing']==0 and not any(row['feature'] is None for row in test)
    for side in ('front','rear'):
        guard();groups={};out['sides'][side]=groups
        for group in ('reverse','same','weak'):
            subset=[e for e in edges if e['side']==side and e['group']==group]
            for part in ('all','unswitched','switched'):
                if part!='all' and group=='weak':continue
                sub=[e for e in subset if part=='all' or (part in ('unswitched','switched') and e['switched']==(part=='switched'))]
                info=pair_report(sub,truth,by,cold)
                col=3 if side=='front' else 8
                diffs=[];other=[];time=[];dist=[]
                for e in sub:
                    a,b=[test[e[k]]['feature'] for k in ('a','b')]
                    if a is None or b is None:continue
                    diffs.append(abs(a[col]-b[col]));other.append(abs(a[11-col]-b[11-col]))
                    time.append(a[col+1]-b[col+1]);dist.append(a[col-1]-b[col-1])
                info['motion']=dict(defined=len(diffs),median=quant(diffs,.5,cold),p95=quant(diffs,.95,cold),
                                    other_p95=quant(other,.95,cold),distance=quant(dist,.5,cold),time=quant(time,.5,cold))
                groups[group+'_'+part]=info
        u=groups['reverse_all'];v=groups['same_all']
        gate[side+'_reverse']=u['n']>=8 and u['layouts']>=6 and 3*u['response']['both']>=2*u['n'] and u['response']['both']>max(u['direct']['both'],u['speed_only']['both']) and .35<=u['response']['ratio']<=1.65
        gate[side+'_same']=v['n']>=12 and v['direct']['both']>0 and 10*len(v['vs_direct']['kept'])>=9*v['direct']['both'] and v['response']['both']>=v['direct']['both']
        crossed=[]
        for f in range(int(side=='rear'),48,2):
            a,b=f*4+1,f*4+2
            active=min(test[a]['prefix'],test[b]['prefix'])>=.05 and min(abs(truth[a]),abs(truth[b]))>=.01
            grp=('reverse' if truth[a]*truth[b]<0 else 'same') if active else 'weak'
            mask=[np.asarray(test[i]['ids'])[1:5]==f%2 for i in (a,b)]
            crossed.append(dict(a=a,b=b,family=f,edge=192+f,group=grp,side=side,
                switched=bool(np.any(mask[0]!=mask[1])),target=float(.5*(truth[b]-truth[a]))))
        for mode,threshold in [('distance',3),('speed',6),('conflict',4)]:
            rows=crossed if mode=='conflict' else [e for e in edges if e['side']==side and e['factor']==mode]
            for group in ('reverse','same','weak'):
                ss=[e for e in rows if e['group']==group]
                r=pair_report(ss,truth,by,cold)
                r['large_then_small']=sum(int(truth[e['a']]>EPS and truth[e['b']]<-EPS) for e in ss)
                stable=[e for e in ss if not e['switched']]
                r['stable_n']=len(stable)
                r['stable_both']={k:sum(int(sign(p[e['a']])*truth[e['a']]>0 and sign(p[e['b']])*truth[e['b']]>0)
                                  for e in stable) for k,p in by.items()}
                for col,name in ((2,'dist'),(3,'speed')):
                    c=col+5*int(side=='rear')
                    dx=[abs(test[e['a']]['feature'][c]-test[e['b']]['feature'][c]) for e in ss
                        if all(test[e[j]]['feature'] is not None for j in ('a','b'))]
                    r[name+'_difference']=[quant(dx,q,cold) for q in (.5,.95)]
                groups[mode+'_'+group]=r
            r=groups[mode+'_reverse']
            gate[side+'_'+mode]=r['layouts']>=threshold and 3*r['response']['both']>=2*r['n'] and (
                mode!='conflict' or r['response']['both']>r['shortcut_both'])
    def held(same):
        return same['n']>0 and same['split']['both']>0 and 10*len(same['vs_split']['kept'])>=9*same['split']['both'] and same['response']['both']>=same['split']['both']
    def safe_kept(name):
        old,new=arms['split'][name],arms['response'][name]
        return old['n']>=4 and set(new['misses']+new['tied'])<=set(old['misses']+old['tied'])
    out['original_criteria_pass']=all(gate.values())
    out['responses']={}
    Y=np.array([r['gaps'] for r in test])
    for side,j in [('front',0),('rear',1)]:
        sub=out['responses'][side]={}
        f=np.arange(j,48,2)
        i=(4*f[:,None]+np.array([0,2])).ravel()
        for name in ('split','response'):
            P=np.array(raw[name]).reshape(N,2,2)
            if cold:
                a=np.array([[math.fsum([P[l+1,b,j],-P[l,b,j],Y[l,b,j],-Y[l+1,b,j]]) for b in range(2)] for l in i])
                err=np.array([float(by[name][l+1]-by[name][l]-(truth[l+1]-truth[l])) for l in i])
            else:
                r=(P-Y)[:,:,j]
                a=r[i+1]-r[i]
                err=(by[name]-truth)[i+1]-(by[name]-truth)[i]
            sub[name]=dict(mm=errors(1000*a.ravel(),cold),by_action_mm=[errors(1000*x,cold) for x in a.T],
                     risk_change=errors(err,cold),paired_mm=(1000*abs(a)).ravel().tolist())
        sub['contrast_mm']=paired(np.array(sub['response']['paired_mm']),np.array(sub['split']['paired_mm']),np.arange(96),cold)
    back=out['sides']['rear']['speed_reverse']
    front=out['sides']['front']['speed_reverse']
    gate['increment_motion']=out['responses']['rear']['contrast_mm']['ci'][1]<0
    gate['increment_pairs']=back['layouts']>=6 and back['response']['both']>back['split']['both'] and back['response']['both']>=back['mlp']['both'] and front['n']>0 and front['response']['both']>=front['split']['both'] and all(held(out['sides'][side]['same_all']) for side in ('front','rear'))
    gate['increment_safe']=safe_kept('low_only') and safe_kept('low_alone') and arms['split']['high_only']['n']>=4 and arms['response']['high_only']['correct']>=arms['split']['high_only']['correct']
    gate['increment_error']=arms['response']['active']['correct']>=arms['split']['active']['correct'] and arms['response']['rmse']<=arms['split']['rmse'] and total['vs']['split']['ci'][1]<=0
    gate['matched_mae']=total['vs']['matched']['ci'][1]<0
    gate['matched_rear']=back['n']>0 and back['response']['both']>=back['matched']['both']
    out['passed']=all(gate.values())
    return dict(edges=edges,truth=truth.tolist(),prediction={k:v.tolist() for k,v in by.items()},summary=out)

