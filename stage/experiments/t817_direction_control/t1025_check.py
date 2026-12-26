"""Independent scalar, card-based re-count. No simulation, learning or Stage imports."""
import json, math, statistics as st, bisect
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
D=ROOT/'stage/docs/day_20261206/global_static_fixed_panel'
R=ROOT/'stage/runs/t817_direction_control'
P=R/'t1024_timing'
S=R/'t1025_transfer'
def read(f):return json.loads(f.read_bytes())
def sign(x):return int(x>1e-12)-int(x< -1e-12)
def near(a,b):
    assert math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-7),(a,b)
def cost(x):return max(0.,min(1.,1.-10.*x))
def avg(x):return math.fsum(x)/len(x)
def interval(seq,limits=(.05,.95)):
    data=sorted(seq)
    def pick(f):
        i=(len(data)-1)*f;j=int(i)
        return data[j]+(i-j)*(data[math.ceil(i)]-data[j])
    return [pick(f) for f in limits]
def check_dev():
    d=read(R/'t1023_joint/AUDIT.json');y=d['truth'];p=d['prediction'];a=d['active'];z=d['summary']
    assert len(a)==len(y)==576 and len(d['folds'])==36
    assert all(r['test']==96 and r['fit']==576-len(r['excluded'])*96 and r['validation'] in r['excluded'] and r['maxerr']<1e-7 for r in d['folds'])
    for k,values in [('split',d['baseline']),('joint',p['mean'])]:
        err=[v-t for v,t in zip(values,y,strict=True)]
        near(avg(list(map(abs,err))),z[k]['mae']);near(math.sqrt(avg([v*v for v in err])),z[k]['rmse'])
        assert z[k]['correct']==sum(active and sign(v)==sign(t) for v,t,active in zip(values,y,a,strict=True)) and z[k]['n']==sum(a)
    for key,name in [('p','brier'),('ind','independent')]:
        near(avg([(v-(t>0))**2 for v,t,ok in zip(p[key],y,a,strict=True) if ok]),z[name])
    assert z['covered']==sum(l<=t<=h for l,t,h in zip(p['lo'],y,p['hi'],strict=True))
    return dict(checked=True,max_fold_error=max(r['maxerr'] for r in d['folds']),law_error=d['law_error'])
def check(guard):
    est=read(S/'estimate/RESULT.json');rep=read(S/'audit/RESULT.json')['summary']
    raw=read(P/'score/RESULT.json')['rows'];arms={(r['key'],r['arm']):r for r in raw}
    assert len(arms)==len(raw)==576
    auth=read(D/'T1024_TIMING_AUTHORIZATION.json');cards=auth['cards']
    test={r['index']:r for i in range(16) for r in read(S/'cold'/f'slot{i}/RESULT.json')['rows']}
    assert set(test)==set(range(192))
    groups={k:[] for k in ['all','original','alternate','standard','shift','cell00','cell01','cell10','cell11']}
    active=[];low=[];unique=[];nom=[];high=[];y=[];changes={k:[] for k in ('center','drive_a','drive_b')};metadata=[]
    for i in range(192):
        if i%16==0:guard()
        key=f'L{i:02d}';c,a,b=[arms[key,k] for k in changes];row=test[i];card=cards[key]
        q=auth['policies'].index(card['policy_sha']);j=int(card['long_shift']>0)
        assert card['family']==i//4 and card['layout']==('FS','FF','NS','NF')[i%4]
        assert q==i//8%2 and j==i//16%2 and card['long_shift']==.04*j
        for name in ['all',('original','alternate')[q],('standard','shift')[j],f'cell{q}{j}']:groups[name].append(i)
        def safe(z):return z['outcome']=='arrival' and min(z['gap'])>=.05
        assert row['center']==safe(c) and row['safe']==[safe(a),safe(b)]
        d=a['cost']-b['cost'];near(d,cost(a['future_min'])-cost(b['future_min']));y.append(d)
        if abs(d)>=.01 and a['prefix_min']>=.05:active.append(i)
        if safe(a) and not safe(b):
            low.append(i);(nom if safe(c) else unique).append(i)
        if safe(b) and not safe(a):high.append(i)
        for name,w in zip(changes,row['speed_windows'],strict=True):changes[name].append(None if w is None else w[1]-w[0])
        metadata.append(dict(i=i,truth=d,small_mm=a['future_min']*1000,large_mm=b['future_min']*1000,
            center=safe(c),low=safe(a),high=safe(b),front=i//4%2==0,shift=bool(j),alternate=bool(q)))
    assert all(len(v)==48 for k,v in groups.items() if k.startswith('cell'))
    sets=dict(active=active,small=[i for i in active if y[i]<0],large=[i for i in active if y[i]>0],
              low=low,low_nominal=nom,unique=unique,high=high)
    speed={k:dict(up=sum(v is not None and v>1e-12 for v in vs),down=sum(v is not None and v< -1e-12 for v in vs),
                  ties=sum(v is not None and not sign(v) for v in vs),missing=vs.count(None)) for k,vs in changes.items()}
    res=read(R/'t1023_joint/JOINT.json')['residual'];assert len(res)==576
    draw=np.random.default_rng(2026121625).integers(0,48,(2000,48)).tolist()
    results={}
    for mode in ('clean','noise'):
        z=est[mode];audit=rep[mode];ps=z['pred'];missing=z['missing']
        assert missing==[i for i,v in enumerate(z['feature']) if v is None]
        prob={'joint':[],'independent':[]};lim=[];indlim=[];variance={k:[] for k in prob}
        for i,(a,b,c,d) in enumerate(z['gaps']):
            if i%12==0:guard()
            near(ps['split'][i],cost(min(a,b))-cost(min(c,d)))
            u=[cost(min(a+r,b+s)) for r,s,_,_ in res]
            v=[cost(min(c+r,d+s)) for _,_,r,s in res]
            delta=[x-w for x,w in zip(u,v,strict=True)]
            w=sorted(v);n=len(v)
            p=.5+sum(map(sign,delta))/(2*n)
            pi=sum(bisect.bisect_left(w,x-1e-12)+bisect.bisect_right(w,x+1e-12) for x in u)/(2*n*n)
            prob['joint'].append(p);prob['independent'].append(pi)
            near(p,z['law']['p'][i]);near(pi,z['law']['ind'][i])
            near(avg(delta),ps['joint'][i]);near(avg(u)-avg(v),ps['independent'][i])
            assert ps['independent'][i]==ps['joint'][i]
            variance['joint'].append(st.pvariance(delta));variance['independent'].append(st.pvariance(u)+st.pvariance(v))
            for k,vv in zip(['var','indvar'],variance.values()):near(vv[-1],z['law'][k][i])
            l,h=interval(delta);lim.append((l,h));near(l,z['law']['lo'][i]);near(h,z['law']['hi'][i])
            indlim.append(np.quantile(np.subtract.outer(u,v),[.05,.95]).tolist())
        correct={k:{i for i in active if sign(v[i])==sign(y[i])} for k,v in ps.items()}
        ranks={};counter={};full={}
        for name,ids in groups.items():
            guard();score=audit['scores'][name];counter[name]={}
            for k,pred in ps.items():
                stats=score[k];err=[pred[i]-y[i] for i in ids]
                near(avg(list(map(abs,err))),stats['mae']);near(math.sqrt(avg([v*v for v in err])),stats['rmse'])
                if k in prob:
                    vals=[(prob[k][i]-(y[i]>0))**2 for i in ids if i in active]
                    if vals:near(avg(vals),stats['brier'])
                    else:assert stats['brier'] is None
                    near(avg([variance[k][i] for i in ids]),stats['variance'])
                def conf(i):
                    if i in missing:return -1.
                    return float(np.round(abs(2*prob[k][i]-1) if k in prob else abs(pred[i]),12))
                keep=set(sorted(ids,key=lambda i:(-conf(i),i))[:int(.9*len(ids))])
                assert stats['kept']==sorted(keep) and stats['abstain']==sorted(set(ids)-keep)
                if name=='all':ranks[k]=[conf(i) for i in ids]
                cc=counter[name][k]={}
                for which,base in sets.items():
                    use=set(ids)&set(base)
                    good={i for i in use if sign(pred[i])==(-1 if which in ['low','low_nominal','unique'] else 1 if which=='high' else sign(y[i]))}
                    assert sorted(use-keep)==stats[which]['abstained']
                    for part,idx in [('full',use),('accepted',use&keep)]:
                        tie={i for i in idx if not sign(pred[i])}
                        assert stats[which][part]==dict(n=len(idx),hit=len(idx&good),miss=sorted(idx-good-tie),ties=sorted(tie))
                    cc[which]=dict(good=good,n=len(use),drop=len(use-keep),error=(len(use&keep)-len(good&keep))/len(use&keep) if use&keep else 1.)
                if name=='all':full[k]=cc
            j=score['interval'];assert j['covered']==sum(lim[i][0]<=y[i]<=lim[i][1] for i in ids)
            near(j['width'],avg([lim[i][1]-lim[i][0] for i in ids]))
        pairs={}
        for h,side in enumerate(['front','rear']):
            pairs[side]={}
            for category,edges in dict(speed=[(0,1),(2,3)],distance=[(0,2),(1,3)],conflict=[(1,2)],primary=[(0,1),(2,3),(0,2),(1,3)]).items():
                for typ in ['reverse','same']:
                    tag=category+'_'+typ
                    target=audit['pairs'][side][tag];cases=[]
                    for f in range(h,48,2):
                        for a,b in edges:
                            i=4*f+a;j=4*f+b
                            ca=cards[f'L{i:02d}'];cb=cards[f'L{j:02d}']
                            if category=='speed':assert ca['org']==cb['org'] and ca['paths'][h]!=cb['paths'][h]
                            if category=='distance':assert ca['paths']==cb['paths'] and ca['org'][h]!=cb['org'][h]
                            if i in active and j in active and ((sign(y[i])==sign(y[j]))==(typ=='same')):cases.append((i,j))
                    assert target['n']==len(cases) and sorted(target['indices'])==sorted(map(list,cases))
                    assert target['layouts']==len(set(i//4 for i,j in cases))
                    hits={k:{(i,j) for i,j in cases if {i,j}<=good} for k,good in correct.items()}
                    assert all(target[k]==len(val) for k,val in hits.items())
                    assert target['kept']==len(hits['split']&hits['joint'])
                    pairs[side][tag]=dict(gain=sorted(hits['joint']-hits['split']),lost=sorted(hits['split']-hits['joint']))
        intervals={}
        for key in ['split','mlp','brier']:
            guard()
            values=[]
            for f in range(48):
                ix=range(4*f,4*f+4)
                if key=='brier':
                    v=[(prob['joint'][i]-(y[i]>0))**2-(prob['independent'][i]-(y[i]>0))**2 for i in ix if i in active]
                else:v=[abs(ps['joint'][i]-y[i])-abs(ps[key][i]-y[i]) for i in ix]
                values.append((math.fsum(v),len(v)))
            def effect(row):return math.fsum(values[i][0] for i in row)/sum(values[i][1] for i in row)
            val=effect(range(48));ci=interval([effect(row) for row in draw],(.025,.975))
            near(val,audit['vs'][key]['delta'])
            for t,u in zip(ci,audit['vs'][key]['ci']):near(t,u)
            intervals[key]=dict(delta=val,ci=ci,wins=sum(v<0 for v,n in values),losses=sum(v>0 for v,n in values))
        outliers=[dict(**meta,pred={k:v[i] for k,v in ps.items()},confidence={k:v[i] for k,v in ranks.items()},
            prob=prob['joint'][i],interval=lim[i],abstain=[k for k in ps if i in audit['scores']['all'][k]['abstain']])
            for i,meta in enumerate(metadata) if i in set(low+high) or (i in active and any(i not in a for a in correct.values()))]
        results[mode]=dict(corrected=sorted(correct['joint']-correct['split']),lost=sorted(correct['split']-correct['joint']),
            paired=intervals,changes=pairs,details=outliers,absolute_error_90={k:interval([abs(p[i]-y[i]) for i in groups['all']]) for k,p in ps.items()},
            independent_interval=dict(covered=sum(a<=t<=b for (a,b),t in zip(indlim,y)),width=avg([b-a for a,b in indlim])),
            missed_interval=[i for i,(l,h) in enumerate(lim) if not l<=y[i]<=h],
            transfer_ok={k:(v['split']['unique']['good']<=v['joint']['unique']['good'] and
                len(v['joint']['active']['good'])>=len(v['split']['active']['good'])) for k,v in counter.items()})
        if mode=='clean':
            b=full['joint'];a=full['split'];h=audit['pairs']['rear']['speed_reverse'];e=b['active']['error']
            gates=dict(probability=intervals['brier']['ci'][1]<0,
                selective=all(e<full[k]['active']['error'] for k in ['split','independent']) and e<=full['mlp']['active']['error'] and b['unique']['drop']<=a['unique']['drop'],
                average=intervals['mlp']['ci'][1]<0 and intervals['split']['delta']<=0 and len(correct['joint'])>=len(correct['split']) and
                    math.fsum((x-t)**2 for x,t in zip(ps['joint'],y))<=math.fsum((x-t)**2 for x,t in zip(ps['split'],y)),
                pairs=h['layouts']>=6 and h['joint']>h['split'] and h['joint']>=h['mlp'] and all(len(pairs[k][name]['gain'])>=len(pairs[k][name]['lost']) for k,name in [('front','primary_reverse'),('front','primary_same'),('rear','primary_same')]),
                safety=all(a[k]['good']<=b[k]['good'] for k in ['small','low','high','unique']) and min(len(sets[k]) for k in ['low','high','unique'])>=4)
    gates.update(complete=not any(est[k]['missing'] for k in results),transfer=all(results['clean']['transfer_ok'][k] for k in ['alternate','shift']) and results['noise']['transfer_ok']['all'],
        interval=all(100*len(set(groups[k])-set(results[m]['missed_interval']))>=85*len(groups[k]) for m,k in [('clean','all'),('clean','alternate'),('clean','shift'),('noise','all')]))
    assert gates==rep['gate']==est['gate']
    return dict(state='INDEPENDENT_RECOUNT_PASS',panels=results,sets=sets,speed=speed,gates=gates,development=check_dev())

