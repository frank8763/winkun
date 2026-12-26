"""Independent recount of the post-exit evidence. No Stage imports or fitting."""
from pathlib import Path
import itertools,hashlib,math,statistics as st,json
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
R=ROOT/'stage/runs/t817_direction_control'
D=ROOT/'stage/docs/day_20261206/global_static_fixed_panel'
S=R/'t1012_transfer'
P=R/'t1011_timing'
def read(p):return json.loads(p.read_bytes())
def close(x,y):assert math.isclose(x,y,abs_tol=1e-7,rel_tol=1e-7),(x,y)
def sign(v):return int(float(v)>1e-12)-int(float(v)<-1e-12)
def check(guard):
    pred=read(S/'estimate/RESULT.json')
    report=read(S/'audit/RESULT.json')['summary']
    raw=read(P/'score/RESULT.json')['rows']
    trials={(r['key'],r['arm']):r for r in raw}
    assert len(trials)==len(raw)==576
    cards=read(D/'T1011_TIMING_AUTHORIZATION.json')['cards']
    test={r['index']:r for i in range(16) for r in read(S/'cold'/f'slot{i}/RESULT.json')['rows']}
    assert len(test)==192
    y=[];low=[];alone=[];active=[];both=[];hi=[];suffix=[];gerrors={'front':[],'rear':[]}
    for i in range(192):
        guard()
        name=f'L{i:02d}';row=test[i];card=cards[name]
        c,a,b=[trials[name,k] for k in ('center','drive_a','drive_b')]
        def safe(r):return r['outcome']=='arrival' and min(r['gap'])>=.05
        assert row['center']==safe(c) and row['safe']==[safe(a),safe(b)]
        def cost(r):return 1-min(1,max(0,r['future_min']*10))
        d=a['cost']-b['cost'];close(d,cost(a)-cost(b));close(d,pred['truth'][i]);y.append(d)
        if abs(d)>=.01 and a['prefix_min']>=.05:active.append(i)
        if safe(a) and not safe(b):
            low.append(i);(both if safe(c) else alone).append(i)
        if not safe(a) and safe(b):hi.append(i)
        if row['feature'] is not None:
            for j,side in enumerate(gerrors):
                dist=abs(card['pose'][1]-card['org'][j][1])-.219
                speed=abs(card['paths'][j][1][-1])
                gerrors[side].append([abs(row['feature'][5*j+2]-dist),abs(row['feature'][5*j+3]-speed),
                                     abs(row['feature'][5*j+4]-dist/speed)])
        if row['gaps'][0][0]>row['gaps'][1][0] and row['gaps'][0][1]<row['gaps'][1][1]:suffix.append(i)
    ps=pred['prediction']
    good={k:{i for i in active if sign(v[i])==sign(y[i])} for k,v in ps.items()}
    global_stats=report['start']['all'];arms=global_stats['arms']
    independent={};gates={};contrasts={}
    draw=np.random.default_rng(2026121612).integers(0,48,(2000,48))
    for k,p in ps.items():
        guard()
        a=arms[k];delta=[v-t for v,t in zip(p,y,strict=True)]
        mae=st.mean(map(abs,delta));rms=math.sqrt(st.mean(x*x for x in delta))
        close(mae,a['mae']);close(rms,a['rmse'])
        assert a['ties']==sum(not sign(x) for x in p)
        for grp,idx in [('low_only',low),('low_alone',alone),('low_center_safe',both),('high_only',hi),('active',active)]:
            t=a[grp]
            assert t['n']==len(idx)
            expected=lambda i:-1 if grp.startswith('low') else 1 if grp=='high_only' else sign(y[i])
            assert sum(sign(p[i])==expected(i) for i in idx)==t['correct']
            assert sum(not sign(p[i]) for i in idx)==t['ties']
            if grp.startswith('low'):assert t['misses']==[i for i in idx if sign(p[i])>0]
        independent[k]=dict(rmse=rms,mae=mae,active=len(good[k]),corrected=sorted(good['split']-good[k]),lost=sorted(good[k]-good['split']))
        if k!='split':
            m=[st.mean(abs(ps['split'][i]-y[i])-abs(p[i]-y[i]) for i in range(4*j,4*j+4)) for j in range(48)]
            boot=sorted(math.fsum(m[j] for j in row)/48 for row in draw)
            ci=[boot[math.floor(u)]*(math.ceil(u)-u)+boot[math.ceil(u)]*(u-math.floor(u)) for u in (1999*.025,1999*.975)]
            diff=global_stats['vs'][k]
            close(st.mean(m),diff['delta'])
            for x,z in zip(ci,diff['ci']):close(x,z)
            leaves=[st.mean(m[:j]+m[j+1:]) for j in range(48)]
            for x,z in zip((min(leaves),max(leaves)),diff['leave_out']):close(x,z)
            contrasts[k]=dict(wins=sum(x<0 for x in m),losses=sum(x>0 for x in m),ci=ci,delta=st.mean(m))
    refs=('direct','mlp','sorted','speed_only')
    gates['rmse']=all(independent[k]['rmse']>independent['split']['rmse'] for k in refs)
    gates['paired_mae']=all(contrasts[k]['ci'][1]<0 for k in refs)
    scores={k:sum(sign(ps[k][i])<0 for i in low) for k in ps}
    gates['low']=len(low)>=4 and scores['split']>=max(.75*len(low),scores['direct'],scores['mlp'])
    gates['complete']=all(r['feature'] is not None and None not in r['speed_windows'] for r in test.values())
    comparisons=[];summary={};all_ids=set()
    for side,j in [('front',0),('rear',1)]:
        these=[]
        for f in range(j,48,2):
            guard()
            ns=[f'L{i:02d}' for i in range(f*4,f*4+4)]
            assert all(cards[n]['family']==f for n in ns)
            order=['FS','FF','NS','NF'];assert [cards[n]['layout'] for n in ns]==order
            assert len({tuple(cards[n]['org'][1-j]) for n in ns})==len({str(cards[n]['paths'][1-j]) for n in ns})==1
            for u,v in itertools.combinations(range(4),2):
                if (u,v)==(0,3):continue
                a,b=4*f+u,4*f+v
                ca,cb=cards[ns[u]],cards[ns[v]]
                ds=abs(ca['org'][j][1]-cb['org'][j][1])
                dv=abs(ca['paths'][j][1][2]-cb['paths'][j][1][2])
                if ds<1e-12:
                    typ='speed';assert ca['org']==cb['org'];edge=f*4+2+u//2
                elif dv<1e-12:
                    typ='distance';assert ca['paths']==cb['paths'];edge=f*4+u
                else:
                    typ='conflict';assert (u,v)==(1,2);edge=192+f
                close(ds,0 if typ=='speed' else (.05,.07)[j]);close(dv,0 if typ=='distance' else (.04,.046)[j])
                assert (ca['crossings'][j]<cb['crossings'][j])==(typ=='conflict')
                group='weak' if a not in active or b not in active else 'reverse' if y[a]*y[b]<0 else 'same'
                def hit(i):return {(k,m) for k in range(1,5) for m,x in enumerate(test[i]['ids'][k]) if x==j}
                stable=hit(a)==hit(b)
                if typ!='conflict':
                    e=pred['edges'][edge]
                    assert (a,b,side,typ,group,stable)==(e['a'],e['b'],e['side'],e['factor'],e['group'],not e['switched'])
                rec=dict(edge=edge,a=a,b=b,family=f,side=side,factor=typ,group=group,stable=stable)
                these.append(rec);comparisons.append(rec)
                assert edge not in all_ids;all_ids.add(edge)
        r=report['sides'][side];summary[side]={}
        for layer in ('all','unswitched','switched','speed','distance','conflict'):
            for cat in ('reverse','same','weak'):
                if cat=='weak' and layer in ('unswitched','switched'):continue
                tag=cat+'_'+layer if layer in ('all','unswitched','switched') else layer+'_'+cat
                z=r[tag]
                rows=[v for v in these if v['group']==cat and ((v['factor']!='conflict' and
                    (layer=='all' or layer=='unswitched' and v['stable'] or layer=='switched' and not v['stable'])) or layer==v['factor'])]
                assert sorted(v['edge'] for v in rows)==z['ids'] and len(rows)==z['n']
                assert len({v['family'] for v in rows})==z['layouts']
                if not rows:continue
                tallies={k:{v['edge'] for v in rows if all(sign(ps[k][v[a]])*sign(y[v[a]])>0 for a in ('a','b'))} for k in ps}
                for k,yes in tallies.items():
                    assert len(yes)==z[k]['both']
                    if 'stable_both' in z:assert len(yes&{v['edge'] for v in rows if v['stable']})==z['stable_both'][k]
                    if cat=='reverse':
                        ratio=st.median(abs(ps[k][v['a']]-ps[k][v['b']]) for v in rows)/st.median(abs(y[v['a']]-y[v['b']]) for v in rows)
                        close(ratio,z[k]['ratio'])
                for k in ['direct','mlp']:
                    p=tallies[k];q=tallies['split'];cmp=z['vs_'+k]
                    assert (sorted(p&q),sorted(q-p),sorted(p-q))==(cmp['kept'],cmp['gained'],cmp['lost'])
                assert sum(y[v['a']]<-1e-12 and y[v['b']]>1e-12 for v in rows)==z['shortcut_both']
                if 'large_then_small' in z:assert sum(y[v['a']]>1e-12 and y[v['b']]<-1e-12 for v in rows)==z['large_then_small']
                summary[side][tag]=dict(both={k:len(v) for k,v in tallies.items()},layouts=z['layouts'],n=len(rows))
        rev,same=r['reverse_all'],r['same_all']
        gates[side+'_reverse']=rev['n']>=8 and rev['layouts']>=6 and rev['split']['both']>=2*rev['n']/3 and rev['split']['both']>max(rev[q]['both'] for q in ['direct','speed_only']) and .35<=rev['split']['ratio']<=1.65
        gates[side+'_same']=same['n']>=12 and same['direct']['both']>0 and len(same['vs_direct']['kept'])/same['direct']['both']>=.9 and same['split']['both']>=same['direct']['both']
        for factor,n in [('speed',6),('distance',3),('conflict',4)]:
            v=r[factor+'_reverse']
            gates[side+'_'+factor]=v['layouts']>=n and v['split']['both']>=2*v['n']/3 and (factor!='conflict' or v['split']['both']>v['shortcut_both'])
    assert all_ids==set(range(240)) and gates==report['gate'] and all(gates.values())==report['passed']
    errs={k:dict(mae=np.mean(v,0).tolist(),p95=np.quantile(v,.95,axis=0).tolist()) for k,v in gerrors.items() if v}
    bounds={}
    for label in ['all','front','rear']:
        bounds[label]={}
        for conditioned,changed in [('distance','speed'),('speed','distance')]:
            subset=[v for v in comparisons if v['factor']==changed and (v['side']==label or label=='all')]
            indices=[r[k] for r in subset for k in ('a','b')]
            assert len(set(indices))==len(indices)==(192 if label=='all' else 96)
            eligible=set(indices)&set(active)
            rev=sum(v['group']=='reverse' for v in subset)
            ceiling=sum(max(sum(i in active and sign(y[i])==s for i in (v['a'],v['b'])) for s in (-1,1)) for v in subset)
            assert ceiling==len(eligible)-rev
            bounds[label][conditioned]=dict(active=len(eligible),reversals=rev,ceiling=ceiling,
                correct={k:len(eligible&v) for k,v in good.items()})
    missed=[]
    for i in sorted(set(active)-good['split']):
        v=test[i];g=np.asarray(v['gaps']);p=np.array(pred['raw']['split'][i]).reshape(2,2)
        u=g.min(1);w=p.min(1)
        close(np.clip(1-w[0]*10,0,1)-np.clip(1-w[1]*10,0,1),ps['split'][i])
        members=[q for q in comparisons if q['factor']=='conflict' and q['group']=='reverse' and i in (q['a'],q['b'])]
        missed.append(dict(index=i,delta=y[i],split=ps['split'][i],mlp=ps['mlp'][i],center=v['center'],safe=v['safe'],
            observed_mm=(1000*u).tolist(),estimated_mm=(1000*w).tolist(),actual_role=g.argmin(1).tolist(),
            predicted_role=p.argmin(1).tolist(),conflict=members[0]['side'] if members else None))
    return dict(errors=missed,bounds=bounds,arms=independent,small=low,alone=alone,both=both,high=hi,active=active,comparisons=comparisons,
        counts=summary,truth_errors=errs,opposite_gap=len(suffix),starts=192,edges=192,conflicts=48,episodes=576,gates=gates,contrasts=contrasts)

