"""Independent descriptive recount for publication from saved outcomes and predictions only."""
import math,statistics as st
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[3]
R=ROOT/'stage/runs/t817_direction_control'
S=R/'t1009_transfer'
P=R/'t1008_timing'
def read(p):return json.loads(p.read_bytes())
def close(x,y):assert math.isclose(x,y,abs_tol=1e-7,rel_tol=1e-7),(x,y)
def check(guard):
    forecast=read(S/'estimate/RESULT.json')
    report=read(S/'audit/RESULT.json')['summary']
    pred=forecast['prediction']
    phys=read(P/'score/RESULT.json')['rows']
    trials={(q['key'],q['arm']):q for q in phys}
    assert len(trials)==576
    test={q['index']:q for k in range(16) for q in read(S/'cold'/f'slot{k}/RESULT.json')['rows'] if q['dataset']==P.name}
    assert sorted(test)==list(range(192))
    actual=[];small=[];active=[];alone=[];safer=[]
    for i in range(192):
        guard()
        key=f'L{i:02d}';q=test[i];c,a,b=[trials[key,k] for k in ('center','drive_a','drive_b')]
        assert q['key']==key and q['center']==c['clear'] and q['safe']==[a['clear'],b['clear']]
        d=a['cost']-b['cost'];actual.append(d);close(d,forecast['truth'][i])
        if a['clear'] and not b['clear']:
            small.append(i)
            if not c['clear']:alone.append(i)
        if abs(d)>=.01 and a['prefix_min']>=.05:active.append(i)
        if q['gaps'][0][0]>q['gaps'][1][0] and q['gaps'][0][1]<q['gaps'][1][1]:safer.append(i)
        for mode,z in forecast['raw'].items():
            a1,b1,a2,b2=z[i]
            if mode=='direct':estimate=min(1.,max(-1.,b1))
            else:
                dist=lambda p,q:p if mode=='sorted' else min(p,q)
                risk=lambda x:1-min(1,max(0,10*x))
                estimate=risk(dist(a1,b1))-risk(dist(a2,b2))
            close(estimate,pred[mode][i])
    pref=lambda n,i:1 if pred[n][i]>1e-12 else -1 if pred[n][i]<-1e-12 else 0
    ok=lambda n,i:pref(n,i)*actual[i]>0
    independent={}
    for n,est in pred.items():
        err=[x-y for x,y in zip(est,actual,strict=True)]
        info=report['start']['all']['arms'][n]
        rms=math.sqrt(st.mean(x*x for x in err));mae=st.mean(map(abs,err))
        close(rms,info['rmse']);close(mae,info['mae'])
        assert info['active']['correct']==sum(ok(n,i) for i in active)
        for key,ii in [('low_only',small),('low_alone',alone),('low_center_safe',sorted(set(small)-set(alone)))]:
            a=info[key];assert a['n']==len(ii)
            assert a['misses']==[i for i in ii if pref(n,i)>0] and a['tied']==[i for i in ii if not pref(n,i)]
            assert a['correct']==sum(pref(n,i)<0 for i in ii)
        independent[n]={'rmse':rms,'mae':mae,'small_ok':sum(pref(n,i)<0 for i in small)}
    ids=[];counts={};retention={};shortcut={}
    cards=read(ROOT/'stage/docs/day_20261206/global_static_fixed_panel/T1008_TIMING_AUTHORIZATION.json')['cards']
    for j,side in enumerate(('front','rear')):
        rows=[]
        for f in range(48):
            guard()
            for o in range(2):
                u=4*f+(o if j==0 else 2*o);v=u+(2 if j==0 else 1)
                k=f*4+j*2+o
                ca,cb=[cards[f'L{i:02d}'] for i in (u,v)]
                assert ca['paths']==cb['paths'] and ca['org'][1-j]==cb['org'][1-j]
                close(abs(ca['org'][j][1]-cb['org'][j][1]),(.05,.07)[j])
                assert ca['crossings'][j]>cb['crossings'][j]
                category='weak' if u not in active or v not in active else ('reverse' if actual[u]*actual[v]<0 else 'same')
                def hits(i):return {(t,b) for t in [1,2,3,4] for b,z in enumerate(test[i]['ids'][t]) if z==j}
                switched=hits(u)!=hits(v)
                q=forecast['edges'][k]
                assert (u,v,category,switched)==(q['a'],q['b'],q['group'],q['switched'])
                rows.append((u,v,category,switched,k));ids.append(k)
        counts[side]={}
        for cat in ('reverse','same','weak'):
            for part in ('all','unswitched','switched'):
                if cat=='weak' and part!='all':continue
                a=[(u,v,k) for u,v,kind,sw,k in rows if kind==cat and
                     {'all':True,'unswitched':not sw,'switched':sw}[part]]
                info=report['sides'][side][cat+'_'+part]
                assert info['ids']==[k for u,v,k in a] and len(a)==info['n']
                if cat=='reverse' and part=='all':
                    shortcut[side]=dict(positive=sum(actual[v]>actual[u] for u,v,k in a),n=len(a))
                if not a:continue
                diff=[abs(test[u]['feature'][3+5*j]-test[v]['feature'][3+5*j]) for u,v,k in a
                      if all(test[i]['feature'] is not None for i in (u,v))]
                if diff:close(st.median(diff),info['motion']['median'])
                both={}
                for n in pred:
                    both[n]={k for u,v,k in a if ok(n,u) and ok(n,v)}
                    assert len(both[n])==info[n]['both']
                    if cat=='reverse':
                        med=st.median(abs(pred[n][u]-pred[n][v]) for u,v,k in a)
                        den=st.median(abs(actual[u]-actual[v]) for u,v,k in a)
                        close(med/den,info[n]['ratio'])
                pre=both['direct'];post=both['split'];res=info['vs_direct']
                assert sorted(pre&post)==res['kept'] and sorted(pre-post)==res['lost'] and sorted(post-pre)==res['gained']
                counts[side][cat+'_'+part]={n:len(both[n]) for n in pred}
                if cat=='same' and part=='all':retention[side]=[len(pre&post),len(pre),len(post-pre)]
    assert sorted(ids)==list(range(192))
    return dict(arms=independent,small=small,alone=alone,active=active,counts=counts,retention=retention,
                shortcut=shortcut,opposite_gap=len(safer),starts=len(actual),edges=len(ids),episodes=len(phys))
