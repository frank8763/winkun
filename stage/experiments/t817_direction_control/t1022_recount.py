"""Independent scalar recount. No training or simulation imports."""
import math,statistics as st
import numpy as np
def recount(d):
    y=d['truth'];rows=d['labels'];out={}
    assert len(y)==len(rows)==576
    active={i for i,t in enumerate(y) if abs(t)>=.01 and rows[i]['prefix']>=.05}
    small={i for i in active if y[i]<0}
    low={i for i,r in enumerate(rows) if r['safe']==[True,False]}
    alone={i for i in low if not rows[i]['center']}
    high={i for i,r in enumerate(rows) if r['safe']==[False,True]}
    for i,row in enumerate(rows):
        c=[1.-min(1.,max(0.,10*min(v))) for v in row['gaps']]
        assert abs(c[0]-c[1]-y[i])<1e-10
    for k,gaps in d['gaps'].items():
        p=[]
        for i,(a,b,c,e) in enumerate(gaps):
            cost=lambda z:min(1,max(0,1-10*z))
            p.append(cost(min(a,b))-cost(min(c,e)))
            assert abs(p[-1]-d['pred'][k][i])<1e-9
        good={i for i in active if abs(p[i])>1e-12 and p[i]*y[i]>0}
        v=dict(correct=len(good),active=len(active),ties=sum(abs(p[i])<=1e-12 for i in active),
            mae=st.mean(abs(a-b) for a,b in zip(y,p)),rmse=math.sqrt(st.mean((a-b)**2 for a,b in zip(y,p))))
        for key,idx,w in [('small',small,-1),('low',low,-1),('alone',alone,-1),('high',high,1)]:
            wrong=sorted(i for i in idx if p[i]*w<=1e-12)
            v[key]=dict(n=len(idx),miss=wrong,hit=len(idx)-len(wrong))
        for side,bit,j in [('front',2,0),('rear',1,1)]:
            pairs=[(i,i+bit) for i in range(576) if not (i&bit)]
            response=[]
            for a,b in pairs:
                for arm in [0,1]:
                    change=gaps[b][2*arm+j]-gaps[a][2*arm+j]
                    true=rows[b]['gaps'][arm][j]-rows[a]['gaps'][arm][j]
                    response.append(1000*abs(change-true))
            sub={'motion':st.mean(response)}
            for typ,direction in [('reverse',-1),('same',1)]:
                perm=[a for a,b in pairs if a in active and b in active and y[a]*y[b]*direction>0]
                sub[typ]=dict(n=len(perm),both=sum(i in good and i+bit in good for i in perm))
            v[side]=sub
        geo=d['geometry'][k]
        for field in ['dist','speed','yaw']:
            a=[r[field] for r in geo]
            v[field]=st.mean(abs(t) for t in a)
            v[field+'_change']=st.mean(abs(a[i]-a[i+1]) for i in range(0,576,2))
        out[k]=v
    def intact(k):return set(out['chord'][k]['miss']).issubset(out['split'][k]['miss'])
    new,old=out['chord'],out['split']
    intervals={}
    for key in ['point','motion']:
        diffs=[]
        for j in range(144):
            def err(k):
                if key=='point':return st.mean(abs(d['pred'][k][i]-y[i]) for i in range(j*4,j*4+4))
                def residual(i,m):return d['gaps'][k][i][m*2+1]-rows[i]['gaps'][m][1]
                return 1000*st.mean(abs(residual(i+1,m)-residual(i,m)) for i in [j*4,j*4+2] for m in (0,1))
            diffs.append(err('chord')-err('split'))
        ix=np.random.default_rng(2026121622).integers(0,144,(2000,144))
        sample=sorted(math.fsum(diffs[j] for j in row)/144 for row in ix)
        def quant(q):
            pos=1999*q;k=int(pos);return sample[k]+(sample[k+1]-sample[k])*(pos-k)
        intervals[key]=dict(delta=st.mean(diffs),ci=[quant(.025),quant(.975)],wins=sum(t<0 for t in diffs))
    gate=dict(rear_measurements=all(new[k]<old[k] for k in ['dist','speed']),
        rear_differences=all(new[k]<=old[k] for k in ['dist_change','speed_change']),
        rear_motion=intervals['motion']['ci'][1]<0,
        risk=intervals['point']['ci'][1]<0 and new['rmse']<=old['rmse'],
        rear_reverse=new['rear']['reverse']['both']>old['rear']['reverse']['both'],
        preservation=all(new[side][typ]['both']>=old[side][typ]['both'] for side,typ in [('front','reverse'),('front','same'),('rear','same')]),
        directions=new['correct']>=old['correct'],
        safety=all(intact(k) for k in ['small','low','alone','high']))
    return dict(scores=out,intervals=intervals,gate=gate,passed=all(gate.values()))
