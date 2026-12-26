"""Separate counts using scalar classifications and resampling of whole paired layouts."""
import math,statistics
import numpy as np
from t1026_early import guard
def classify(w):
    if w['outcome']=='collision':return 'R' if w['contact']==1 else 'F'
    if w['outcome']!='arrival':return 'T' if w['outcome']=='timeout' else 'B'
    return 'S' if min(w['gap'])>=.05 else 'M'
def check(q,rows,pred):
    s=[[classify(w) for w in r['arms']] for r in rows]
    assert len(s)==64 and all(len(x)==4 for x in s)
    for label,d in q['tables'].items():
        z=[v for i,v in enumerate(s) if label in ('all',rows[i]['layout'],'positive' if i%2==0 else 'negative',
             'policy1' if i//8%2==0 else 'policy2','original_rear' if v[0]=='R' else None,'original_safe' if v[0]=='S' else None,
             'base_safe' if v[1]=='S' else None,'v'+str(rows[i]['variant']))]
        assert d['n']==len(z)
        for name,codes in [('rear','R'),('front','F'),('safe','S'),('arrival','SM'),('short','M'),('timeout','T'),('boundary','B')]:
            assert d[name]==[sum(r[j] in codes for r in z) for j in range(4)]
    rng=np.random.default_rng(1034)
    ix=np.hstack([rng.choice([j for j in range(8) if rows[8*j]['layout']==k],size=(10000,n)) for k,n in [('ordinary',2),('transition',2),('stress',4)]])
    def ci(delta,valid,actual):
        guard()
        z=np.asarray(delta,dtype=float).reshape(8,8)
        mask=np.asarray(valid,dtype=bool).reshape(8,8)
        y=(z*mask).sum(1)[ix].sum(1);den=mask.sum(1)[ix].sum(1)
        assert actual['empty']==int((den==0).sum())
        if den.any():np.testing.assert_allclose(np.percentile(y[den>0]/den[den>0],[2.5,97.5]),actual['bounds'],rtol=0,atol=1e-10)
        else:assert actual['bounds']==[None,None]
    def ids(fn):return [k for k,v in enumerate(s) if fn(v)]
    for key,p in q['paired'].items():
        i,j=map(int,key.split('_'))
        for name,fn in [('gain',lambda v:v[i]!='S' and v[j]=='S'),('loss',lambda v:v[i]=='S' and v[j]!='S'),
             ('extra_front',lambda v:v[i]!='F' and v[j]=='F'),('extra_rear',lambda v:v[i]!='R' and v[j]=='R'),
             ('removed_front',lambda v:v[i]=='F' and v[j]!='F'),
             ('rear_to_safe',lambda v:v[i]=='R' and v[j]=='S'),('rear_to_front',lambda v:v[i]=='R' and v[j]=='F'),
             ('original_gain',lambda v:v[0]=='R' and v[i]!='S' and v[j]=='S'),('original_loss',lambda v:v[0]=='R' and v[i]=='S' and v[j]!='S')]:
            assert ids(fn)==p[name]
        diff=[int(v[j]=='S')-int(v[i]=='S') for v in s]
        ci(diff,[True]*64,p['safe_ci'])
        ci(diff,[v[0]=='R' for v in s],p['original_ci'])
    def sign(x):return int(x>1e-9)-int(x< -1e-9)
    def delta(k,i=1):
        a=rows[k]['arms']
        return min(a[2]['gap'])-min(a[i]['gap'])
    sp=q['speed'];floor=0;err=0.;safe_min=[0]*4;rev=[];cross=[];changes=[0]*4
    for g in range(16):
        ks=[8*(g//2)+g%2+2*t for t in range(4)]
        assert ks==sp['groups'][g]
        values=[delta(k) for k in ks];labels=list(map(sign,values))
        c=[int(s[k][2]=='S')-int(s[k][1]=='S') for k in ks]
        if -1 in c and 1 in c:cross.append(g)
        if -1 in labels and 1 in labels:rev.append(g)
        floor+=min(labels.count(1),labels.count(-1))
        err+=sum(abs(v-statistics.median(values)) for v in values)
        for a in range(4):
            n=sum(s[k][a]=='S' for k in ks);safe_min[a]+=min(n,4-n);changes[a]+=int(0<n<4)
    assert sp['safe_floor']==safe_min and sp['safe_flip']==changes and sp['directional_floor']==floor
    assert sp['reversal']==rev and sp['threshold_reversal']==cross and abs(sp['mae_floor_mm']-1000*err/64)<1.e-9
    for name,stride in [('front',4),('rear',2)]:
        pairs=[(i,i+stride) for i in range(64) if not i&stride]
        e=sp['effects'][name]
        assert len(e['flips'])==sum(sign(delta(i))*sign(delta(j))<0 for i,j in pairs)
        assert e['safe_flip']==[sum((s[i][k]=='S')!=(s[j][k]=='S') for i,j in pairs) for k in range(4)]
        assert e['gain']==[sum(s[i][k]!='S' and s[j][k]=='S' for i,j in pairs) for k in range(4)]
        assert e['loss']==[sum(s[i][k]=='S' and s[j][k]!='S' for i,j in pairs) for k in range(4)]
    mech=q['mechanics'];good=[f for f in range(8) if all(not any(rows[f*8+j]['clone']['hit']) for j in [0,1])]
    assert good==mech['valid']
    for t in mech['contrasts']:
        def response(f,j,k,step):
            x=rows[f*8+j]['clone']['xy']
            return x[k*3+1+t['sign']][step][0]-x[k*3][step][0]
        src=t['source']
        for k,block in enumerate(t['blocks']):
            for step in range(3):
                res=[response(f,src,0,step)-response(f,1-src,k,step) for f in good]
                if good:
                    assert abs(statistics.median(list(map(abs,res)))-block['absolute'][1][step])<1e-10
                    if step==2:assert res==block['per_pair']
                else:assert block['absolute'] is None
    err={}
    for name,i in [('early',1),('late',3)]:
        out=q['risk'][name];mask=[p[name] is not None and (name=='early' or all(rows[k]['arms'][j]['future'] is not None for j in (3,2))) for k,p in enumerate(pred)]
        assert out['valid']==[j for j,m in enumerate(mask) if m]
        assert out['ties']==[k for k in range(64) if sign(delta(k,i))==0]
        for mode,v in list(out['metrics'].items())+([('future_only',out['future_only'])] if i==3 else []):
            guard()
            counts={k:[] for k in ['correct','opposite','missed','tied','spurious','false_both','kept','unsafe_release','clear_found','rear_unsafe','both_safe']}
            diff=[];gain=[];loss=[];plus=[];minus=[]
            for k,row in enumerate(rows):
                a=row['arms'];rec=pred[k][name];d=delta(k,i)
                sa,sb=s[k][i]=='S',s[k][2]=='S'
                if mode=='future_only':
                    f=[min(a[j]['future'] or [0]) for j in (3,2)]
                    d=f[1]-f[0];sa,sb=[x>=.05 for x in f]
                if mask[k]:
                    if mode in ('known_H','joint'):
                        hist=a[2]['pre'] if mode=='known_H' else rec['history']
                        scores=[min(*hist,0. if hit>=.5 else min(z)) for hit,z in zip(rec['hit'],rec['free'])]
                    elif mode=='known_F':scores=[min(*rec['history'],*a[j]['future']) for j in [3,2]]
                    elif mode=='future_only':scores=[min(z) for z in rec['future']]
                    elif mode=='temporal':scores=[min(*rec['history'],*z) for z in rec['future']]
                    else:scores=rec[mode]
                    x=scores[1]-scores[0];pa,pb=[z>=.05 for z in scores]
                    if mode=='joint' and rec['breach']>=.5:pa=pb=False
                else:x=0.;pa=pb=False
                diff.append(abs(d-x)*1000)
                m,t=sign(x),sign(d)
                if mode!='future_only':assert m==out['directions'][mode][k]
                label=(('correct' if m==t else 'opposite' if m else 'missed') if t else ('spurious' if m else 'tied'))
                counts[label].append(k)
                if not sa and sb:
                    gain.append(k)
                    if t==m!=0:plus.append(k)
                if sa and not sb:
                    loss.append(k)
                    if t==m!=0:minus.append(k)
                if sa and sb:counts['both_safe'].append(k)
                if pa and pb:counts['kept' if sa and sb else 'false_both'].append(k)
                if pb:
                    counts['clear_found' if sb else 'unsafe_release'].append(k)
                    if not sb and s[k][0]=='R':counts['rear_unsafe'].append(k)
            for key,expected in counts.items():assert v[key]==expected,(name,mode,key)
            for key,actual,right in [('gain',gain,plus),('loss',loss,minus)]:
                assert v[key]['n']==len(actual) and v[key]['right']==right and v[key]['layouts']==len({k//8 for k in actual})
            ok=[z for k,z in enumerate(diff) if mask[k]]
            if ok:np.testing.assert_allclose([statistics.mean(ok),math.sqrt(statistics.mean(z*z for z in ok))],[v['mae'],v['rmse']],rtol=1e-10,atol=1e-9)
            else:assert v['mae'] is None
            err[mode]=np.array(diff)
        for v,w in [('direct','split'),('blind','split')]+([('temporal','joint')] if i==3 else []):ci(err[v]-err[w],mask,out[v+'_minus_'+w])
    def verify(y,p,v,unit):
        assert v['actual']==[i for i,t in enumerate(y) if t]
        assert v['layouts']==len({i//unit for i,t in enumerate(y) if t})
        for key,a,b in [('tp',1,1),('fp',0,1),('fn',1,0),('tn',0,0)]:
            assert v[key]==[i for i in range(len(y)) if y[i]==a and p[i]==b]
    for mode,tab in q['risk']['early']['group'].items():
        def flags(p):
            if mode=='unchanged' or p is None:return False,False
            if mode=='events':return tuple(x>=.5 for x in p['cross'])
            b,a=p[mode];return b<.05<=a,a<.05<=b
        alerts=[flags(p['early']) for p in pred]
        assert tab['unsafe_gain']==[i for i,r in enumerate(s) if alerts[i][0] and r[2]!='S']
        assert tab['conflict']==[j for j,ixs in enumerate(sp['groups']) if any(all(alerts[i]) for i in ixs)]
        for j,key in enumerate(['gain','loss']):
            y=[(r[2-j]=='S' and r[1+j]!='S') for r in s];p=[z[j] for z in alerts]
            verify(y,p,tab['start_'+key],8)
            def group(v):return [any(v[i] for i in g) for g in sp['groups']]
            verify(group(y),group(p),tab[key],2)
    for j,key in enumerate(['past','U','A','both']):
        y=[];p=[]
        for k,r in enumerate(rows):
            a=r['arms'];v=pred[k]['late'];valid=all(a[t]['future'] is not None for t in (3,2))
            hit=[a[t]['contact'] is not None for t in (3,2)]
            y.append(valid and [min(a[2]['pre'])<.05,*hit,all(hit)][j])
            p.append(valid and v is not None and [v['breach']>=.5,v['hit'][0]>=.5,v['hit'][1]>=.5,min(v['hit'])>=.5][j])
        verify(y,p,q['risk']['late']['events'][key],8)
    return dict(event_tables=28,passed=True,trajectories=256,groups=16,layouts=8,mechanical_pairs=len(good),bootstrap_intervals=15,model_tables=12)
