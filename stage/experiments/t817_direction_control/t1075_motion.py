"""No fitting. Counterfactual replacement of sealed paired longitudinal forecasts."""
import math
import numpy as np
from t990_confirm import _unpack,_sha
from t1071_reader import read
from t1074_model import project, apply

CASES=('I','mean','difference','both','early','late','tail')


def measured(ep,cold):
    done=read(ep/'DONE.json')
    assert done['steps']>5000 and done['hashes']['trace.npz']==_sha(ep/'trace.npz')
    if cold:
        with np.load(ep/'trace.npz',allow_pickle=False) as f:q=f['poses'][18:51]
        x,y,h=q[0]
        xy=(q[1:,0]-x)+1j*(q[1:,1]-y)
        z=(xy*np.exp(-1j*h)).real
    else:
        b=np.frombuffer(_unpack(ep,done,'physics.f64',136),'<f8').reshape(-1,17)
        p=b[1799:5000:100,:3]
        z=(p[1:,:2]-p[0,:2])@np.array([math.cos(p[0,2]),math.sin(p[0,2])])
    assert z.shape==(32,) and np.isfinite(z).all()
    return z


def replace(actual,estimate,cold):
    if cold:
        p,q=estimate
        a,b=actual
        mean=np.array([.5*(a+b+p-q),.5*(a+b+q-p)])
        contrast=np.array([.5*(p+q+a-b),.5*(p+q+b-a)])
        def integrate(low,high):
            pair=[]
            for y,z in zip(actual,estimate,strict=True):
                seq=[];total=0.
                for k in range(32):
                    x=y if low<=k<high else z
                    total+=x[k]-(x[k-1] if k else 0.)
                    seq.append(total)
                pair.append(seq)
            return np.array(pair)
    else:
        err=actual-estimate
        shift=err.mean(axis=0)
        mean=estimate+shift
        contrast=actual-shift
        def integrate(low,high):
            increments=np.diff(estimate,axis=1,prepend=0.)
            increments[:,low:high]=np.diff(actual,axis=1,prepend=0.)[:,low:high]
            return np.cumsum(increments,axis=1)
    np.testing.assert_allclose(mean+contrast,actual+estimate,atol=1e-14,rtol=0)
    return dict(I=estimate,mean=mean,difference=contrast,both=actual,
                early=integrate(0,6),late=integrate(6,12),tail=integrate(12,32))


def pair(low,source,original,forecast,cold):
    ids=[low,low+2]
    actual=np.array([measured(source(i,3),cold) for i in ids])
    estimate=np.array([forecast[i]['I']['lon'] for i in ids])
    variants=replace(actual,estimate,cold)
    result=[]
    for t,i in enumerate(ids):
        p=original[i]
        row=dict(i=i,target=actual[t].tolist())
        for k,v in variants.items():
            values=project(v[t],p['motion']['pose'],p['alignment'],cold)
            z=apply(values,p)
            assert z['calibrated'][1]==p['calibrated'][1]
            if k=='I':
                np.testing.assert_allclose(z['components'],forecast[i][k]['components'],atol=1.e-8,rtol=0)
                assert z['calibrated']==forecast[i][k]['calibrated']
            row[k]=z
        result.append(row)
    return result


def development(rows,cards,cold):
    groups=[]
    for i in range(192):
        if i%4>=2:continue
        j=i+2
        a,b=(cards[i//64][f'L{u%64:02d}'] for u in (i,j))
        assert all(a[k]==b[k] for k in ('pose','goal','policy_sha','radii','org'))
        assert a['paths'][::2]==b['paths'][::2] and a['paths'][1][0]==b['paths'][1][0]
        assert abs(a['paths'][1][1][2])<abs(b['paths'][1][1][2])
        assert rows[i]['truth'][1]==bool(rows[i]['truth'][1])
        entry=dict(i=i,family=i//8,policy=a['policy_sha'][:6])
        for name,lo,hi in [('early',0,6),('late',6,12),('full',0,12)]:
            def stream(r,k):
                x=r['target'] if k=='y' else r[k]['lon']
                return np.array(x[lo:hi])*1000
            x={k:stream(rows[j],k)-stream(rows[i],k) for k in ('old','B','S','I','J','y')}
            explicit=x['I']-x['B']
            residual=x['y']-x['B']
            def power(u):
                if cold:return math.fsum(float(a*a) for a in u)/len(u)
                return float(np.mean(u**2))
            def dot(u,v):
                if cold:return math.fsum(float(a*b) for a,b in zip(u,v,strict=True))/len(u)
                return float(u@v)/len(u)
            rec={k:power(z-x['y']) for k,z in x.items() if k!='y'}
            rec.update(zero=power(x['y']),implicit=power(x['B']),explicit=power(explicit),
                       combined=power(x['I']),aligned=dot(explicit,residual),cross=dot(explicit,x['B']))
            assert abs(rec['I']-rec['B']-rec['explicit']+2*rec['aligned'])<1.e-8
            assert abs(rec['combined']-rec['implicit']-rec['explicit']-2*rec['cross'])<1.e-8
            for k in ('old','B','S','I','J'):
                u,v=[stream(rows[t],k)-stream(rows[t],'y') for t in (i,j)]
                rec[k+'_common']=power((u+v)/2)
                rec[k+'_point']=.5*(power(u)+power(v))
                assert abs(rec[k+'_point']-rec[k+'_common']-.25*rec[k])<1e-8
            entry[name]=rec
        groups.append(entry)
    def report(g,period):
        v=[r[period] for r in g]
        if cold:
            avg=lambda key:math.fsum(r[key] for r in v)/len(v)
        else:
            avg=lambda key:float(np.mean([r[key] for r in v]))
        q={k:math.sqrt(avg(k)) for k in v[0] if k not in ('aligned','cross')}
        q.update(n=len(v),alignment=avg('aligned'),cross=avg('cross'),
                 aligned_pairs=sum(r['aligned']>0 for r in v),improved_B=sum(r['I']<r['B'] for r in v),
                 improved_S=sum(r['I']<r['S'] for r in v),improved_old=sum(r['I']<r['old'] for r in v))
        return q
    strata={'all':groups}
    for key in ('family','policy'):
        for w in sorted({r[key] for r in groups}):
            strata[key+str(w)]=[r for r in groups if r[key]==w]
    for b in range(3):strata[str(1048+3*b)]=[r for r in groups if r['i']//64==b]
    leave=[]
    for b in range(24):
        q=report([r for r in groups if r['family']!=b],'full')
        leave.append(dict(excluded=b,change=q['I']-q['old'],absolute=q['I_point']-q['old_point']))
    return dict(pairs=groups,by={key:{name:report(g,name) for name in ('early','late','full')}
                                  for key,g in strata.items()},leave_one_family=leave)

