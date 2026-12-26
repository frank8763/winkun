"""Predeclared numerical endpoints and independent eligibility checks."""
import math
import numpy as np

ALL=('old','direct','paired','B','S','I','J')
BATCHES=('1048','1051','1054','all')


def energy(z):
    e=np.asarray(z,dtype=float)
    return float(np.sqrt((e*e).mean()))


def metrics(rows,cold):
    result={}
    for b,name in enumerate(BATCHES):
        data=rows if b==3 else rows[64*b:64*(b+1)]
        assert [v['i']%64 for v in data]==list(range(64))*(len(data)//64)
        # Only the calibration-independent position and clearance labels enter these metrics.
        truth=np.array([v['truth'] for v in data],bool)
        def delta(a):
            if cold:
                return np.asarray([np.subtract(a[j+2],a[j]) for j in range(len(a)) if j%4<2])
            z=a.reshape(-1,2,2,*a.shape[1:])
            return (z[:,1]-z[:,0]).reshape(-1,*a.shape[1:])
        y=1000*np.array([v['target'] for v in data])
        front=1000*np.array([v['front'] for v in data])
        response=delta(y)
        table={}
        for key in ALL:
            objects=[v[key] for v in data]
            predictions=np.array([v['lon'][:12] for v in objects])*1000
            raw=np.array([v['components'][2] for v in objects])*1000
            err=np.maximum(0.,raw)-front
            z=delta(predictions)
            mismatch=z-response
            if cold:
                allow=np.array([[all(v['components'][k]-v['buffer'][k]>.05+1e-12 for k in (0,1,j,j+1))
                          for j in (2,4)] for v in objects])
                assert allow.tolist()==[v['calibrated'] for v in objects]
            else:
                allow=np.array([v['calibrated'] for v in objects])
            assert all(v['calibrated'][1]==q['old']['calibrated'][1] for q,v in zip(data,objects))
            table[key]=dict(absolute=energy(predictions-y),change=energy(mismatch),
                amplitude=energy(z),median=float(np.median(abs(mismatch))),p90=float(np.quantile(abs(mismatch),.9)),
                sign=int(((np.sign(response)==np.sign(z))&(abs(response)>1e-6)).sum()),
                closer=int(((mismatch**2).sum(1)<(response**2).sum(1)).sum()),
                front_mae=float(abs(err).mean()),raw_front_mae=float(abs(raw-front).mean()),
                front_rmse=energy(err),front_change=energy(delta(err)),kept=(truth&allow).sum(0).tolist(),
                false=(~truth&allow).sum(0).tolist(),exact=int((truth==allow).all(1).sum()),
                lost=[[r['i'] for r in data if r['truth'][j] and not r[key]['calibrated'][j]] for j in (0,1)],
                unsafe=[[r['i'] for r in data if not r['truth'][j] and r[key]['calibrated'][j]] for j in (0,1)])
        result[name]=dict(n=len(data),positive=truth.sum(0).tolist(),zero=energy(response),
                          directions=int((abs(response)>1e-6).sum()),table=table)
    return result


def gates(m):
    allrows=m['all'];t=allrows['table'];primary=t['I']
    out={}
    for name in BATCHES[:-1]:
        v=m[name]
        out['response_'+name]=v['table']['I']['change']<min(v['zero'],v['table']['old']['change'])
    out.update(better_than_separate=primary['change']<t['S']['change'],
               better_than_joint=primary['change']<t['J']['change'],
               absolute=primary['absolute']<t['old']['absolute'],
               front=primary['front_mae']<t['old']['front_mae'],
               no_false=not any(primary['false']),
               retained=all(s>0 and 10*k>=9*s for k,s in zip(primary['kept'],allrows['positive'])),
               complete=allrows['n']==192,unchanged_a=all(primary[k][1]==t['old'][k][1] for k in ('lost','unsafe')))
    return out

