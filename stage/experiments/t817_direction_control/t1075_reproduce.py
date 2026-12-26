"""Offline supplement. Recompute motion predictions and endpoint counts without fitting."""
import json,hashlib
from pathlib import Path
import numpy as np

def dot2(a,b):return float(np.mean(a*b))
def rms(a):return float(np.sqrt(dot2(a,a)))
def delta(x):
    i=np.flatnonzero(np.arange(len(x))%4<2)
    return x[i+2]-x[i]


def predict(model,features):
    x=np.asarray(features)
    a=(x[:,1:]-model['norm']['mu'])/model['norm']['sd']
    h=a[:,[0,1,2,3,4,5,26,27,25,22]]
    v=x[:,0:1]
    nominal=.058*.2*np.arange(1,33)
    b=np.c_[np.ones(len(x)),a]
    u=v*np.c_[np.ones(len(x)),h]
    level=b@np.asarray(model['level']).T+nominal
    return dict(B=level,S=level+v*np.asarray(model['constant']),
                I=level+u@np.asarray(model['slope']).T,
                J=nominal+np.c_[b,u]@np.asarray(model['joint']).T)


def performance(truth,lower):
    t=np.asarray(truth,dtype=bool)
    a=np.asarray(lower)>.05+1e-12
    i=np.flatnonzero(np.arange(len(t))%4<2)
    def swap(z):
        s=z[:,1].astype(int)-z[:,0]
        return s[i]*s[i+2]<0
    correct=(a==t).all(1)
    return dict(kept=(a&t).sum(0).tolist(),false=(a&~t).sum(0).tolist(),exact=int(correct.sum()),
                swaps=i[swap(t)].tolist(),caught=i[swap(t)&correct[i]&correct[i+2]].tolist(),
                fake=i[~swap(t)&swap(a)].tolist())


def audit_projection(p,forecast):
    # Each variant uses measured post-fork motion except for I itself.
    truth=np.asarray(p['target'])
    partner=np.arange(64)^2
    shift=truth-forecast
    common=(shift+shift[partner])/2
    series=dict(I=forecast,mean=forecast+common,difference=truth-common,both=truth)
    changes=lambda x:np.diff(x,axis=1,prepend=0.)
    for key,lo,hi in [('early',0,6),('late',6,12),('tail',12,32)]:
        v=changes(forecast)
        v[:,lo:hi]=changes(truth)[:,lo:hi]
        series[key]=v.cumsum(axis=1)
    dt=np.arange(1,321)*.02
    def project(row,lon):
        x,y,h=row['origin']
        knots=np.column_stack([lon,row['lateral_yaw']])
        a,b,yaw=[np.interp(dt,np.arange(33)*.2,np.r_[0.,v]) for v in knots.T]
        car=x+1j*y+(a+1j*b)*np.exp(1j*h)
        u,v,w,r=np.array(row['people']).T[:,:,None]
        q=(u+1j*(v+w*dt)-car)*np.exp(-1j*(h+yaw))
        point=q.real.clip(-.43,.43)+1j*q.imag.clip(-.27,.27)
        lower=(abs(q-point)-r).min(axis=1)
        return [min(*row['past'],*lower),row['A']]
    verified={}
    for key,z in series.items():
        verified[key]=[project(row,x) for row,x in zip(p['geometry'],z,strict=True)]
        np.testing.assert_allclose(verified[key],p['lower'][key],rtol=0,atol=1e-9)
    return verified


def summary(d):
    dev=d['development']
    x=np.array(dev['features'])
    preds=[predict(m,x[i*64:(i+1)*64]) for i,m in enumerate(d['models'][:3])]
    y=np.array(dev['truth_x'])*1000.
    estimate={k:np.vstack([v[k][:,:12] for v in preds])*1000 for k in ('B','S','I','J')}
    estimate['old']=np.array(dev['old'])*1000
    for k,z in estimate.items():
        np.testing.assert_allclose(z,np.asarray(dev['x_check'][k])*1000,atol=1e-7,rtol=0)
    response=delta(y);baseline=delta(estimate['B']);extra=delta(estimate['I'])-baseline
    out=dict(development={},bounds={},retrospective={})
    for name,sl in [('early',slice(0,6)),('late',slice(6,12)),('full',slice(None))]:
        e=extra[:,sl];res=(response-baseline)[:,sl]
        linear=-2*dot2(e,res);quad=dot2(e,e)
        np.testing.assert_allclose(rms(e-res)**2-rms(res)**2,linear+quad,atol=1e-10,rtol=0)
        out['bounds'][name]=dict(linear=linear,quadratic=quad,change=quad+linear)
    for k,z in estimate.items():
        m=dict(point=rms(z-y),change=rms(delta(z-y)),amplitude=rms(delta(z)),
               kept=performance(dev['truth'],dev['lower'][k])['kept'],
               false=performance(dev['truth'],dev['lower'][k])['false'])
        out['development'][k]=m
    for tag,p in d['panels'].items():
        calc=predict(d['models'][3],p['features'])
        t=np.asarray(p['target'])[:,:12]*1000.
        for k,v in calc.items():
            np.testing.assert_allclose(v,p['x_check'][k],atol=1e-9,rtol=0)
        verified=audit_projection(p,calc['I'])
        arms={k:performance(p['truth'],z) for k,z in verified.items()}
        error={k:delta(v[:,:12]*1000-t) for k,v in calc.items()}
        diff=(error['I']**2).mean(1)-(error['B']**2).mean(1)
        assert np.min(np.abs(diff))>1.e-10
        gains=diff<0
        by={}
        for c in range(2):
            mask=np.array(p['policy'])[np.arange(64)%4<2]==c
            by[str(c)]={k:rms(v[mask]) for k,v in error.items()}
            by[str(c)]['wins']=int(gains[mask].sum())
        i=np.flatnonzero(np.arange(64)%4<2)
        ix={int(start):k for k,start in enumerate(i)}
        paired=[(gains[ix[int(j)]],gains[ix[int(j+4)]]) for j in i if not j&4]
        counts=[sum(int(a)+2*int(b)==n for a,b in paired) for n in range(4)]
        assert sum(counts)==16
        out['retrospective'][tag]=dict(arms=arms,matched=counts,policy=by,
            net_mse_mm2=diff.tolist(),case_mm={str(j):{k:1000*float(v[j][0]) for k,v in verified.items()}
                                             for j in (3,9,11,36,38)})
    return out


def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:same(a[k],b[k])
    elif isinstance(a,list):
        for v,w in zip(a,b,strict=True):same(v,w)
    elif isinstance(a,float):assert abs(a-b)<1e-7
    else:assert a==b


if __name__=='__main__':
    assert __debug__
    root=Path(__file__).resolve().parent
    for line in (root/'SHA256SUMS.txt').read_text().splitlines():
        digest,name=line.split('  ')
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
    out=summary(json.loads((root/'motion.json').read_text()))
    same(out,json.loads((root/'expected.json').read_text()))
    print(json.dumps(out,indent=2))
    print('PASS | 192 development starts | 128 retrospective starts | no fitting')

