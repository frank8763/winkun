"""Dense time grid and train-only surface correction for U. Keep A unchanged."""
import numpy as np
from t1083_surface import projected
from t1074_model import apply
GEOM=('Dense','Tilt','Bound')
def calibrate(rows,ids,cold):
    vals=np.array([rows[i]['values'] for i in ids])
    # components of the signed approximation error, excluding body parts other than chassis
    if cold:
        bias=[float(np.median([v[2,j]-v[1,j] for v in vals])) for j in (0,1)]
        level=[max(bias[j],max(v[3,j]-v[1,j] for v in vals)) for j in (0,1)]
    else:
        bias=np.median(vals[:,2]-vals[:,1],0).tolist()
        level=np.maximum(bias,np.max(vals[:,3]-vals[:,1],0)).tolist()
    assert min(bias)>=0
    return dict(tilt=bias,envelope=level)
def decision(dense,kind,cal,base,cold):
    assert kind in GEOM
    point=np.array(dense)-(np.zeros(2) if kind=='Dense' else np.array(cal['tilt'])/1000.)
    v=apply(point.tolist(),base)
    if kind=='Bound':
        # Carry an explicit lower score. Do not move the physical 50 mm criterion.
        e=(np.array(cal['envelope'])-cal['tilt'])/1000.
        v['buffer']=v['buffer'][:2]+e.tolist()+v['buffer'][4:]
        if cold:
            lo=min(*np.subtract(base['components'][:2],base['buffer'][:2]),*np.subtract(dense,np.array(cal['envelope'])/1000))
        else:lo=min(np.subtract(v['components'],v['buffer'])[:4])
        v['adjusted'][0]=float(lo)
        v['calibrated'][0]=bool(lo>.05+1e-12)
    assert v['adjusted'][1]==base['adjusted'][1] and v['calibrated'][1]==base['calibrated'][1]
    return v
def score(lon,original,d,base,cal,cold,variants=False):
    p=np.asarray(original).copy();p[:,0]=lon
    dense=projected(p,d,cold,1).min(0)
    keys=GEOM if variants else ('Bound',)
    return {k:dict(**decision(dense,k,cal,base,cold),lon=lon.tolist()) for k in keys}
def synthetic():
    base=dict(components=[.1,.1,.1,.1,.1,.12],buffer=[0.]*6,adjusted=[.1,.1],joint=[.1,.1],calibrated=[True,True])
    q=dict(envelope=[.1,.1],tilt=[.03,.03])
    for c in (False,True):
        d=decision([.05010,.070],'Bound',q,base,c)
        assert d['calibrated']==[False,True] and d['point']==[True,True]
        assert decision([.05011,.070],'Bound',q,base,c)['calibrated']==[True,True]
    return dict(edge=True,fixed_A=True)
