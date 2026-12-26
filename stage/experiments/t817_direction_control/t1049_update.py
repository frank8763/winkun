"""Observation-only fixed readout. No geometry, metadata or outcome input."""
import numpy as np
from t1007_features import arc
from t1031_risk import feature
def updated(frames,cold=False):
    x=np.asarray(frames,dtype=float)
    if len(x)!=8:return None,False
    assert x.shape==(8,120) and np.isfinite(x).all()
    old=feature(x[[0,1,2,3,4,7]],True,cold)
    if old is None:return None,False
    a=arc(x[[0,1,2,5,4,6]],1,cold)
    if a is None:return old,False
    (_,_,distance,raw,_),_=a
    speed=2.*raw
    old[7:10]=[distance+.4*speed,speed,distance/speed+.4]
    return old,True
