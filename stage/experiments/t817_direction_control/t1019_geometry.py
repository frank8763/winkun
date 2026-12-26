"""Existing observations only. Pose and script are accessed by metrics(), never align()."""
import math,sys
from pathlib import Path
import numpy as np
import t1007_features as feat
from paper_20261216.supplement.scan_features import features
def angles(x,cold):
    if cold:
        w=[2.*float(z) for z in x[:,55]]
        return np.array([math.fsum(.1*(w[j-1]+w[j]) for j in range(1,k+1)) for k in range(6)])
    return np.r_[0.,np.cumsum(.2*(x[1:,55]+x[:-1,55]))]
def align(scan,commands,old,cold):
    if old is None:return None
    a=np.asarray(scan,float).copy()
    assert a.shape==(6,59)
    yaw=angles(a,cold)
    if cold:
        for row,h in zip(a,yaw):
            row[49],row[50]=-math.sin(h),math.cos(h)
        try:q=features(a,commands)
        except (AssertionError,ValueError,IndexError):return None
    else:
        x=np.zeros((6,120));x[:,:57]=a[:,:57];x[:,:48]=1.-a[:,:48]
        x[:,49],x[:,50]=-np.sin(yaw),np.cos(yaw)
        q=feat.observation(x,np.array(commands),False)
    if q is None:return None
    return list(map(float,q[:10]))+list(old[10:])
def metrics(scan,prior,new,pose,card,cold):
    x=np.array(scan);goal=x[:,51:53]
    assert np.max(abs(x[:,[50,49]]-goal/np.linalg.norm(goal,axis=1)[:,None]))<2e-7
    theta=angles(x,cold)[-1];true=pose[-1,2]-pose[0,2]
    old=math.atan2(x[0,49],x[0,50])-math.atan2(x[-1,49],x[-1,50])
    result={}
    for label,est,yaw in [('split',prior,old),('aligned',new,theta)]:
        val={'yaw_mrad':abs(float(true-yaw))*1000}
        for j,side in enumerate(['front','rear']):
            ref=abs(card['org'][j][1]-card['pose'][1])-.219
            v=abs(card['paths'][j][1][2])
            val[side+'_mm']=abs(est[5*j+2]-ref)*1000
            val[side+'_mmps']=abs(est[5*j+3]-v)*1000
        result[label]=val
    return result
def summary(data):
    return {k:{name:[float(np.mean(v)),float(np.median(v)),float(np.quantile(v,.95))]
        for name in data[0][k] for v in [[r[k][name] for r in data]]} for k in data[0]}
