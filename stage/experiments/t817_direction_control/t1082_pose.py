"""Truth substitution for attribution only. Fixed 3.6 s geometry, U branch."""
import math,io,itertools
import numpy as np
from t990_confirm import _unpack,_read
from t1074_model import apply,project
KEYS=('none','X','Y','XY','H','XH','YH','XYH')
def effects(a,cold):
    if cold:
        e=[0.,0.,0.]
        for order in itertools.permutations(range(3)):
            mask=0
            for j in order:
                nxt=mask+2**j
                e[j]+=(a[nxt]-a[mask])/6
                mask=nxt
    else:
        e=[math.fsum((a[i|k]-a[i])*(1/3 if i in (0,7-k) else 1/6) for i in range(8) if not i&k) for k in (1,2,4)]
    assert abs(sum(e)-(a[-1]-a[0]))<1e-9
    return list(map(float,e))

def measured(path,cold):
    d=_read(path/'DONE.json')
    assert d['steps']>=5000 and d['arm']=='unbraked'
    g=np.load(io.BytesIO(_unpack(path,d,'geometry.npy',240)),allow_pickle=False)[:,20:23]
    if cold:
        with np.load(path/'trace.npz',allow_pickle=False) as f:q=f['poses'][18:51]
        u=(q[1:,0]-q[0,0])+1j*(q[1:,1]-q[0,1])
        z=u*np.exp(-1j*q[0,2])
        y=np.array([z.real,z.imag,q[1:,2]-q[0,2]]).T
        gap=[min(v) for v in g.T]
        times=[next(i for i,z in enumerate(v) if z==minval) for v,minval in zip(g.T,gap)]
    else:
        q=np.frombuffer(_unpack(path,d,'physics.f64',136),'<f8').reshape(-1,17)[1799:5000:100,:3]
        s,c=math.sin(q[0,2]),math.cos(q[0,2])
        y=(q[1:]-q[0])@np.array([[c,-s,0],[s,c,0],[0,0,1]])
        gap=g.min(0);times=g.argmin(0)
    assert y.shape==(32,3)
    return y,dict(whole_mm=float(min(gap))*1000,ticks=list(map(int,times)),steps=d['steps'],
           future_mm=(g[1801:5001,:2].min(0)*1000).tolist(),sampled_mm=(g[1810:5001:10,:2].min(0)*1000).tolist())

def case(i,path,scene,early,later,cold):
    y,obs=measured(path,cold)
    original=early['Multi']
    first=np.array(original['lon'])
    result={}
    for when,j in [('early',None),('refresh','9')]:
        p=np.array(scene['motion']['pose'])
        z=first.copy()
        check=original['adjusted']
        if j:
            traj=later[j]['pred']['Multi'][i]
            z[12:]+=traj[-1]/1000-z[11]
            z[:12]=np.array(traj)/1000
            check=later[j]['rows'][i]['Multi']['score']
        p[0,:,0]=z
        variants={}
        for k,name in enumerate(KEYS):
            w=p.copy()
            if cold:
                for l in range(32):
                    for b,letter in enumerate('XYH'):
                        if letter in name:w[0,l,b]=y[l,b]
            else:
                for b in range(3):
                    if k&(1<<b):w[0,:,b]=y[:,b]
            part=project(w[0,:,0],w,scene['alignment'],cold)
            v=apply(part,original)
            assert v['adjusted'][1]==original['adjusted'][1]
            if not k:np.testing.assert_allclose(v['adjusted'],check,atol=1e-10,rtol=0)
            variants[name]=v
        scores=[variants[k]['adjusted'][0]*1000 for k in KEYS]
        result[when]=dict(variants=variants,mm=scores,contribution=effects(scores,cold))
    np.testing.assert_allclose(result['early']['mm'][-1],result['refresh']['mm'][-1],atol=1e-9,rtol=0)
    return dict(i=i,observed=obs,**result)

def summarize(items,when,cold):
    a=np.array([z[when]['contribution'] for z in items])
    vals=np.array([z[when]['mm'] for z in items])
    actual=np.array([z['observed']['whole_mm'] for z in items])
    def row(d):
        av=math.fsum(float(v) for v in d)/len(d) if cold else float(d.mean())
        return dict(mean=av,mae=float(abs(d).mean()),median=float(np.median(abs(d))),p90=float(np.quantile(abs(d),.9)))
    return dict(contribution={k:row(z) for k,z in zip('XYH',a.T)},residual=row(vals[:,-1]-actual),
        dominant=np.bincount(np.argmax(abs(a),axis=1),minlength=3).tolist(),
        gap_errors={k:row(z-actual) for k,z in zip(KEYS,vals.T)})

def synthetic():
    fn=[0.,1.,2.,6.,-3.,-2.,-1.,3.]
    for c in (True,False):np.testing.assert_allclose(effects(fn,c),[2.5,3.5,-3.],rtol=0,atol=1e-12)
    return dict(order_invariant=True,entries=8)
