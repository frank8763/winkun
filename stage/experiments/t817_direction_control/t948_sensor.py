"""Record geometry on separate MjData, never provide it to either controller or warning head."""
from unittest.mock import patch
import numpy as np
import t945_surface as prior
import t947_range as sensor
from t946_calibration import contacts
from t915_pair import fixed

def snapshot(mj,m,d,pairs,qpos,cold):
    d.qpos[:]=qpos
    mj.mj_forward(m,d)
    raw=np.array([mj.mj_geomDistance(m,d,i,j,1.,None) for i,j in pairs])
    corrected=raw.copy()
    # The same measurement contract as T947. No clipping of negative non-contact distances.
    mask=(raw<=0)
    hit=contacts(d) if mask.any() else set()
    hi=raw.copy()
    count=0
    # All three posts have fixed world Z axes. The cross product norm used by
    # T947 is the horizontal norm of each box's local Z vector. Avoid 15
    # redundant general matrix products when the base rolls or pitches.
    aligned={i for i in (23,49,50,51,52) if np.hypot(d.geom_xmat[i,2],d.geom_xmat[i,5])<=1.000001e-10}
    for n,(i,j) in enumerate(pairs):
        if mask[n] or i in aligned:
            g,c,_=sensor.repair(m,d,i,j,float(raw[n]),(i,j) in hit,cold)
            corrected[n]=g
            hi[n]=min(1.,c['hi']) if c else g
            count+=int(c is not None)
    return np.r_[corrected.reshape(-1,3).min(0),raw.reshape(-1,3).min(0),hi.reshape(-1,3).min(0),count]

def measured(folder,s,arm,L,model,cal,c,h,centers,preview,mj):
    if preview:return prior.original(folder,s,arm,L,model,cal,c,h,centers,preview,mj)
    env=s.env;m=env.model
    pairs=prior.geometry_pairs(env)
    assert len(pairs)==78 and {i for i,j in pairs if m.geom_type[i]==6}=={23,49,50,51,52}
    assert np.array_equal(m.geom_quat[[j for _,j in pairs[:3]]],np.tile([1.,0.,0.,0.],(3,1)))
    data=mj.MjData(m)
    step=s.native.step_checked
    records=np.empty((c['limit']+1,30),dtype='<f8')
    def save(k):
        records[k,:20]=env.data.qpos
        records[k,20:]=snapshot(mj,m,data,pairs,env.data.qpos,False)
    save(0)
    def after(e,u):
        result=step(e,u)
        save(s.steps+1)
        return result
    with patch.object(s.native,'step_checked',after):
        row=prior.original(folder,s,arm,L,model,cal,c,h,centers,preview,mj)
    a=records[:s.steps+1]
    assert np.isfinite(a).all() and (a[:,26:29]>=a[:,20:23]-1e-9).all()
    name='geometry.npy'
    with (folder/name).open('xb') as f:np.save(f,a,allow_pickle=False)
    row['hashes'][name]=fixed.sha(folder/name)
    row.update(min_gap=float(a[:,20:23].min()),raw_min=float(a[:,23:26].min()),bounds=int(a[:,29].sum()))
    return row

def validate(ep,row,physical,ctx,card,tracks,p,guard):
    g=np.load(ep/'geometry.npy',allow_pickle=False,mmap_mode='r')
    n=len(physical)
    assert g.shape==(n+1,30) and np.isfinite(g).all()
    assert np.array_equal(g[1:,:2],physical[:,:2])
    assert np.array_equal(g[0,:2],card['pose'][:2])
    assert g[:,20:23].min()==row['min_gap'] and g[:,23:26].min()==row['raw_min']
    assert int(g[:,29].sum())==row['bounds'] and (g[:,29]>=0).all()
    widths=g[:,26:29]-g[:,20:23]
    assert widths.min()>=-1.e-9 and widths.max()<=.000100001
    if ctx is None:return 0
    mj,m,data,pairs=ctx
    _,centers=tracks(card)
    place=p.fixture(m,[m.geom(name).id for name in p.NAMES],centers)
    samples=set(range(0,n+1,100))|{n,n//2,int(g[:,29].argmax()),*map(int,np.argmin(g[:,20:29],axis=0))}
    for k in sorted(samples):
        guard();place(k)
        b=snapshot(mj,m,data,pairs,g[k,:20],True)
        np.testing.assert_allclose(b,g[k,20:],atol=2.e-8,rtol=0.)
    return len(samples)
