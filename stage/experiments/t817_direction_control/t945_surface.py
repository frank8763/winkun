"""Sample physical collision-shape distances on a separate forward-only MjData."""
from unittest.mock import patch
import numpy as np
import t915_pair as replay

original = replay.episode
STRIDE = 10
MARGIN = .05

def geometry_pairs(env):
    model = env.model
    moving = [model.geom(name).id for name in replay.NAMES[:3]]
    return [(i,j) for i in range(model.ngeom) if int(model.geom_bodyid[i]) in env.robot_body_ids
            for j in moving if (model.geom_contype[i] & model.geom_conaffinity[j]) or (model.geom_contype[j] & model.geom_conaffinity[i])]

def distances(mj,model,data,pairs,qpos):
    data.qpos[:]=qpos
    mj.mj_forward(model,data)
    return [mj.mj_geomDistance(model,data,i,j,1.,None) for i,j in pairs]

def measured(folder,s,arm,L,model,cal,c,h,centers,preview,mj):
    if preview:return original(folder,s,arm,L,model,cal,c,h,centers,preview,mj)
    env=s.env
    pairs=geometry_pairs(env)
    assert len(pairs)>=3 and {i for _,i in pairs}=={env.model.geom(n).id for n in replay.NAMES[:3]}
    scratch=mj.MjData(env.model)
    frames=[];poses=[];gaps=[];step=s.native.step_checked
    def save(k):
        frames.append(k);poses.append(env.data.qpos.copy())
        gaps.append(distances(mj,env.model,scratch,pairs,poses[-1]))
    save(0)
    def observe(e,u):
        ret=step(e,u);k=s.steps+1
        if k%STRIDE==0:save(k)
        return ret
    with patch.object(s.native,'step_checked',observe):
        row=original(folder,s,arm,L,model,cal,c,h,centers,preview,mj)
    if frames[-1]!=s.steps:save(s.steps)
    with (folder/'surface.npz').open('xb') as f:
        np.savez_compressed(f,frames=frames,qpos=poses,gaps=gaps,pairs=pairs)
    gaps=np.asarray(gaps);assert np.isfinite(gaps).all() and gaps.max()<=1.
    row['surface']=float(gaps.min());row['hashes']['surface.npz']=replay.fixed.sha(folder/'surface.npz')
    return row

def check(ep,row,physical):
    with np.load(ep/'surface.npz') as src:
        times=src['frames'];qpos=src['qpos'];gaps=src['gaps'];pairs=src['pairs']
    assert np.array_equal(times,np.unique(np.r_[np.arange(0,len(physical)+1,STRIDE),len(physical)]))
    assert gaps.shape==(len(times),len(pairs)) and qpos.shape[0]==len(times)
    np.testing.assert_allclose(qpos[1:,:2],physical[times[1:]-1,:2],atol=1e-10,rtol=0)
    assert row['surface']==float(gaps.min()) and np.isfinite(gaps).all()
    return times,qpos,gaps,pairs
