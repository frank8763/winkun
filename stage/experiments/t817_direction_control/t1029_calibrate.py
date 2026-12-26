"""Short-window actuator decomposition and outcome-blind displacement matching."""
import copy,math
import numpy as np
from unittest.mock import patch
from t952_trial import guard,fixed
import t915_pair as rig
import t948_sensor as sensor
CENTER=None
def calibrate(env,mj,centers,folder,mu,ctrl0,initial):
    from training.e2e_phase10_lidar_v7_curriculum import stage9_runtime_fullplant_fix_v5_2 as plant
    m=env.model;assert m.opt.timestep==.002 and env.frame_skip==1
    idx=[env.id_lf_steer,env.id_rf_steer,env.id_lr_wheel,env.id_rr_wheel]
    assert idx==[0,1,2,3] and env.max_wheel==5. and abs(env.max_steer-math.radians(25))<1e-12
    place=rig.fixture(m,[m.geom(n).id for n in rig.NAMES],centers)
    def controls(u,w):
        value=np.tanh(mu+np.array([u,w])).astype('f4')
        steer,wheel,_,_=env._policy_to_commands(value)
        cmd=np.r_[plant.ackermann(steer),plant.rear_differential(steer,wheel)]
        return np.clip(cmd,m.actuator_ctrlrange[:4,0],m.actuator_ctrlrange[:4,1])
    origin=controls(0.,0.)
    assert np.allclose(origin,ctrl0[:4],atol=1e-10,rtol=0),(origin,ctrl0)
    trials=[];design=[];series=[]
    with (folder/'clone_steps.u8').open('xb',buffering=0) as charged:
        def sample(label,u,w,which='both'):
            guard()
            q=copy.copy(initial)
            assert not np.shares_memory(q.qpos,initial.qpos)
            c=controls(u,w)
            if which=='front':c[2:]=origin[2:]
            if which=='diff':c[:2]=origin[:2]
            control=ctrl0.copy();control[:4]=c
            values=np.empty((100,10))
            for j in range(100):
                if j%10==0:guard()
                place(401+j);q.ctrl[:]=control
                mj.mj_step(m,q);charged.write(b'1')
                values[j,:6]=q.qpos[[0,1,7,9,11,12]]
                values[j,6:]=q.actuator_force[:4]
            trials.append(label);design.append([u,w,*c]);series.append(values)
            return float(q.qpos[0]-initial.qpos[0])
        sample('original',0.,0.)
        for sign in [-1,1]:
            for mode in ['front','diff','both']:sample(mode+str(sign),0.,.31*sign,mode)
        target=sample('drive',.4,0.)
        matches=[]
        for sign in [-1,1]:
            w=.31*sign
            lo,hi=-3.,.4
            low=sample('lo'+str(sign),lo,w);high=sample('hi'+str(sign),hi,w)
            for j in range(10):
                mid=(lo+hi)/2
                value=sample('bisect'+str(sign),mid,w)
                if value<target:lo=mid
                else:hi=mid
            matches.append([mid,w,float(low<=target<=high),value-target])
    place(401)
    assert len(series)==32 and np.isfinite(series).all()
    with (folder/'clone.npz').open('xb') as fp:
        np.savez_compressed(fp,initial=initial.qpos,mu=mu,names=np.array(trials),design=design,series=series,match=matches)
def measured(folder,s,arm,L,model,cal,c,h,centers,preview,mj):
    if preview:return sensor.measured(folder,s,arm,L,model,cal,c,h,centers,preview,mj)
    step=s.native.step_checked
    controls=[]
    def hook(e,u):
        capture=s.steps==400 and arm=='center'
        if capture:initial=copy.copy(e.data)
        result=step(e,u)
        if s.steps%100==0 and 400<=s.steps<3000:controls.append(e.data.ctrl[:4].copy())
        if capture:
            held=e.data.qpos.copy()
            calibrate(e,mj,centers,folder,CENTER.copy(),e.data.ctrl.copy(),initial)
            assert np.array_equal(e.data.qpos,held)
        return result
    with patch.object(s.native,'step_checked',hook):
        row=sensor.measured(folder,s,arm,L,model,cal,c,h,centers,preview,mj)
    with (folder/'control.npy').open('xb') as fp:np.save(fp,np.asarray(controls))
    for f in (['control.npy','clone.npz','clone_steps.u8'] if arm=='center' else ['control.npy']):
        row['hashes'][f]=fixed.sha(folder/f)
    return row
