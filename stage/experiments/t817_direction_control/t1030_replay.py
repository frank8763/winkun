"""T1030. Three common command sequences and three within-side replays on copied state."""
import copy,math,os
from unittest.mock import patch
import numpy as np
from t952_trial import guard,fixed
import t915_pair as rig
import t948_sensor as sensor
CENTER=None
def replay(folder,env,mj,centers,initial,side,actual,saved):
    from training.e2e_phase10_lidar_v7_curriculum import stage9_runtime_fullplant_fix_v5_2 as plant
    m=env.model
    assert m.opt.timestep==.002 and env.frame_skip==1 and [env.id_lf_steer,env.id_rf_steer,env.id_lr_wheel,env.id_rr_wheel]==[0,1,2,3]
    assert len(actual)>=14 and initial.time==0 and side in (-1,1)
    place=rig.fixture(m,[m.geom(n).id for n in rig.NAMES],centers)
    arr=np.zeros((6,14,2),dtype='f4')
    arr[:3,:,0]=np.tanh(np.r_[np.full(4,.55),np.full(10,.55+.4)])
    arr[3:]=actual[:14]
    for k,sign in [(1,-1),(2,1)]:
        arr[k,4,1]=np.tanh(side*sign*.31)
        arr[3+k,4,1]=np.tanh(CENTER[1]+sign*.31)
    cmds=np.empty((6,14,4));series=np.empty((6,1400,6));hits=np.zeros(6,dtype=int)
    with (folder/'clone_steps.u8').open('xb',buffering=0) as ledger:
        for i,seq in enumerate(arr):
            guard();data=copy.copy(initial)
            assert not np.shares_memory(data.qpos,initial.qpos)
            for k,u in enumerate(seq):
                angle,mean,_,_=env._policy_to_commands(u)
                cmd=np.r_[plant.ackermann(angle),plant.rear_differential(angle,mean)]
                cmds[i,k]=np.clip(cmd,m.actuator_ctrlrange[:4,0],m.actuator_ctrlrange[:4,1])
                if i==3:np.testing.assert_allclose(cmds[i,k],saved[k],rtol=0,atol=2.e-10)
                for j in range(100):
                    if j%20==0:guard()
                    t=k*100+j;place(t+1)
                    data.ctrl[:4]=cmds[i,k]
                    mj.mj_step(m,data);ledger.write(b'1')
                    series[i,t]=data.qpos[[0,1,7,9,11,12]]
                    if not hits[i] and rig.base.ref.contacts(env,mj,data):hits[i]=t+1
    assert np.isfinite(series).all()
    with (folder/'replay.npz').open('xb') as f:
        np.savez_compressed(f,series=series,actions=arr,cmds=cmds,mu=CENTER,events=hits,initial=initial.qpos)
def measured(folder,s,arm,L,model,cal,c,h,centers,preview,mj):
    if preview:return sensor.measured(folder,s,arm,L,model,cal,c,h,centers,preview,mj)
    guard()
    root=fixed.RUNS/'t1030_mirror'
    # A fresh episode uses <4.5 MiB even before lossless packing. Reserve space for 16 writers and receipts.
    size=0
    for base,_,_ in os.walk(root):
        with os.scandir(base) as fs:
            for f in fs:
                try:
                    if f.is_file():size+=f.stat().st_size
                except FileNotFoundError:pass
    assert size<838*2**20,size
    step=s.native.step_checked;controls=[];init=[]
    def hook(e,u):
        if arm=='base' and s.steps==0:init.append(copy.copy(e.data))
        result=step(e,u)
        if s.steps%100==0 and s.steps<3000:controls.append(e.data.ctrl[:4].copy())
        return result
    with patch.object(s.native,'step_checked',hook):
        row=sensor.measured(folder,s,arm,L,model,cal,c,h,centers,preview,mj)
    with (folder/'control.npy').open('xb') as fp:np.save(fp,np.array(controls))
    if arm=='base':
        env=s.env;state=env.data.qpos.copy()
        with np.load(folder/'trace.npz',allow_pickle=False) as z:actual=z['actions']
        replay(folder,env,mj,centers,init[0],c['front_side'],actual,controls)
        rig.fixture(env.model,[env.model.geom(n).id for n in rig.NAMES],centers)(s.steps)
        assert np.array_equal(env.data.qpos,state)
    for f in (['control.npy','replay.npz','clone_steps.u8'] if arm=='base' else ['control.npy']):
        row['hashes'][f]=fixed.sha(folder/f)
    return row
