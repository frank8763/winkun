"""T1034. Mirror control histories, drive-only and steering-only commands and full traces on copied state."""
import copy,math,os
from unittest.mock import patch
import numpy as np
from t952_trial import guard,fixed
import t915_pair as rig
import t948_sensor as sensor
CENTER=None
def replay(folder,env,mj,centers,initial,side,index):
    from training.e2e_phase10_lidar_v7_curriculum import stage9_runtime_fullplant_fix_v5_2 as plant
    m=env.model
    assert m.opt.timestep==.002 and env.frame_skip==1 and [env.id_lf_steer,env.id_rf_steer,env.id_lr_wheel,env.id_rr_wheel]==[0,1,2,3]
    import t1034_pairs as plan
    assert initial.time==0 and side in (-1,1)
    place=rig.fixture(m,[m.geom(n).id for n in rig.NAMES],centers)
    def fetch(i):
        ep=plan.loc('measure',2*i);row=plan.read(ep/'DONE.json')
        assert row['key']==f'L{i:02d}' and row['arm']=='base'
        for name in ['means.npy','trace.npz','control.npy']:assert fixed.sha(ep/name)==row['hashes'][name]
        with np.load(ep/'trace.npz',allow_pickle=False) as z:a=z['actions'][:14]
        return a,np.load(ep/'means.npy',allow_pickle=False)[1],np.load(ep/'control.npy',allow_pickle=False)[:14]
    actual,own,saved=fetch(index);foreign,steer,_=fetch(index^1)
    foreign[:,1]*=-1
    arr=np.tile(actual[None,:,:],(12,1,1))
    for block,sl in enumerate([slice(0,0),slice(0,1),slice(1,2),slice(None)]):
        arr[3*block:3*block+3,:,sl]=foreign[:,sl]
        for j,sign in enumerate((0,-1,1)):
            if sign:arr[3*block+j,4,1]=np.tanh((-steer if block>=2 else own)+side*sign*.31)
    cmds=np.empty((12,14,4));series=np.empty((12,1400,6));hits=np.zeros(12,dtype=int)
    with (folder/'clone_steps.u8').open('xb',buffering=0) as ledger:
        for i,seq in enumerate(arr):
            guard();data=copy.copy(initial)
            assert not np.shares_memory(data.qpos,initial.qpos)
            for k,u in enumerate(seq):
                angle,mean,_,_=env._policy_to_commands(u)
                cmd=np.r_[plant.ackermann(angle),plant.rear_differential(angle,mean)]
                cmds[i,k]=np.clip(cmd,m.actuator_ctrlrange[:4,0],m.actuator_ctrlrange[:4,1])
                if i==0:np.testing.assert_allclose(cmds[i,k],saved[k],rtol=0,atol=2.e-10)
                for j in range(100):
                    if j%20==0:guard()
                    t=k*100+j;place(t+1)
                    data.ctrl[:4]=cmds[i,k]
                    mj.mj_step(m,data);ledger.write(b'1')
                    series[i,t]=data.qpos[[0,1,7,9,11,12]]
                    if not hits[i] and rig.base.ref.contacts(env,mj,data):hits[i]=t+1
    assert np.isfinite(series).all()
    with (folder/'replay.npz').open('xb') as f:
        np.savez_compressed(f,series=series,actions=arr,cmds=cmds,events=hits,initial=initial.qpos)
def measured(folder,s,arm,L,model,cal,c,h,centers,preview,mj):
    if preview:return sensor.measured(folder,s,arm,L,model,cal,c,h,centers,preview,mj)
    guard()
    root=fixed.RUNS/'t1034_factor'
    # A fresh episode uses <4.5 MiB even before lossless packing. Reserve space for 16 writers and receipts.
    size=0
    for base,_,_ in os.walk(root):
        with os.scandir(base) as fs:
            for f in fs:
                try:
                    if f.is_file():size+=f.stat().st_size
                except FileNotFoundError:pass
    assert size<378*2**20,size
    do_clone=arm=="unbraked" and c["index"]%8<2
    step=s.native.step_checked;controls=[];init=[]
    def hook(e,u):
        if do_clone and s.steps==0:init.append(copy.copy(e.data))
        result=step(e,u)
        if s.steps%100==0 and s.steps<3000:controls.append(e.data.ctrl[:4].copy())
        return result
    with patch.object(s.native,'step_checked',hook):
        row=sensor.measured(folder,s,arm,L,model,cal,c,h,centers,preview,mj)
    with (folder/'control.npy').open('xb') as fp:np.save(fp,np.array(controls))
    extra=[]
    if arm=='base':
        with (folder/'means.npy').open('xb') as fp:np.save(fp,CENTER)
        extra.append('means.npy')
    if do_clone:
        env=s.env;state=env.data.qpos.copy()
        replay(folder,env,mj,centers,init[0],c['front_side'],c['index'])
        rig.fixture(env.model,[env.model.geom(n).id for n in rig.NAMES],centers)(s.steps)
        assert np.array_equal(env.data.qpos,state)
        extra.extend(['replay.npz','clone_steps.u8'])
    for f in ['control.npy',*extra]:row['hashes'][f]=fixed.sha(folder/f)
    return row
