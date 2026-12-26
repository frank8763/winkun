"""Canonical last-bit writes only. Independent physical proposals are checked before modification."""
from t1181_state import *
W=[7,9,10,11]
def wheel_contract(m):
    contract(m)
    js=[m.joint(z+'_wheel_joint').id for z in ['left_front','right_front','left_rear','right_rear']]
    assert js==[2,4,5,6] and m.jnt_dofadr[js].tolist()==W and m.jnt_qposadr[js].tolist()==[8,10,11,12]
    assert np.all(m.jnt_axis[js]==[0,1,0]) and np.all(m.jnt_pos[js]==0)
    assert np.all(m.geom_size[[25,27,29,31],0]==.12) and np.all(m.geom_pos[[25,27,29,31]]==0)
    assert np.array_equal(m.jnt_bodyid[js],m.geom_bodyid[[25,27,29,31]])
    assert np.all(m.body_quat[1:8]==[1,0,0,0])
    assert np.all(m.body_pos[[3,5]]==0)
    assert m.body_pos[[2,4,6,7]].tolist()==[[.30,.27,-.12],[.30,-.27,-.12],[-.30,.27,-.12],[-.30,-.27,-.12]]
    assert m.opt.timestep==.002 and m.opt.integrator==mj.mjtIntegrator.mjINT_EULER
    assert m.actuator_trnid[2:4,0].tolist()==[5,6] and np.all(m.actuator_biasprm[2:4,2]==-35.)
    assert np.all(m.actuator_forcerange[2:4]==[-120.,120.])

def ordered(q,v):
    phi=angle(q);c=math.cos(phi);s=math.sin(phi)
    vx=c*float(v[0])+s*float(v[1]);vy=c*float(v[1])-s*float(v[0]);w=float(v[5])
    return [(vx-w*y)*math.cos(d)+(vy+w*x)*math.sin(d) for x,y,d in [
        (.3,.27,float(q[7])),(.3,-.27,float(q[9])),(-.3,.27,0.),(-.3,-.27,0.)]]

def store_rate(d,q0,v0,u0,u1,candidate):
    def protected():
        return d.time,d.qpos.tobytes(),np.delete(d.qvel,W).tobytes(),d.qacc_warmstart.tobytes(),d.ctrl.tobytes()
    fixed=protected()
    a=np.array(ordered(q0,v0));b=np.array(ordered(d.qpos,d.qvel))
    old=d.qvel[W].copy()
    assert np.array_equal(old,v0[W])
    new=old+(b-a)/.12
    assert max(np.max(abs(i-j)) for i,j in [(a,u0),(b,u1),(new,candidate)])<1e-10
    d.qvel[W]=new
    assert protected()==fixed and np.max(abs((.12*old-a)-(.12*d.qvel[W]-b)))<=1e-10
    return dict(before=old.tolist(),after=new.tolist(),u_before=a.tolist(),u_after=b.tolist(),
                slip_before=(.12*old-a).tolist(),slip_after=(.12*new-b).tolist(),
                v=d.qvel[:12].tolist(),q=d.qpos[:13].tolist())
