"""Seven observable coordinates only. The solver retains the other components of its rollout."""
from t1178_engine import *
import cmath
CHANNELS=[53,54,55,113,114,115,116]
SCALE=np.array([1.,1.,2.,.5,.5,3.,3.])
LIMIT=np.array([2.,2.,2.,3.,3.,3.,3.])
def contract(m):
    audit.check_units(load(R/'t1097_returns/FIELD_UNIT_MAP.json'))
    ids=[m.actuator(s+'_front_steer_act').id for s in ['left','right']]
    js=m.actuator_trnid[ids,0]
    assert ids==[0,1] and m.jnt_qposadr[js].tolist()==[7,9] and m.jnt_dofadr[js].tolist()==[6,8]

def angle(q):
    w,x,y,z=map(float,q[3:7])
    return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))

def write_world(d,phi,X,Y):
    # Use the same final IEEE-754 rotation in both simulations. No forward or warmstart reset.
    c=math.cos(phi);s=math.sin(phi)
    d.qvel[0]=c*X-s*Y
    d.qvel[1]=s*X+c*Y

def hidden(d):
    return (d.time,d.qpos[[i for i in range(len(d.qpos)) if i not in (7,9)]].tobytes(),
            d.qvel[[i for i in range(len(d.qvel)) if i not in (0,1,5,6,8)]].tobytes(),
            d.qacc_warmstart.tobytes(),d.ctrl.tobytes())

def note(pre,post,row):
    encoded=np.array(row)[CHANNELS]
    assert np.isfinite(encoded).all() and (abs(encoded)<=LIMIT).all()
    after=abs((np.array(post)/SCALE).clip(-LIMIT,LIMIT)-encoded)
    assert np.max(after)<=1e-9
    return [list(map(float,np.array(post)-pre)),(abs(encoded)==LIMIT).astype(int).tolist(),after.tolist()]
