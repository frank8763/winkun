"""A read-only surface sensor. Never alters native contacts or physical state."""
import math
import numpy as np
import t946_geometry as hull

def box_cylinder(m,d,i,j):
    R=d.geom_xmat[i].reshape(3,3)
    axis=d.geom_xmat[j].reshape(3,3)[:,2]
    if np.linalg.norm(np.cross(R[:,2],axis))>1.e-10:return None
    xyz=np.abs((d.geom_xpos[j]-d.geom_xpos[i])@R)-m.geom_size[i]
    a,b,z=xyz
    radial=math.hypot(max(a,0.),max(b,0.))+min(max(a,b),0.)-m.geom_size[j,0]
    axial=z-m.geom_size[j,1]
    return math.hypot(max(radial,0.),max(axial,0.))+min(max(radial,axial),0.)

def repair(m,d,i,j,raw,contact,cold=False):
    if m.geom_type[i]==6 and m.geom_type[j]==5:
        exact=box_cylinder(m,d,i,j)
        if exact is not None:
            return min(1.,float(exact)),None,'analytic'
    if raw<=0 and not contact:
        proof=hull.certificate(m,d,i,j)
        if cold:hull.validate(m,d,i,j,proof)
        return min(1.,proof['lo']),proof,'interval'
    return raw,None,'native'

def measure(mj,m,d,i,j,contacts,cold=False):
    line=np.zeros(6)
    raw=mj.mj_geomDistance(m,d,i,j,1.,line)
    assert math.isfinite(raw)
    gap,proof,method=repair(m,d,i,j,raw,(i,j) in contacts,cold)
    return dict(raw=raw,gap=gap,method=method,proof=proof,witness=float(np.linalg.norm(line[:3]-line[3:])))
