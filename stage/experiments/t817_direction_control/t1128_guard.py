"""Fail closed on cold-baseline provenance and non-layout vehicle settings."""
from pathlib import Path
import hashlib,gzip,json
import numpy as np
import t1091_r1_exporter as x
O=x.RUNS/'t1128_factory'
PATCH='349c988bbdf19a6557be9c86070d8515a088f98b3a14dcb20de5e36730f6f3b8'
ARCHIVE='1309b8394a1d5edcb76723aa8d00468906e3692b1c7f4f7935a8ce14fad554d9'
FIELDS="""geom_type geom_bodyid geom_contype geom_conaffinity geom_condim geom_margin geom_gap geom_friction
geom_solref geom_solimp geom_priority geom_quat body_parentid body_weldid body_pos body_quat body_mass body_inertia
body_ipos body_iquat body_jntadr body_jntnum body_contype body_conaffinity jnt_bodyid jnt_type jnt_axis jnt_pos
jnt_qposadr jnt_dofadr jnt_limited jnt_range dof_damping dof_frictionloss dof_armature actuator_trnid actuator_trntype
actuator_gainprm actuator_biasprm actuator_gear actuator_ctrllimited actuator_ctrlrange actuator_forcelimited
actuator_forcerange pair_geom1 pair_geom2 exclude_signature""".split()
def validate_bytes(blob,expected=PATCH):
    h=hashlib.sha256(blob).hexdigest()
    if h!=PATCH or h!=expected:raise ValueError('wrong cold baseline hash')
    return h
def load_baseline():
    import mujoco as mj
    raw=(O/'patched.mjb').read_bytes()
    validate_bytes(raw)
    archive=(x.RUNS.parent/'t444_paired_retention/geometry.mjb.gz').read_bytes()
    if hashlib.sha256(archive).hexdigest()!=ARCHIVE or gzip.decompress(archive)!=raw:
        raise ValueError('independent assembly archive mismatch')
    m=mj.MjModel.from_binary_path('assembled.mjb',assets={'assembled.mjb':raw})
    if m.opt.timestep!=.002 or m.actuator_gainprm[:2,0].tolist()!=[2400.,2400.]:
        raise ValueError('assembled model timing or gain mismatch')
    return m
def settings(m):
    d={field:getattr(m,field).tolist() for field in FIELDS}
    active=np.flatnonzero(m.geom_bodyid)
    for tag in ['geom_pos','geom_size']:d['vehicle_'+tag]=getattr(m,tag)[active].tolist()
    d.update(timestep=float(m.opt.timestep),cone=int(m.opt.cone),noslip=int(m.opt.noslip_iterations),
             geom_names=[m.geom(i).name for i in range(m.ngeom)],actuator_names=[m.actuator(i).name for i in range(m.nu)])
    return d
def require_assembly(m,reference):
    actual=settings(m)
    errors=sorted(k for k in set(reference)|set(actual) if actual.get(k)!=reference.get(k))
    if errors:raise ValueError('configuration mismatch: '+','.join(errors))
    return x.digest(actual)
def require_card(m,c):
    if len(c['origin'])!=5 or len(c['radius'])!=5:raise ValueError('expected five posts')
    for j,(p,r) in enumerate(zip(c['origin'],c['radius'])):
        q=m.geom(f'real_circle_obs_{j}')
        if q.pos.tolist()!=[*p,.25] or q.size[:2].tolist()!=[r,.25] or int(m.geom_type[q.id])!=5:
            raise ValueError('initial post placement mismatch')
    return True
