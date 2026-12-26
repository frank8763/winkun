"""Measure Stage arm motion and height at archived native checkpoints."""

import ast
import inspect
import math
from pathlib import Path
import sys
import textwrap
from unittest.mock import patch

import numpy as np

import memory_weighted_vehicle_envelope as previous

core = previous.core
DOC = previous.DOC.with_name("arm_height_audit")
RUN = previous.RUN.with_name(DOC.name)


def method_record(method):
    source = textwrap.dedent(inspect.getsource(method))
    path = Path(inspect.getfile(method)).resolve()
    assert "stage" in str(path).lower() or path.is_relative_to(core.ROOT)
    syntax = ast.parse(source)
    calls = sorted({ast.unparse(n.func) for n in ast.walk(syntax) if isinstance(n, ast.Call)})
    writes = [ast.unparse(n) for n in ast.walk(syntax) if isinstance(n, (ast.Assign, ast.AugAssign))
              and any(x in ast.unparse(n).split("=")[0] for x in ("qpos", "qvel", "ctrl", "eq_active"))]
    return dict(path=str(path), source_sha256=core.sha(source.encode()), function=method.__qualname__,
                calls=calls, state_writes=writes)


def geom_width(mujoco, model, data, g, direction, audit):
    rotation = data.geom_xmat[g].reshape(3, 3)
    size = model.geom_size[g]
    kind = mujoco.mjtGeom
    t = model.geom_type[g]
    u = rotation.T @ direction
    if t == kind.mjGEOM_SPHERE:
        return size[0]
    if t == kind.mjGEOM_CAPSULE:
        return size[0] + size[1]*abs(u[2])
    if t == kind.mjGEOM_BOX:
        return math.fsum(abs(x)*s for x,s in zip(u,size,strict=True)) if audit else abs(u) @ size
    if t == kind.mjGEOM_CYLINDER:
        return size[0]*math.hypot(*u[:2]) + size[1]*abs(u[2])
    raise ValueError(f"Unsupported locked geometry {g}: {t}")


def endpoints(env, mujoco, auth, audit, guard):
    model = env.model
    topology = core.read(core.ROOT/auth["topology"])
    joints = [j["id"] for j in topology["joints"] if j["name"] and j["name"].startswith("fr3_joint")]
    assert len(joints) == 7
    q_indices = [int(model.jnt_qposadr[j]) for j in joints]
    v_indices = [int(model.jnt_dofadr[j]) for j in joints]
    geoms = [g["id"] for g in topology["geometries"] if any(j in joints for j in g["ancestor_joints"])]
    assert len(geoms) == 18
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state_size = mujoco.mj_stateSize(model,state_spec)
    scratch = mujoco.MjData(model)
    roundtrip = np.empty(state_size)
    qpos = np.empty(model.nq)
    qvel = np.empty(model.nv)
    vertical = np.array([0.,0.,1.])
    snapshots = []
    for row in auth["trajectories"]:
        guard()
        path = core.ROOT/row["path"]
        with np.load(path,allow_pickle=False) as arrays:
            assert arrays["scene"].item() == topology["identity"]["scene_sha256"]
            for field, poses, pose_at in (("initial_native_integration","poses",0),
                                          ("final_native_integration","next_poses",-1)):
                state = arrays[field]
                assert state.shape == (state_size,) and np.isfinite(state).all()
                mujoco.mj_setState(model,scratch,state,state_spec)
                mujoco.mj_getState(model,scratch,roundtrip,state_spec)
                assert np.array_equal(state,roundtrip)
                if audit:
                    mujoco.mj_getState(model,scratch,qpos,mujoco.mjtState.mjSTATE_QPOS)
                    mujoco.mj_getState(model,scratch,qvel,mujoco.mjtState.mjSTATE_QVEL)
                    mujoco.mj_fwdPosition(model,scratch)
                else:
                    qpos[:] = scratch.qpos
                    qvel[:] = scratch.qvel
                    mujoco.mj_kinematics(model,scratch)
                pose3 = core_pose(qpos)
                np.testing.assert_allclose(pose3,arrays[poses][pose_at],rtol=0.,atol=1e-10)
                height = [[g,*[round(float(scratch.geom_xpos[g,2] + sign*geom_width(
                    mujoco,model,scratch,g,vertical,audit)),8) for sign in (-1,1)]] for g in geoms]
                snapshots.append(dict(file=path.name, point=field, time_s=round(float(scratch.time),8),
                                      base_xyz_m=qpos[:3].round(10).tolist(), base_quat=qpos[3:7].round(10).tolist(),
                                      q_rad=qpos[q_indices].round(10).tolist(),
                                      qvel_rad_s=qvel[v_indices].round(10).tolist(),
                                      eq_active=scratch.eq_active.tolist(), arm_geom_z_m=height))
    constraints = [dict(joint=j, name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,j),
                        limited=bool(model.jnt_limited[j]), range_rad=model.jnt_range[j].tolist(),
                        stiffness=float(model.jnt_stiffness[j]), damping=float(model.dof_damping[v]),
                        frictionloss=float(model.dof_frictionloss[v]))
                   for j,v in zip(joints,v_indices,strict=True)]
    actuators = [dict(name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_ACTUATOR,a),
                      transmission=int(model.actuator_trntype[a]),targets=model.actuator_trnid[a].tolist())
                 for a in range(model.nu)]
    equality = [dict(type=int(model.eq_type[i]), object_type=int(model.eq_objtype[i]),
                     ids=[int(model.eq_obj1id[i]),int(model.eq_obj2id[i])],
                     default_active=bool(model.eq_active0[i])) for i in range(model.neq)]
    obstacles = previous.front.inventory.geometry(env,mujoco,audit)
    bounds = {}
    for name,g in obstacles.items():
        assert g["quaternion"] == [1.,0.,0.,0.]
        offset = g["size"][2 if g["kind"] == "box" else 1]
        index = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name)
        bounds[name] = dict(z_m=[g["position"][2]-offset,g["position"][2]+offset],
                            margin_m=float(model.geom_margin[index]), gap_m=float(model.geom_gap[index]))
    delta = np.array([np.array(s["q_rad"])-np.array(a["q_rad"]) for a,s in zip(snapshots[::2],snapshots[1::2],strict=True)])
    return dict(checkpoints=snapshots, max_abs_initial_to_terminal_rad=abs(delta).max(axis=0).round(10).tolist(),
                arm_joints=constraints, actuators=actuators, equality=equality, obstacles=bounds,
                minimum_sampled_height_by_geom_m={str(g):min(z0 for s in snapshots for i,z0,_ in s["arm_geom_z_m"] if i==g)
                                                for g in geoms})


def core_pose(q):
    w,x,y,z = q[3:7]
    return [q[0],q[1],math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))]


def solve(auth,role):
    actual_setup = core.setup_native
    runtime = {}

    def setup(*args):
        result = actual_setup(*args)
        _, session, worker = result
        runtime.update(native=worker["native"],session=session)
        return result

    def measure(env,mujoco,prior,audit,guard):
        result = endpoints(env,mujoco,auth,audit,guard)
        result["runtime_methods"] = [method_record(fn) for fn in (
            runtime["session"].step, runtime["native"].step_checked, env.step, env._collision)]
        return result

    with patch.object(core,"setup_native",setup),patch.object(previous,"measure",measure):
        result = previous.solve(auth,role)
    result["state"] = "STAGE_ARM_HEIGHT_AND_ARCHIVED_MOTION_AUDITED"
    return result


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(previous,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            previous.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
