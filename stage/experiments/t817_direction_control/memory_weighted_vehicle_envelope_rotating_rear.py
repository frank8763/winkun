"""Bound each rear cylinder for arbitrary rotation about its measured hinge."""

import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_vehicle_envelope as original

DOC = original.DOC.with_name("vehicle_envelope_rotating_rear")
RUN = original.RUN.with_name(DOC.name)


def rear_occupancy(model, data, geom, joint, frame, root_position, audit):
    anchor = data.xanchor[joint] - root_position
    axis = data.xaxis[joint].copy()
    axis /= math.hypot(*axis)
    offset = data.geom_xpos[geom] - data.xanchor[joint]
    cylinder = data.geom_xmat[geom].reshape(3, 3)[:, 2]
    center = anchor + (offset @ axis)*axis
    radial = offset - (offset @ axis)*axis
    tangent = np.cross(axis, radial)
    error = min(math.hypot(*(axis - cylinder)), math.hypot(*(axis + cylinder)))
    radius = float(model.geom_rbound[geom])
    assert radius >= math.hypot(*model.geom_size[geom, :2]) - 1e-12 and radius > 0
    if audit:
        amplitude = [math.hypot(basis @ radial, basis @ tangent) for basis in frame.T[:2]]
    else:
        amplitude = math.hypot(*radial)*np.linalg.norm(np.cross(frame.T[:2], axis), axis=1)
    return (frame.T @ center)[:2], np.asarray(amplitude) + radius, dict(
        axle_axis_body=np.round(frame.T @ axis, 10).tolist(),
        axle_anchor_body_m=np.round(frame.T @ anchor, 10).tolist(),
        cylinder_axis_body=np.round(frame.T @ cylinder, 10).tolist(),
        cylinder_center_body_m=np.round(frame.T @ (anchor + offset), 10).tolist(),
        axis_difference=original.front.upper(error), center_offset_m=original.front.upper(math.hypot(*radial)),
        shape_radius_m=original.front.upper(radius), center_sweep_halfwidth_m=[
            original.front.upper(value) for value in amplitude])


def measure(env, mujoco, prior, audit, guard):
    model, data = env.model, env.data
    root = env.base_body_id
    bodies = sorted(env.robot_body_ids)
    names = mujoco.mjtObj
    frame = data.xmat[root].reshape(3, 3)
    poses = data.geom_xmat.reshape(-1, 3, 3)
    offsets = data.geom_xpos - data.xpos[root]
    if audit:
        frames = np.stack([[basis @ pose for basis in frame.T] for pose in poses])
        centers = np.stack([frame.T @ offset for offset in offsets])
        indices = [i for i, body in enumerate(model.geom_bodyid) if body in bodies]
    else:
        frames = frame.T @ poses
        centers = offsets @ frame
        indices = [int(model.body_geomadr[b])+j for b in bodies for j in range(model.body_geomnum[b])]
    wheels = [original.front.steering_geometry(env, mujoco, name, actuator, audit, guard)
              for name, actuator in (("left_front_steer_act", env.id_lf_steer), ("right_front_steer_act", env.id_rf_steer))]
    assert wheels == prior["wheels"] and prior["front_bound_complete"]
    front_by_geom = {g["id"]: wheel for wheel in wheels for g in wheel["geometries"]}
    rear_actuators = [env.id_lr_wheel, env.id_rr_wheel]
    assert all(model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT for i in rear_actuators)
    rear_joints = {int(model.actuator_trnid[i, 0]) for i in rear_actuators}
    pose_view = original.SimpleNamespace(geom_xmat=frames.reshape(-1, 9))
    rows = []
    covered_rear = set()
    for geom in sorted(indices):
        guard()
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        body = int(model.geom_bodyid[geom])
        chain = original.front.body_chain(model, body)
        joints = [j for b in chain[:chain.index(root)] for j in original.front.body_joints(model, b)]
        center = centers[geom, :2]
        halfwidth = original.halfwidths(model, pose_view, geom, mujoco.mjtGeom, audit)
        static_lo, static_hi = center-halfwidth, center+halfwidth
        rear = None
        if geom in front_by_geom:
            wheel = front_by_geom[geom]
            center = np.asarray(wheel["anchor_body_m"][:2])
            halfwidth = np.full(2, wheel["all_angle_bound_m"])
            bound = "front_all_angle"
        elif joints:
            joint, = joints
            assert joint in rear_joints and joint not in covered_rear
            covered_rear.add(joint)
            assert model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE
            assert model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CYLINDER
            center, halfwidth, rear = rear_occupancy(model, data, geom, joint, frame, data.xpos[root], audit)
            bound = "rear_all_angle"
        else:
            bound = "body_rigid"
        lo, hi = center-halfwidth, center+halfwidth
        assert np.all(lo <= static_lo+1e-12) and np.all(hi >= static_hi-1e-12)
        rows.append(dict(id=geom, name=mujoco.mj_id2name(model, names.mjOBJ_GEOM, geom),
                         body=mujoco.mj_id2name(model, names.mjOBJ_BODY, body),
                         geom_type=int(model.geom_type[geom]), joint_names=[
                             mujoco.mj_id2name(model, names.mjOBJ_JOINT, j) for j in joints],
                         bound=bound, rear=rear,
                         all_angle_lower_m=[-original.front.upper(-x) for x in lo],
                         all_angle_upper_m=[original.front.upper(x) for x in hi]))
    assert len(rows) == len({row["id"] for row in rows}) == 26
    assert len(front_by_geom) == sum(row["bound"] == "front_all_angle" for row in rows) == 2
    assert covered_rear == rear_joints and len(covered_rear) == 2
    return dict(geometries=rows, planar_lower_m=np.min([row["all_angle_lower_m"] for row in rows],axis=0).tolist(),
                planar_upper_m=np.max([row["all_angle_upper_m"] for row in rows],axis=0).tolist())


if __name__ == "__main__":
    auth = original.core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(original, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve(), measure=measure):
        if role == "supervise":
            original.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            original.core.write(RUN / f"{role}_result.json", original.solve(auth, role))
