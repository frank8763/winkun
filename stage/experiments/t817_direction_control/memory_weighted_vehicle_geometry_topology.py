"""Inventory collision geometry and joint ancestry of the locked Stage vehicle."""

from collections import Counter
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_vehicle_envelope as envelope


DOC = envelope.DOC.with_name("vehicle_geometry_topology")
RUN = envelope.RUN.with_name(DOC.name)


def measure(env, mujoco, prior, audit, guard):
    model, data = env.model, env.data
    root = env.base_body_id
    frame = data.xmat[root].reshape(3, 3)
    origin = data.xpos[root]
    objects = mujoco.mjtObj

    def name(kind, index):
        return mujoco.mj_id2name(model, kind, index)

    def base_coordinates(vector):
        if audit:
            vector = [math.fsum(a*b for a, b in zip(axis, vector, strict=True)) for axis in frame.T]
        else:
            vector = frame.T @ vector
        return [float(v) if abs(v) >= 5e-12 else 0. for v in np.round(vector, 10)]

    bodies = {
        body: envelope.front.body_chain(model, body)
        for body in range(1, model.nbody)
    }
    vehicle = {body for body, chain in bodies.items() if root in chain}
    assert vehicle == env.robot_body_ids
    if audit:
        geoms = [i for i, body in enumerate(model.geom_bodyid) if body in vehicle]
        body_joints = {b: [j for j, owner in enumerate(model.jnt_bodyid) if owner == b] for b in vehicle}
    else:
        geoms = sorted(g for b in vehicle for g in range(
            int(model.body_geomadr[b]), int(model.body_geomadr[b]+model.body_geomnum[b])))
        body_joints = {b: list(envelope.front.body_joints(model, b)) for b in vehicle}
    explicit_pairs = sorted([int(a), int(b)] for a, b in zip(model.pair_geom1, model.pair_geom2, strict=True)
                            if a in geoms or b in geoms)
    explicit = {g for pair in explicit_pairs for g in pair}
    joints = {}
    for body, indices in sorted(body_joints.items()):
        for joint in indices:
            joints[joint] = dict(id=joint, name=name(objects.mjOBJ_JOINT, joint), body=body,
                                 type=int(model.jnt_type[joint]), axis_body=base_coordinates(data.xaxis[joint]),
                                 anchor_body_m=base_coordinates(data.xanchor[joint]-origin))

    actuators = []
    for actuator in (env.id_lf_steer, env.id_rf_steer, env.id_lr_wheel, env.id_rr_wheel):
        transmission = int(model.actuator_trntype[actuator])
        target = model.actuator_trnid[actuator].tolist()
        joint = target[0] if transmission == mujoco.mjtTrn.mjTRN_JOINT else None
        if joint is not None:
            assert joint in joints
        actuators.append(dict(id=actuator, name=name(objects.mjOBJ_ACTUATOR, actuator),
                              transmission=transmission, target_ids=target, joint_id=joint))
    prior_front = {g["id"] for wheel in prior["wheels"] for g in wheel["geometries"]}
    rows = []
    for geom in geoms:
        guard()
        masks = [int(model.geom_contype[geom]), int(model.geom_conaffinity[geom])]
        if not any(masks) and geom not in explicit:
            continue
        body = int(model.geom_bodyid[geom])
        ancestors = bodies[body][:bodies[body].index(root)]
        chain = [joint for b in reversed(ancestors) for joint in body_joints[b]]
        rotation = data.geom_xmat[geom].reshape(3, 3)
        rows.append(dict(id=geom, name=name(objects.mjOBJ_GEOM, geom), body=body,
                         body_name=name(objects.mjOBJ_BODY, body), ancestor_joints=chain,
                         type=int(model.geom_type[geom]), masks=masks, explicit_pair=geom in explicit,
                         size_m=model.geom_size[geom].tolist(), radius_m=float(model.geom_rbound[geom]),
                         center_body_m=base_coordinates(data.geom_xpos[geom]-origin),
                         axes_body=[base_coordinates(axis) for axis in rotation.T],
                         previous_front_geom=geom in prior_front))

    counts = Counter(tuple(row["ancestor_joints"]) for row in rows)
    by_joint = {str(j): [row["id"] for row in rows if j in row["ancestor_joints"]] for j in sorted(joints)}
    assert prior_front == {row["id"] for row in rows if row["previous_front_geom"]}
    assert rows
    return dict(topology_only=True, mujoco_version=mujoco.__version__, root_body=root,
                geometries=rows, joints=[joints[j] for j in sorted(joints)], actuators=actuators,
                explicit_contact_pairs=explicit_pairs, geometry_ids_by_joint=by_joint,
                counts_by_motion_chain=[dict(joint_ids=list(chain), geoms=n) for chain, n in sorted(counts.items())])


if __name__ == "__main__":
    auth = envelope.core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(envelope, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve(), measure=measure):
        if role == "supervise":
            envelope.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            result = envelope.solve(auth, role)
            result["state"] = "STAGE_VEHICLE_COLLISION_TOPOLOGY_AUDITED"
            envelope.core.write(RUN / f"{role}_result.json", result)
