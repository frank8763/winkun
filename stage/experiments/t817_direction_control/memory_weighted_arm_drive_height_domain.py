"""Prove conditional height bounds and check four archived pose histories."""

import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_vehicle_envelope as runner
from memory_weighted_vehicle_geometry_topology import measure as topology_measure

core = runner.core
DOC = runner.DOC.with_name("arm_drive_height_domain")
RUN = runner.RUN.with_name(DOC.name)
BASE_HEIGHT = .215
TILT_DEG = 1.
JOINT_DEGREES = (1., 3., 1., 1., 1., 1., 1.)


def conditional_height(geom, joints, audit):
    center = geom["center_body_m"]
    size = geom["size_m"]
    vertical = [axis[2] for axis in geom["axes_body"]]
    dot = (lambda a, b: math.fsum(x*y for x, y in zip(a, b, strict=True))) if audit else np.dot
    norm = math.hypot if audit else lambda *x: float(np.linalg.norm(x))
    if geom["type"] == 6:
        sphere = norm(*size)
        support = float(dot([abs(x) for x in vertical], size))
    elif geom["type"] == 3:
        sphere = size[0] + size[1]
        support = size[0] + size[1] * abs(vertical[2])
    else:
        assert geom["type"] == 2
        sphere = support = size[0]

    def chord(angle, reach):
        return 2 * reach * math.sin(math.radians(angle) / 2)

    drops = []
    for joint in geom["ancestor_joints"]:
        assert joints[joint]["type"] == 3
        anchor = joints[joint]["anchor_body_m"]
        reach = norm(*(p - q for p, q in zip(center, anchor, strict=True))) + sphere
        drops.append(chord(JOINT_DEGREES[joint - 7], reach))
    tilt_drop = chord(TILT_DEG, norm(*center) + sphere)
    nominal = BASE_HEIGHT + center[2] - support
    bound = nominal - math.fsum(drops) - tilt_drop - 1e-6
    return dict(id=geom["id"], name=geom["name"], nominal_at_floor_m=round(nominal, 9),
                joint_drop_m=[round(value, 9) for value in drops], tilt_drop_m=round(tilt_drop, 9),
                floor_m=math.floor(bound * 1e8) / 1e8)


def coverage(record, model, cols, vcols, reference, guard, audit):
    guard()
    attempt = core.read(core.ROOT / record["attempt"])
    assert attempt["nq"] == model.nq and attempt["qvel_columns"] == vcols
    rows = np.fromfile(core.ROOT / record["telemetry"], dtype="<f8").reshape(-1, 1 + model.nq + len(vcols))
    assert rows.shape[0] == record["steps"] + 1 and np.isfinite(rows).all()
    assert np.max(np.abs(rows[:, 0] - np.arange(len(rows)) * .002)) < 1e-7
    poses = rows[:, 1:1 + model.nq]
    assert core.same(poses[0, cols], reference)
    quat = poses[:, 3:7]
    assert np.max(np.abs(np.sum(quat**2, axis=1) - 1.)) < 1e-10
    if audit:
        tilt = np.array([math.degrees(2 * math.atan2(math.hypot(x, y), math.hypot(w, z)))
                         for w, x, y, z in quat])
        joint = np.array([[math.degrees(abs(row[index] - home)) for index, home in zip(cols, reference, strict=True)]
                          for row in poses])
    else:
        tilt = np.degrees(2 * np.arctan2(np.hypot(quat[:, 1], quat[:, 2]), np.hypot(quat[:, 0], quat[:, 3])))
        joint = np.degrees(abs(poses[:, cols] - reference))
    z_bad = poses[:, 2] < BASE_HEIGHT
    tilt_bad = tilt > TILT_DEG
    joint_bad = joint > np.asarray(JOINT_DEGREES)
    return dict(root=record["root"], arm=attempt["weight"], source_outcome=record["outcome"], samples=len(rows),
                minimum_base_z_m=round(float(poses[:, 2].min()), 8), maximum_tilt_deg=round(float(tilt.max()), 8),
                maximum_joint_offset_deg=np.round(joint.max(axis=0), 8).tolist(),
                out_of_domain=int((z_bad | tilt_bad | joint_bad.any(axis=1)).sum()),
                low_base=int(z_bad.sum()), high_tilt=int(tilt_bad.sum()), joint_outside=joint_bad.sum(axis=0).tolist())


def solve(auth, role):
    audit = role == "audit"
    previous = core.read(core.ROOT / auth["topology"][role])
    atlas = core.read(core.ROOT / auth["atlas"][role])
    assert previous["identity"] == atlas["identity"]

    def measure(env, mujoco, prior, audit, guard):
        raw = topology_measure(env, mujoco, prior, audit, guard)
        assert raw["geometries"] == previous["geometries"] and raw["joints"] == previous["joints"]
        model = env.model
        assert raw["root_body"] == 1 and model.jnt_qposadr[0] == 0 and model.jnt_bodyid[0] == 1
        joints = {row["id"]: row for row in raw["joints"]}
        arm = list(range(7, 14))
        assert [joints[i]["name"] for i in arm] == [f"fr3_joint{i}" for i in range(1, 8)]
        cols = model.jnt_qposadr[arm].tolist()
        reference = env.data.qpos[cols].copy()
        vcols = model.jnt_dofadr[arm].tolist()
        checks = [coverage(item, model, cols, vcols, reference, guard, audit) for item in auth["records"]]
        shapes = atlas["obstacles"]
        tops = {name: round(row["position"][2] + row["size"][2 if row["kind"] == "box" else 1], 8)
                for name, row in shapes.items()}
        required = max(tops.values()) + .01
        geoms = [conditional_height(row, joints, audit) for row in raw["geometries"]
                 if set(row["ancestor_joints"]).intersection(arm)]
        assert len(geoms) == 18
        camera, = [row for row in geoms if row["id"] == 52 and row["name"] == "d435i_body"]
        camera_margin = {name: round(camera["floor_m"] - tops[name], 8)
                         for name in ("real_circle_obs_4", "real_circle_obs_5", "real_rect_obs_5")}
        guard()
        return dict(domain=dict(base_z_min=BASE_HEIGHT, tilt_deg_max=TILT_DEG, joint_degrees=JOINT_DEGREES),
                    reference_joint_positions=reference.tolist(), archived_coverage=checks,
                    conditional_heights=geoms, max_obstacle_top_m=round(max(tops.values()), 8),
                    certified_geometry_ids=[row["id"] for row in geoms if row["floor_m"] >= required],
                    camera_margin_m=camera_margin, camera_certified=camera["floor_m"] >= required,
                    observed_domain_complete=all(row["out_of_domain"] == 0 for row in checks))

    with patch.object(runner, "measure", measure):
        output = runner.solve(auth, role)
    output["state"] = "STAGE_ARM_DRIVE_HEIGHT_DOMAIN_AUDITED"
    return output


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
