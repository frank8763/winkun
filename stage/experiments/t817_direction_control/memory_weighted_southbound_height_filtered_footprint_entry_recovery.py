"""Compare full and height-filtered footprints on two archived Stage drives."""

import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from memory_weighted_arm_height_audit import core_pose
from memory_weighted_north_inner_southbound_endpoints import position_layout
import memory_weighted_vehicle_envelope as runner

core = runner.core
DOC = runner.DOC.with_name("southbound_height_filtered_footprint_entry_recovery")
RUN = runner.RUN.with_name(DOC.name)


def read_positions(mujoco, model, source, expected, scene, vcols):
    raw = np.fromfile(core.ROOT / source["telemetry"], dtype="<f8").reshape(-1, 1 + model.nq + len(vcols))
    samples = raw[:, 1:1 + model.nq]
    with np.load(core.ROOT / source["record"], allow_pickle=False) as episode:
        steps = int(episode["native_counts"].sum())
        holds = np.cumsum(episode["native_counts"], dtype=np.int64)
        assert episode["scene"].item() == scene and episode["end_flags"][-1].tolist() == [1, 0, 0]
        assert not episode["end_flags"][:-1].any() and np.all(episode["weights"] == source["weight"])
        assert episode["goal"].tolist() == source["goal_xy"]
        np.testing.assert_allclose(samples[holds, :2], episode["next_poses"][:, :2], atol=1e-10, rtol=0.)
        scratch = mujoco.MjData(model)
        for index, field in ((0, "initial_native_integration"), (-1, "final_native_integration")):
            mujoco.mj_setState(model, scratch, episode[field], mujoco.mjtState.mjSTATE_INTEGRATION)
            np.testing.assert_array_equal(samples[index], scratch.qpos)
            np.testing.assert_array_equal(raw[index, 1 + model.nq:], scratch.qvel[vcols])
    assert len(raw) == steps + 1 == expected["samples"] and np.isfinite(raw).all()
    assert core.sha(raw.tobytes()) == expected["telemetry_sha256"]
    np.testing.assert_allclose(raw[:, 0], np.arange(len(raw)) * model.opt.timestep, atol=1e-8, rtol=0.)
    return samples


def trajectory_limits(mujoco, model, samples, root_body, geoms, guard, audit):
    count = len(samples)
    size = model.geom_size[geoms]
    kinds, enums = model.geom_type[geoms], mujoco.mjtGeom
    allowed = {enums.mjGEOM_BOX, enums.mjGEOM_SPHERE, enums.mjGEOM_CAPSULE, enums.mjGEOM_CYLINDER}
    assert set(kinds) <= allowed
    lower = np.full((len(geoms), 3), np.inf)
    upper = np.full((len(geoms), 3), -np.inf)
    scratch = mujoco.MjData(model)
    for i, qpos in enumerate(samples):
        if i % 100 == 0:
            guard()
        scratch.qpos[:] = qpos
        if audit:
            mujoco.mj_fwdPosition(model, scratch)
            yaw = core_pose(qpos)[2]
        else:
            mujoco.mj_kinematics(model, scratch)
            forward = scratch.xmat[root_body].reshape(3, 3)[:2, 0]
            yaw = math.atan2(float(forward[1]), float(forward[0]))
        heading = np.array([math.cos(yaw), math.sin(yaw)])
        axes = np.array([[heading[0], heading[1], 0.],
                         [-heading[1], heading[0], 0.],
                         [0., 0., 1.]])
        centers = scratch.geom_xpos[geoms].copy()
        centers[:, :2] -= qpos[:2]
        projected = centers @ axes.T
        local = np.einsum("ai,gij->gaj", axes, scratch.geom_xmat[geoms].reshape(-1, 3, 3))
        radius = np.empty((len(geoms), 3))
        for k, kind in enumerate(kinds):
            sx, sy, sz = size[k]
            if kind == enums.mjGEOM_BOX:
                if audit:
                    support_corner = np.copysign(size[k], local[k])
                    radius[k] = np.sum(support_corner * local[k], axis=1)
                else:
                    radius[k] = np.abs(local[k]) @ size[k]
            elif kind == enums.mjGEOM_CYLINDER:
                radius[k] = [sx * math.hypot(local[k, j, 0], local[k, j, 1]) + sy * abs(local[k, j, 2])
                             for j in range(3)]
            elif kind == enums.mjGEOM_CAPSULE:
                radius[k] = [sx + sy * abs(local[k, j, 2]) for j in range(3)]
            else:
                radius[k] = [sx, sx, sx]
        lower = np.minimum(lower, projected - radius)
        upper = np.maximum(upper, projected + radius)
    assert scratch.time == 0.
    guard()
    return lower, upper


def lower_rounded(values):
    return np.floor(np.round(values, 12) * 1e6) / 1e6


def upper_rounded(values):
    return np.ceil(np.round(values, 12) * 1e6) / 1e6


def footprint(lower, upper, mask):
    lo = lower_rounded(lower[mask, :2].min(axis=0))
    hi = upper_rounded(upper[mask, :2].max(axis=0))
    return dict(lower_m=lo.tolist(), upper_m=hi.tolist(), spans_m=(hi - lo).round(6).tolist())


def measure(env, mujoco, prior, audit, guard):
    auth = core.read(DOC / "AUTHORIZATION.json")
    role = "audit" if audit else "main"
    load = lambda path: core.read(core.ROOT / path)
    topology = load(auth["topology_files"][role])
    atlas = load(auth["files"][f"atlas_{role}"])
    baseline = load(auth["bounds_files"][role])
    prior_endpoints = load(auth["endpoint_results"][role])
    assert topology["identity"] == atlas["identity"] == baseline["identity"] == prior["identity"]
    assert not topology["explicit_contact_pairs"]
    model = env.model
    geoms = np.array([g["id"] for g in topology["geometries"]])
    dynamic = [g for g in range(model.ngeom) if model.geom_bodyid[g] in env.robot_body_ids
               and (model.geom_contype[g] or model.geom_conaffinity[g])]
    assert len(geoms) == 26 and sorted(geoms) == sorted(dynamic)
    root_body = topology["root_body"]
    assert model.jnt_qposadr[0] == 0 and model.jnt_bodyid[0] == root_body and model.npair == 0
    _, vcols, arm = position_layout(model, topology)
    base = ~np.isin(geoms, arm)
    first_link = np.array([g["body_name"] == "fr3_link1" for g in topology["geometries"]])
    assert len(arm) == 18 and first_link.sum() == 2 and not np.any(first_link & base)
    obstacle_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, key) for key in atlas["obstacles"]]
    assert len(obstacle_ids) == 21 and min(obstacle_ids) >= 0
    obstacle_tops = [g["position"][2] + g["size"][2 if g["kind"] == "box" else 1]
                     for g in atlas["obstacles"].values()]
    assert all(top == auth["obstacle_top_m"] for top in obstacle_tops)
    margins = np.maximum(model.geom_margin, 0.) + np.maximum(model.geom_gap, 0.)
    native_buffer = float(margins[geoms].max() + margins[obstacle_ids].max())
    assert native_buffer <= auth["z_pad_m"]
    threshold = auth["obstacle_top_m"] + auth["z_pad_m"]

    outputs = []
    for source, expected in zip(auth["episodes"], prior_endpoints["telemetry"], strict=True):
        samples = read_positions(mujoco, model, source, expected, prior["identity"]["scene_sha256"], vcols)
        lower, upper = trajectory_limits(mujoco, model, samples, root_body, geoms, guard, audit)
        for geom, height in zip(geoms, lower[:, 2], strict=True):
            if str(geom) in expected["min_z_by_geom_m"]:
                assert abs(height - expected["min_z_by_geom_m"][str(geom)]) <= 1e-8
        outputs.append((len(samples), lower, upper))
    assert len(outputs) == 2 and sum(count for count, _, _ in outputs) == auth["max_position_queries_per_role"]
    pooled_lower = np.minimum(outputs[0][1], outputs[1][1])
    pooled_upper = np.maximum(outputs[0][2], outputs[1][2])
    retained = base | first_link | (pooled_lower[:, 2] <= threshold)

    def summary(count, lower, upper):
        return dict(samples=count, all_geometries=footprint(lower, upper, np.ones(len(geoms), dtype=bool)),
                    height_filtered=footprint(lower, upper, retained), base_and_wheels=footprint(lower, upper, base),
                    by_geometry=[dict(id=int(g), retained=bool(keep), z_min_m=float(z_min), z_max_m=float(z_max))
                                 for g, keep, z_min, z_max in zip(geoms, retained, lower_rounded(lower[:, 2]),
                                                                 upper_rounded(upper[:, 2]), strict=True)])

    assert np.all(pooled_lower[~retained, 2] > threshold)
    return dict(
        original_static_bound=baseline["bounds"], height_threshold_m=threshold,
        native_pair_buffer_upper_m=round(native_buffer, 9),
        retained_geometry_ids=geoms[retained].tolist(), excluded_geometry_ids=geoms[~retained].tolist(),
        excluded_min_margin_above_obstacles_m=(
            float(lower_rounded(pooled_lower[~retained, 2].min() - auth["obstacle_top_m"]))
            if not retained.all() else None),
        episodes=[dict(weight=row["weight"], **summary(*entry)) for row, entry in zip(auth["episodes"], outputs, strict=True)],
        pooled=summary(auth["max_position_queries_per_role"], pooled_lower, pooled_upper),
        position_queries=auth["max_position_queries_per_role"],
    )


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve(), measure=measure):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            result = runner.solve(auth, role)
            result["state"] = "STAGE_SOUTHBOUND_HEIGHT_FILTERED_FOOTPRINT_AUDITED"
            core.write(RUN / f"{role}_result.json", result)
