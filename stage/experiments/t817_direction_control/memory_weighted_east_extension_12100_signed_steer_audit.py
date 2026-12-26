"""Audit the earlier handoff and reconstruct measured wheel clearance at fixed planes."""

from itertools import product
from unittest.mock import patch

import mujoco
import numpy as np

import memory_weighted_east_extension_12100_signed_steer as entry
import memory_weighted_east_extension_13900_signed_steer_audit as previous

core, cycle, require = entry.core, entry.cycle, entry.require
PATCH = dict(entry=entry, DECISION=entry.DECISION, FORK=entry.FORK, RESUME=entry.RESUME)
SECTION_Y = (.30, .33)
REPORT_GEOMS = (23, 25, 27)


def audit_commands(*args):
    with patch.multiple(previous, **PATCH):
        return previous.audit_commands(*args)


def audit_ledger(*args):
    with patch.multiple(previous, **PATCH):
        return previous.audit_ledger(*args)


def geometry(root):
    model = mujoco.MjModel.from_binary_path(str(entry.MODEL))
    ids = [row["id"] for row in cycle.read(entry.TOPOLOGY)["geometries"]]
    require(model.nq == 20 and len(ids) == 26, "geometry_qpos_width")
    for post in root["posts"]:
        geom = model.geom(post["name"])
        require(geom.bodyid.item() == 0, "fixed_world_cylinder")
        geom.pos[:2] += np.asarray(post["xy"]) - geom.pos[:2]
    return model, mujoco.MjData(model), ids, model.geom("real_circle_obs_9").id


def place(model, data, qpos):
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)


def distances(model, data, ids, post):
    limit = 6.
    gaps = {str(i): float(mujoco.mj_geomDistance(model, data, i, post, limit, None)) for i in ids}
    require(all(np.isfinite(v) and v <= limit for v in gaps.values()), "geometry_distance_range")
    return {key: round(value, 9) if value < limit else None for key, value in gaps.items()}


def lowest_y(model, data, ids):
    lower = []
    for gid in ids:
        kind = model.geom_type[gid]
        sizes = model.geom_size[gid]
        axes = data.geom_xmat[gid].reshape(3, 3)[1]
        axial = abs(axes[2])
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            halfwidth = sizes[0]
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            halfwidth = sizes[0] + sizes[1]*axial
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            halfwidth = sizes[0]*np.hypot(*axes[:2]) + sizes[1]*axial
        else:
            require(kind == mujoco.mjtGeom.mjGEOM_BOX, "geometry_kind")
            halfwidth = abs(axes) @ sizes
        lower.append(data.geom_xpos[gid, 1] - halfwidth)
    return min(lower)


def zero_geometry_contract(root, source):
    model, data, ids, post = geometry(root)
    place(model, data, source["episode"]["final_native_integration"][1:21])
    gap = distances(model, data, ids, post)["27"]
    require(gap is not None and abs(gap + .00072401) < 2e-6, "nominal_archived_wheel_gap")
    require(data.time == 0. and model.geom(post).size[0] == .25, "geometry_only_preflight")


def yaw_at(qpos):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(qpos[3:7], dtype=np.float64, order="C"))
    return matrix.reshape(3, 3)


def cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def comparable_margin(qpos, post):
    """Same horizontal projections for sparse legacy and full current records."""
    matrix = yaw_at(qpos)
    corners = np.array(list(product((-1, 1), repeat=3))) * [.43, .27, .10]
    points = sorted(map(tuple, ((matrix @ corners.T).T + qpos[:3])[:, :2]))
    hull = []
    for order in (points, points[::-1]):
        side = []
        for point in map(np.asarray, order):
            while len(side) >= 2 and cross(side[-1]-side[-2], point-side[-1]) <= 0:
                side.pop()
            side.append(point)
        hull.extend(side[:-1])
    polygon = np.asarray(hull)
    edges = np.roll(polygon, -1, axis=0) - polygon
    vectors = post - polygon
    travel = np.clip(np.sum(edges*vectors, axis=1)/np.sum(edges*edges, axis=1), 0., 1.)
    chassis = np.linalg.norm(vectors-edges*travel[:, None], axis=1).min()
    if np.all(cross(edges, vectors) >= 0.):
        chassis = 0.
    wheel = (qpos[:3] + matrix @ [.30, -.27, -.12])[:2]
    return dict(chassis_projection_m=round(float(chassis-.25), 9),
                right_front_all_angle_lower_m=round(float(np.linalg.norm(post-wheel)-.25-np.hypot(.12,.035)), 9))


def crossing(y, cut):
    rows = np.flatnonzero((y[:-1] < cut) & (y[1:] >= cut))
    return int(rows[0]) + 2 if rows.size else None


def compare_archives(root):
    post = np.asarray(next(p["xy"] for p in root["posts"] if p["name"] == "real_circle_obs_9"))
    source = entry.previous.SOURCE_RUN / "audit" / "physics.f64"
    original = np.fromfile(source, dtype="<f8").reshape(-1, 20)[:, 2:16]
    late = [entry.pair.load_npz(entry.previous.RUN/f"arm_{i}"/"physics.npz")["poses"].T for i in (1, 2)]
    return {key: {str(y): (dict(step=step, **comparable_margin(poses[step-1], post)) if step is not None else None)
                  for y in SECTION_Y for step in [crossing(poses[:, 1], y)]}
            for key, poses in zip(("nominal", "late_negative", "late_positive"), (original, *late), strict=True)}


def audit_geometry(folder, row, root, guard):
    steps = row["physics"]
    checkpoints = dict()
    if not steps:
        return dict(state="missing_physical_samples")
    physics = entry.pair.load_npz(folder / "physics.npz")
    states = np.fromfile(folder / "wheel_qpos.f64", dtype="<f8").reshape(-1, 6)
    sparse = physics["poses"].T
    require(states.shape == (steps, 6) and np.isfinite(states).all(), "measured_wheel_step_alignment")
    qpos = np.column_stack([sparse[:, :7], states, sparse[:, 7:]])
    for name, step in (("fork", entry.FORK), ("resume", entry.RESUME), ("episode", steps)):
        file = folder / f"{name}.npz"
        if file.exists():
            key = "final_native_integration" if name == "episode" else "integration"
            archived = entry.pair.load_npz(file)[key][1:21]
            require(core.same(qpos[step-1], archived), f"wheel_state_exact:{name}")
    terminal = cycle.read(folder/"CONTACT.json")["collision_step"]
    require((terminal is not None) == bool(physics["flags"][-1, 0]), "native_contact_flag_alignment")
    model, data, ids, post = geometry(root)
    require(cycle.read(folder/"WHEEL_MODEL.json") == entry.model_receipt(model, ids, root["posts"]),
            "wheel_model_geometry_binding")
    center = model.geom(post).pos[:2].copy()
    if terminal is not None:
        require(terminal["step"] == steps and terminal["raw_collision"]
                and terminal["raw_arrival"] == bool(physics["flags"][-1, 1])
                and terminal["raw_timeout"] == bool(physics["flags"][-1, 2]), "native_contact_step")
        for pair in terminal["pairs"]:
            require(pair["vehicle_geom"] in ids and np.isfinite(pair["distance_m"])
                    and model.geom(pair["other_geom"]).name == pair["other_name"], "native_contact_pair")

    def measure(step, full=False):
        guard()
        q = qpos[step-1]
        place(model, data, q)
        gaps = distances(model, data, ids if full else REPORT_GEOMS, post)
        finite = {key: value for key, value in gaps.items() if value is not None}
        limit = min(finite, key=lambda key: (finite[key], int(key))) if finite else None
        mat = yaw_at(q)
        return dict(step=step, xy_m=np.round(q[:2], 9).tolist(),
                    yaw_deg=round(float(np.degrees(np.arctan2(mat[1,0], mat[0,0]))), 8),
                    left_right_steer_rad=q[[7,9]].tolist(), gap_to_post9_m=gaps, minimum_geom=limit,
                    distance_cap_m=6., **comparable_margin(q, center))

    for name, step in (("fork", entry.FORK), ("handback", entry.RESUME),
                       ("first_autonomous_hold_end", entry.RESUME+entry.HOLD), ("terminal", steps)):
        checkpoints[name] = measure(step, full=name == "terminal") if step <= steps else None
    stations = {}
    for cut in SECTION_Y:
        step = crossing(qpos[:, 1], cut)
        stations[str(cut)] = (dict(before=measure(step-1, full=True), after=measure(step, full=True))
                              if step is not None else None)
    clear_step = None
    for index in np.flatnonzero(qpos[:, 1] > 1.20):
        if index % 32 == 0:
            guard()
        place(model, data, qpos[index])
        if lowest_y(model, data, ids) > 1.20:
            clear_step = int(index)+1
            break
    return dict(states_recorded=steps, checkpoints=checkpoints, stations=stations,
                reference_upstream_step=crossing(qpos[:,1], .70), reference_axis_step=crossing(qpos[:,1], .95),
                full_vehicle_downstream_step=clear_step, native_collision=terminal,
                native_contact_object_state=("recorded" if terminal["pairs"] else "missing")
                if terminal else "no_native_collision")


def audit_pair(auth, root, contexts, role, logic, guard):
    with patch.multiple(previous, **PATCH):
        result = previous.audit_pair(auth, root, contexts, role, logic, guard)
    for row in result["arms"]:
        row["post9"] = audit_geometry(entry.RUN/row["id"], row, root, guard)
    result["archived_horizontal_clearance"] = compare_archives(root)
    return result
