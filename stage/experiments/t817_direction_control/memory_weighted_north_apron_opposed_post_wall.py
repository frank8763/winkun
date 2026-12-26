"""Static qualification for one north-apron Stage training reset."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_diagonal_terminal_space as diagonal
import memory_weighted_southeast_same_side_box_post_eastbound as straight


runner, core, slots = straight.runner, straight.core, straight.slots
DOC = runner.DOC.with_name("north_apron_opposed_post_wall")
RUN = runner.RUN.with_name(DOC.name)


def route_bounds(auth, start, goal, guard, audit):
    critical = np.linspace(start + [.15, 0.], goal - [.65, 0.], 65)
    whole = np.linspace(start, goal, 65)
    pads = [(points[1, 0]-points[0, 0])/2 for points in (critical, whole)]
    rows = slots.source.route_separation(auth, critical, whole, pads, guard, audit)
    for source in auth["new_telemetry"] + auth["west_exclusions"]:
        guard()
        read_boxes = diagonal.west_exclusion if "boundary" in source else diagonal.grid.telemetry_boxes
        bounds = np.asarray(read_boxes(source, guard, audit)).transpose(1, 0, 2)
        gaps = [round(min(diagonal.grid.box_distance(point, bounds, audit) for point in points)-pad, 8)
                for points, pad in zip((critical, whole), pads, strict=True)]
        rows.append(dict(source=source["path"], critical_m=gaps[0], whole_m=gaps[1]))
    assert len(rows) == 56
    return rows


def geometry_gaps(lo, hi, obstacles, ids, guard, audit):
    geometry = straight.geometry
    gaps = {}
    for name, shape in sorted(obstacles.items()):
        guard()
        if audit:
            values = [geometry.scalar_gap(a, b, name, shape) for a, b in zip(lo, hi, strict=True)]
        else:
            values = geometry.vector_gaps(lo, hi, shape)
        # Quantize before subtracting a fixed reporting margin.
        gaps[name] = {geom: round(round(float(value), 9)-.000001, 9)
                      for geom, value in zip(ids, values, strict=True)}
    return gaps


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    worker = RUN / role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    root = core.read(DOC / "ROOT.json")
    atlas, topology, envelope, height = (core.read(core.ROOT / auth[key][role])
                                          for key in ("geometry", "topology", "envelope", "height_domain"))
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == height["identity"]
    assert root["split"] == "training_only" and height["observed_domain_complete"]
    start, goal = (np.asarray(root[key]) for key in ("start", "goal"))
    assert root["start_yaw_rad"] == 0. and start[1] == goal[1] and start[0] < goal[0]
    routes = route_bounds(auth, start, goal, guard, audit)
    start_gap, goal_gap = slots.source.base.north.lineage(auth, root, guard, audit)
    match = slots.prior.match_role(root, {"integration_sha256": "pending"},
                                   slots.prior.eval_registry(auth), .65, audit)

    obstacles = atlas["obstacles"]
    post, wall = (root[key]["name"] for key in ("post", "wall"))
    assert obstacles[post]["kind"] == "cylinder" and obstacles[wall]["kind"] == "box"
    for key in ("post", "wall"):
        shape = obstacles[root[key]["name"]]
        assert shape["quaternion"] == [1., 0., 0., 0.]
        shape["position"][:2] = root[key]["xy"]
    assert len(obstacles) == 21

    geoms = {row["id"]: row for row in topology["geometries"]}
    joints = {row["id"]: row for row in topology["joints"]}
    rows = envelope["rows"]
    ids = [row["id"] for row in rows]
    assert len(ids) == len(geoms) == 26 and set(ids) == set(geoms)
    tilt = straight.geometry.right.tilt_pad
    pad = np.asarray([tilt(geoms[gid], joints, height["domain"]["tilt_deg_max"], audit)
                      for gid in ids])[:, None]
    lo = np.asarray([row["lower_m"] for row in rows]) - pad
    hi = np.asarray([row["upper_m"] for row in rows]) + pad
    beyond = np.asarray([root["beyond_goal_m"], 0.])
    flank = root["terminal_lateral_halfwidth_m"]
    bounds = {
        "corridor": (lo+start, hi+goal),
        "terminal": (lo+goal-[root["terminal_approach_m"], flank], hi+goal+beyond+[0., flank]),
    }
    field_lo, field_hi = (np.asarray(root["field_xy_m"][key]) for key in ("lower", "upper"))
    field = min(float(min((lower-field_lo).min(), (field_hi-upper).min()))
                for lower, upper in bounds.values())
    all_gaps = {zone: geometry_gaps(*limits, obstacles, ids, guard, audit)
                for zone, limits in bounds.items()}
    minimum = {zone: min(value for values in gaps.values() for value in values.values())
               for zone, gaps in all_gaps.items()}
    reference = straight.gap(start[None], (goal+beyond)[None], obstacles, audit)
    target = straight.gap(goal[None], goal[None], obstacles, audit)
    probes = root["early_probes_m"] + root["later_wall_probes_m"]
    echoes = slots.first_returns(start + np.column_stack((probes, np.zeros(len(probes)))),
                                0., obstacles, {post: root["post"]["side"], wall: root["wall"]["side"]},
                                guard, audit)
    early = echoes[0][post] is not None and sum(hit[post] is not None for hit in echoes[:4]) >= 3
    late = echoes[0][wall] is None and all(hit[wall] is not None for hit in echoes[4:])
    field = round(round(field, 9)-.000001, 9)
    gates = dict(
        route=min(row["critical_m"] for row in routes) >= .65, lineage=min(start_gap, goal_gap) >= .65,
        evaluation=not match["exact"] and not match["joint_near"], clearance=min(minimum.values()) > 0.,
        boundary=field >= .30, reference=reference >= .30, target=target >= .50,
        early_post=early, later_wall=late,
    )
    guard()
    return dict(state="STAGE_NORTH_APRON_OPPOSED_POST_WALL_STATIC_AUDITED",
                root=root["id"], static_qualified=all(gates.values()), gates=gates, routes=routes,
                start_gap_m=round(start_gap, 8), goal_gap_m=round(goal_gap, 8), evaluation_metadata=match,
                geometry_gaps_m=all_gaps, minimum_m=minimum, field_m=field,
                reference_m=reference, target_m=target, echoes=echoes,
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
