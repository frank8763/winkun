"""Static qualification of a westbound route leaving one transverse wall tip."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_apron_opposed_post_wall as apron


runner, core, slots = apron.runner, apron.core, apron.slots
DOC = runner.DOC.with_name("northeast_transverse_box_release")
RUN = runner.RUN.with_name(DOC.name)


def route_bounds(auth, start, goal, guard, audit):
    critical = np.linspace(start - [.15, 0.], goal + [.65, 0.], 65)
    whole = np.linspace(start, goal, 65)
    pads = [float((points[0, 0]-points[1, 0])/2) for points in (critical, whole)]
    routes = slots.source.route_separation(auth, critical, whole, pads, guard, audit)
    for source in auth["new_telemetry"] + auth["west_exclusions"]:
        guard()
        read = apron.diagonal.west_exclusion if "boundary" in source else apron.diagonal.grid.telemetry_boxes
        boxes = np.asarray(read(source, guard, audit)).transpose(1, 0, 2)
        gaps = [round(min(apron.diagonal.grid.box_distance(point, boxes, audit) for point in path)-pad, 8)
                for path, pad in zip((critical, whole), pads, strict=True)]
        routes.append(dict(source=source["path"], critical_m=gaps[0], whole_m=gaps[1]))
    assert len(routes) == 56
    return routes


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
    atlas, topology, envelope, height = (
        core.read(core.ROOT / auth[key][role]) for key in ("geometry", "topology", "envelope", "height_domain")
    )
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == height["identity"]
    assert root["split"] == "training_only" and height["observed_domain_complete"]
    start, goal = (np.asarray(root[key]) for key in ("start", "goal"))
    assert root["start_yaw_rad"] == math.pi and start[1] == goal[1] and start[0] > goal[0]
    routes = route_bounds(auth, start, goal, guard, audit)
    start_gap, goal_gap = slots.source.base.north.lineage(auth, root, guard, audit)
    eval_match = slots.prior.match_role(root, {"integration_sha256": "pending"},
                                        slots.prior.eval_registry(auth), .65, audit)

    obstacles = atlas["obstacles"]
    name = root["obstacle"]
    wall = obstacles[name]
    assert wall["kind"] == "box" and wall["quaternion"] == [1., 0., 0., 0.]
    wall["position"][:2] = root["obstacle_xy"]
    assert len(obstacles) == 21

    geoms = {row["id"]: row for row in topology["geometries"]}
    joints = {row["id"]: row for row in topology["joints"]}
    rows = envelope["rows"]
    ids = [row["id"] for row in rows]
    assert len(ids) == len(geoms) == 26 and set(ids) == set(geoms)
    tilt = apron.straight.geometry.right.tilt_pad
    pad = np.asarray([tilt(geoms[gid], joints, height["domain"]["tilt_deg_max"], audit)
                      for gid in ids])[:, None]
    # An exact half-turn swaps and negates both limits in the vehicle frame.
    lo = -np.asarray([row["upper_m"] for row in rows]) - pad
    hi = -np.asarray([row["lower_m"] for row in rows]) + pad
    beyond = np.asarray([root["beyond_goal_m"], 0.])
    flank = root["terminal_lateral_halfwidth_m"]
    bounds = {
        "corridor": (lo+goal, hi+start),
        "terminal": (lo+goal-beyond-[0., flank], hi+goal+[root["terminal_approach_m"], flank]),
    }
    field_lo, field_hi = (np.asarray(root["field_xy_m"][key]) for key in ("lower", "upper"))
    field = min(float(min((lower-field_lo).min(), (field_hi-upper).min()))
                for lower, upper in bounds.values())
    field = round(round(field, 9)-.000001, 9)
    all_gaps = {zone: apron.geometry_gaps(*limits, obstacles, ids, guard, audit)
                for zone, limits in bounds.items()}
    minimum = {zone: min(value for values in gaps.values() for value in values.values())
               for zone, gaps in all_gaps.items()}
    release = float(wall["position"][0]-wall["size"][0]-bounds["terminal"][1][:, 0].max())
    release = round(round(release, 9)-.000001, 9)
    reference = apron.straight.gap((goal-beyond)[None], start[None], obstacles, audit)
    target = apron.straight.gap(goal[None], goal[None], obstacles, audit)
    probes = root["early_probes_m"]
    echoes = slots.first_returns(start - np.column_stack((probes, np.zeros(len(probes)))),
                                math.pi, obstacles, {name: 1}, guard, audit)
    early = echoes[0][name] is not None and sum(hit[name] is not None for hit in echoes) >= 3
    gates = dict(
        route=bool(min(row["critical_m"] for row in routes) >= .65),
        lineage=bool(min(start_gap, goal_gap) >= .65),
        evaluation=not eval_match["exact"] and not eval_match["joint_near"],
        clearance=min(minimum.values()) > 0.,
        terminal_release=release > 0.,
        boundary=field >= .30,
        reference=reference >= .30,
        target=target >= .50,
        early_box=early,
    )
    guard()
    return dict(state="STAGE_NORTHEAST_TRANSVERSE_BOX_RELEASE_STATIC_AUDITED",
                root=root["id"], static_qualified=all(gates.values()), gates=gates, routes=routes,
                start_gap_m=round(start_gap, 8), goal_gap_m=round(goal_gap, 8), evaluation_metadata=eval_match,
                geometry_gaps_m=all_gaps, minimum_m=minimum, field_m=field, terminal_release_x_m=release,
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
