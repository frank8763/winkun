"""Qualify one fixed Stage westbound route past an inside box."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_southwest_apron_single_post_release as prior
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core, apron, slots = prior.runner, prior.core, prior.apron, prior.slots
DOC = runner.DOC.with_name("northwest_apron_inner_box_release")
RUN = runner.RUN.with_name(DOC.name)


def route_bounds(auth, start, goal, guard, audit):
    rows = prior.route_bounds(auth, start, goal, guard, audit)
    spans = ((goal[0]+.65, start[0]-.15, start[1]), (goal[0], start[0], start[1]))
    for item in auth["southwest_addition"]:
        boxes = apron.diagonal.grid.telemetry_boxes(item, guard, audit)
        critical, whole = (prior.lower(prior.box_min(boxes, span, audit)) for span in spans)
        rows.append(dict(source=item["path"], method="physics_box", exclusion_only=item["outcome"] == "boundary",
                         critical_m=critical, whole_m=whole))
    assert len(rows) == 58 and sum(row.get("exclusion_only", False) for row in rows) == 5
    return rows


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    worker = RUN / role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    root = core.read(DOC/"ROOT.json")
    atlas, topology, envelope, height = (core.read(core.ROOT/auth[key][role])
                                         for key in ("geometry", "topology", "envelope", "height_domain"))
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == height["identity"]
    assert root["split"] == "training_only" and height["observed_domain_complete"]
    start, goal = (np.asarray(root[key]) for key in ("start", "goal"))
    assert root["start_yaw_rad"] == math.pi and start[1] == goal[1] and start[0] > goal[0]
    routes = route_bounds(auth, start, goal, guard, audit)
    start_gap, goal_gap = slots.source.base.north.lineage(auth, root, guard, audit)
    role_match = slots.prior.match_role(root, {"integration_sha256": "pending"}, slots.prior.eval_registry(auth), .65, audit)

    obstacles = atlas["obstacles"]
    name = root["obstacle"]
    box = obstacles[name]
    assert len(obstacles) == 21 and box["kind"] == "box" and box["quaternion"] == [1., 0., 0., 0.]
    box["position"][:2] = root["obstacle_xy"]

    geoms = {row["id"]: row for row in topology["geometries"]}
    joints = {row["id"]: row for row in topology["joints"]}
    rows = envelope["rows"]
    ids = [row["id"] for row in rows]
    assert len(ids) == len(geoms) == 26 and set(ids) == set(geoms)
    tilt = apron.straight.geometry.right.tilt_pad
    pad = np.asarray([tilt(geoms[gid], joints, height["domain"]["tilt_deg_max"], audit) for gid in ids])[:, None]
    lo = -np.asarray([row["upper_m"] for row in rows])-pad
    hi = -np.asarray([row["lower_m"] for row in rows])+pad
    flank = root["terminal_lateral_halfwidth_m"]
    beyond = np.asarray([root["beyond_goal_m"], 0.])
    bounds = {"corridor": (lo+goal, hi+start),
              "terminal": (lo+goal-beyond-[0., flank], hi+goal+[root["terminal_approach_m"], flank])}
    field_lo, field_hi = (np.asarray(root["field_xy_m"][key]) for key in ("lower", "upper"))
    field = prior.lower(min(min((a-field_lo).min(), (field_hi-b).min()) for a,b in bounds.values()))
    gaps = {zone: apron.geometry_gaps(*limits, obstacles, ids, guard, audit) for zone, limits in bounds.items()}
    minima = {zone: min(value for shape in values.values() for value in shape.values()) for zone, values in gaps.items()}
    release = prior.lower(box["position"][0]-box["size"][0]-bounds["terminal"][1][:, 0].max())
    reference = apron.straight.gap((goal-beyond)[None], start[None], obstacles, audit)
    target = apron.straight.gap(goal[None], goal[None], obstacles, audit)
    probes = root["early_probes_m"]
    echoes = slots.first_returns(start-np.column_stack((probes, np.zeros(len(probes)))),
                                math.pi, obstacles, {name: 1}, guard, audit)
    gates = dict(route=min(row["critical_m"] for row in routes) >= .65,
                 lineage=min(start_gap, goal_gap) >= .65,
                 evaluation=not role_match["exact"] and not role_match["joint_near"],
                 clearance=min(minima.values()) > 0., terminal_release=release > 0.,
                 boundary=field >= .30, reference=reference >= .30, target=target >= .50,
                 early_box=echoes[0][name] is not None and sum(row[name] is not None for row in echoes) >= 3)
    guard()
    return dict(state="STAGE_NORTHWEST_APRON_INNER_BOX_RELEASE_STATIC_AUDITED", root=root["id"],
                static_qualified=all(gates.values()), gates=gates, routes=routes,
                start_gap_m=round(start_gap, 8), goal_gap_m=round(goal_gap, 8), evaluation_metadata=role_match,
                geometry_gaps_m=gaps, minimum_m=minima, field_m=field, release_m=release,
                reference_m=reference, target_m=target, echoes=echoes, native_initializations=0,
                native=0, native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN/f"{role}_result.json", solve(auth, role))
