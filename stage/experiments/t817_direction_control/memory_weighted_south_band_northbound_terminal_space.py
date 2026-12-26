"""Certify cells for one northbound Stage terminal template before adding a layout."""

from collections import Counter
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_west_middle_inward_arc_space as archive

runner, core, sweep, grid = archive.runner, archive.core, archive.sweep, archive.archives
DOC = runner.DOC.with_name("south_band_northbound_terminal_space")
RUN = runner.RUN.with_name(DOC.name)
FIELD_LOW = np.array([-7., -10.])
FIELD_HIGH = np.array([7., 7.])
CELL_HALF = .125
RESET_BEHIND = 2.20
TERMINAL_APPROACH = 1.30
TERMINAL_LATERAL = .18
BEYOND_GOAL = 1.


def northbound_envelopes(envelope, topology, height, audit):
    geoms = {row["id"]: row for row in topology["geometries"]}
    joints = {row["id"]: row for row in topology["joints"]}
    ids, lowers, uppers = [], [], []
    assert height["observed_domain_complete"]
    for row in envelope["rows"]:
        gid = row["id"]
        lo, hi = row["lower_m"], row["upper_m"]
        tilt = sweep.right.tilt_pad(geoms[gid], joints, height["domain"]["tilt_deg_max"], audit)
        ids.append(gid)
        lowers.append(np.array([-hi[1], lo[0]]) - tilt - CELL_HALF)
        uppers.append(np.array([-lo[1], hi[0]]) + tilt + CELL_HALF)
    assert len(ids) == len(geoms) == 26
    return ids, np.asarray(lowers), np.asarray(uppers)


def box_to_points(center, points, audit):
    normalized = np.maximum(np.abs(points - center) - CELL_HALF, 0.)
    if audit:
        return np.hypot(normalized[:, 0], normalized[:, 1])
    return np.linalg.norm(normalized, axis=1)


def obstacle_minimum(lo, hi, obstacles, audit):
    if audit:
        return min(sweep.lower(sweep.scalar_gap(a, b, name, shape))
                   for name, shape in obstacles.items() for a, b in zip(lo, hi, strict=True))
    return min(sweep.lower(sweep.vector_gaps(lo, hi, shape).min()) for shape in obstacles.values())


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    worker = RUN / role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"

    atlas, topology, envelope, height = (core.read(core.ROOT / auth[key][role])
                                          for key in ("geometry", "topology", "envelope", "height_domain"))
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == height["identity"]
    obstacles = atlas["obstacles"]
    assert len(obstacles) == 21
    ids, lower, upper = northbound_envelopes(envelope, topology, height, audit)
    # Each polygon is translated through a rectangle. These component bounds
    # cover the full continuous motion of each collision geometry.
    lo = np.vstack((lower - [0., RESET_BEHIND], lower - [TERMINAL_LATERAL, TERMINAL_APPROACH]))
    hi = np.vstack((upper, upper + [TERMINAL_LATERAL, BEYOND_GOAL]))

    begins, ends, edges, squared, boxes, starts = archive.audit_sources(auth, guard, audit)
    recent = [box for source in auth["newest_telemetry"]
              for box in grid.telemetry_boxes(source, guard, audit)]
    boxes = np.concatenate((boxes, np.asarray(recent).transpose(1, 0, 2)), axis=1)
    source_count = sum(len(auth[k]) for k in ("prior_paths", "extended_records", "telemetry", "newest_telemetry"))
    assert source_count == 52
    goals = [*auth["known_goals"], *(source["identity"]["goal_xy"]
             for source in auth["prior_paths"] + auth["extended_records"]),
             *(core.read(core.ROOT / p)["goal"] for p in auth["closed_roots"])]
    jobs = sweep.prior.eval_registry(auth)
    eval_starts = np.asarray([job["fullfield_start_pose"][:2] for job in jobs])
    eval_goals = np.asarray([job["fullfield_goal_xy"] for job in jobs])
    starts, goals = np.asarray(starts), np.asarray(goals)

    critical_y = np.linspace(-2.05, -.65, 13)
    whole_y = np.linspace(-RESET_BEHIND, 0., 17)
    path_y = np.unique(np.concatenate((critical_y, whole_y)))
    critical = np.isin(path_y, critical_y)
    whole = np.isin(path_y, whole_y)
    cell_radius = math.hypot(CELL_HALF, CELL_HALF)
    rows, eligible, failures = [], [], Counter()
    for i in range(51):
        x = -6.25 + .25*i
        for j in range(11):
            guard()
            y = -6.50 + .25*j
            goal = np.array([x,y])
            start = goal - [0.,RESET_BEHIND]
            distances = np.array([min(
                float(grid.tiles.segment_distances(point,begins,ends,edges,squared,audit).min()),
                grid.box_distance(point,boxes,audit),
            ) for point in np.column_stack((np.full(len(path_y),x),y+path_y))])
            critical_gap = sweep.lower(distances[critical].min()-cell_radius-(critical_y[1]-critical_y[0])/2.)
            whole_gap = sweep.lower(distances[whole].min()-cell_radius-(whole_y[1]-whole_y[0])/2.)
            body_gap = obstacle_minimum(lo+goal,hi+goal,obstacles,audit)
            boundary = sweep.lower(min((lo+goal-FIELD_LOW).min(),(FIELD_HIGH-hi-goal).min()))
            target_gap = obstacle_minimum(goal[None]-CELL_HALF,goal[None]+CELL_HALF,obstacles,audit)
            reference_gap = obstacle_minimum((start-CELL_HALF)[None],
                                             (goal+[0.,BEYOND_GOAL]+CELL_HALF)[None],obstacles,audit)
            start_gap = sweep.lower(box_to_points(start,starts,audit).min())
            goal_gap = sweep.lower(box_to_points(goal,goals,audit).min())
            eval_gap = sweep.lower(np.maximum(box_to_points(start,eval_starts,audit),
                                             box_to_points(goal,eval_goals,audit)).min())
            gates = dict(route=critical_gap>=.65, body=body_gap>0., field=boundary>=.30, target=target_gap>=.50,
                         reference=reference_gap>=.30, lineage=min(start_gap,goal_gap)>=.65, role=eval_gap>.65)
            failures.update(key for key, passed in gates.items() if not passed)
            rows.append([x,y,critical_gap,whole_gap,body_gap,boundary,target_gap,reference_gap,start_gap,goal_gap,eval_gap])
            if all(gates.values()):
                eligible.append(dict(goal=[x,y], start=start.tolist(), full_route_m=whole_gap,
                                     critical_route_m=critical_gap, field_m=boundary, body_m=body_gap))
    guard()
    assert len(rows)==561
    eligible.sort(key=lambda row: (-row["full_route_m"],-row["field_m"],-row["body_m"],row["goal"]))
    return dict(state="STAGE_SOUTH_BAND_NORTHBOUND_TERMINAL_SPACE_AUDITED",
                columns=["x","y","critical_route_m","full_route_m","body_m","field_m","target_m","reference_m",
                         "start_lineage_m","goal_lineage_m","eval_joint_m"],
                cells=rows, qualified=eligible, failure_counts=dict(sorted(failures.items())),
                routes=source_count, archived_segments=len(begins), telemetry_boxes=boxes.shape[1],
                collision_geometry_ids=ids, evaluation_identities=len(jobs),
                native_initializations=0,native=0,native_physics_steps=0,model_calls=0,sampling_calls=0,
                optimizer_steps=0,acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
