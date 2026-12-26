"""Attribute fixed Stage clearance failures to individual existing obstacles."""

from collections import Counter
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_diagonal_terminal_space as diagonal


runner, core = diagonal.runner, diagonal.core
DOC = diagonal.DOC.with_name("diagonal_terminal_constraint_attribution")
RUN = diagonal.RUN.with_name(DOC.name)
AXES = np.vstack((np.eye(2), diagonal.FRAME))
THRESHOLDS = {"body": 0., "target": .50, "reference": .30}


def corners(lo, hi):
    return np.stack((lo, np.column_stack((lo[:, 0], hi[:, 1])),
                     hi, np.column_stack((hi[:, 0], lo[:, 1]))), axis=1)


def envelope_bounds(auth, role, audit):
    atlas, topology, envelope, height = (
        core.read(core.ROOT / auth[key][role])
        for key in ("geometry", "topology", "envelope", "height_domain")
    )
    assert atlas["identity"] == topology["identity"] == envelope["identity"] == height["identity"]
    assert height["observed_domain_complete"]
    geoms = {row["id"]: row for row in topology["geometries"]}
    joints = {row["id"]: row for row in topology["joints"]}
    rows = envelope["rows"]
    assert len(rows) == len(geoms) == 26 and len(atlas["obstacles"]) == 21
    cell = math.hypot(diagonal.CELL_HALF, diagonal.CELL_HALF)
    tilt = diagonal.previous.sweep.right.tilt_pad
    pad = np.array([cell + tilt(geoms[row["id"]], joints,
                              height["domain"]["tilt_deg_max"], audit) for row in rows])[:, None]
    lo = np.asarray([row["lower_m"] for row in rows]) - pad
    hi = np.asarray([row["upper_m"] for row in rows]) + pad
    body = (np.vstack((lo - [diagonal.RESET_BACK, 0.],
                       lo - [diagonal.TERMINAL_BACK, diagonal.TERMINAL_SIDE])),
            np.vstack((hi, hi + [diagonal.BEYOND, diagonal.TERMINAL_SIDE])))
    target = (np.full((1, 2), -cell), np.full((1, 2), cell))
    reference = (np.array([[-diagonal.RESET_BACK-cell, -cell]]),
                 np.array([[diagonal.BEYOND+cell, cell]]))
    return atlas["obstacles"], dict(body=body, target=target, reference=reference)


def clearance(lo, hi, goal, obstacle, audit):
    center = np.asarray(obstacle["position"][:2])
    assert obstacle["quaternion"] == [1., 0., 0., 0.]
    if obstacle["kind"] == "cylinder":
        if audit:
            x, y = (math.fsum(float(a*b) for a, b in zip(axis, center-goal, strict=True))
                    for axis in diagonal.FRAME)
            return min(math.hypot(max(a-x, x-c, 0.), max(b-y, y-d, 0.))
                       for (a, b), (c, d) in zip(lo, hi, strict=True)) - obstacle["size"][0]
        local = (center-goal) @ diagonal.FRAME.T
        outside = np.maximum(np.maximum(lo-local, local-hi), 0.)
        return float(np.linalg.norm(outside, axis=1).min()) - obstacle["size"][0]

    assert obstacle["kind"] == "box"
    half = np.asarray(obstacle["size"][:2])
    if audit:
        vehicle = (corners(lo, hi) @ diagonal.FRAME + goal) @ AXES.T
        solid = corners((center-half)[None], (center+half)[None])[0] @ AXES.T
        gap = np.maximum(vehicle.min(axis=1)-solid.max(axis=0),
                         solid.min(axis=0)-vehicle.max(axis=1))
    else:
        body_center, body_half = (lo+hi)/2, (hi-lo)/2
        delta = center-goal-body_center @ diagonal.FRAME
        world_gap = abs(delta)-body_half @ abs(diagonal.FRAME)-half
        local_gap = abs(delta @ diagonal.FRAME.T)-body_half-half @ abs(diagonal.FRAME).T
        gap = np.column_stack((world_gap, local_gap))
    return float(gap.max(axis=1).min())


def relation(gap, threshold, epsilon):
    if gap < threshold-epsilon:
        return "below"
    if gap > threshold+epsilon:
        return "above"
    return "near"


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    worker = RUN / role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    source = core.read(core.ROOT / auth["screen_results"][role])
    assert source["route_count"] == 56 and len(source["cells"]) == 784 and not source["qualified"]
    assert source["columns"] == [
        "x", "y", "critical_route_m", "whole_route_m", "field_m", "body_m",
        "goal_m", "reference_m", "start_role_m", "goal_role_m", "evaluation_joint_m",
    ]
    selected = [row for row in source["cells"] if row[2] >= .65]
    assert len(selected) == 44 and [row[:2] for row in selected] == auth["fixed_cells"]
    obstacles, boxes = envelope_bounds(auth, role, audit)
    if audit:
        world = (corners(*boxes["body"]) @ diagonal.FRAME).reshape(-1, 2)
        lo, hi = world.min(axis=0), world.max(axis=0)
    else:
        low, high = diagonal.bounds_for_field(*boxes["body"])
        lo, hi = low.min(axis=0), high.max(axis=0)
    epsilon = auth["absolute_gate_band_m"]
    field_lo, field_hi = map(np.asarray, auth["native_narrow_field_m"])
    rows, one_obstacle = [], []
    counts = Counter()
    for row in selected:
        guard()
        goal = np.asarray(row[:2])
        field = [relation(float(value), .30, epsilon) for value in
                 np.r_[goal+lo-field_lo, field_hi-goal-hi]]
        lineage = min(row[8:10]) >= .65 and row[10] > .65
        item = dict(goal=row[:2], route_m=row[2], field=field, role_separation=lineage)
        counts["field_not_clear"] += "below" in field or "near" in field
        counts["role_not_clear"] += not lineage
        if all(result == "above" for result in field) and lineage:
            constraints = {}
            near = {}
            for name, obstacle in sorted(obstacles.items()):
                guard()
                for zone, bounds in boxes.items():
                    gap = clearance(*bounds, goal, obstacle, audit)
                    threshold = THRESHOLDS[zone]
                    outcome = relation(gap, threshold, epsilon)
                    if outcome == "below":
                        constraints.setdefault(name, []).append(zone)
                    if outcome == "near":
                        near.setdefault(name, {})[zone] = [threshold-epsilon, threshold+epsilon]
            item.update(constraints=constraints, near=near)
            counts["attributed"] += 1
            counts["near_obstacle_threshold"] += bool(near)
            counts[f"obstacle_count_{len(constraints)}"] += 1
            if len(constraints) == 1 and not near:
                one_obstacle.append(item)
        rows.append(item)
    guard()
    return dict(state="STAGE_DIAGONAL_TERMINAL_CONSTRAINT_ATTRIBUTION_AUDITED",
                fixed_cell_count=len(rows), route_count=source["route_count"], full_height_geometries=26,
                obstacle_count=len(obstacles), field_sides=["west", "south", "east", "north"],
                absolute_gate_band_m=epsilon, cells=rows, single_obstacle_cells=one_obstacle,
                counts=dict(sorted(counts.items())), native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
