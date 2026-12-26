"""Check one fixed northeast route using archived geometry and permitted traces."""

import argparse
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_identity import clearance
from memory_weighted_east_cylinder_one_side_bypass import BODY_HI, BODY_LO, template_clearances
from memory_weighted_hold_guard import make_guard
from memory_weighted_north_suffix_path_alignment_resource_recovery import supervise_role
from memory_weighted_northwest_lineage_screen_recovery import scalar_clearance
from memory_weighted_remaining_endpoint_role_audit import eval_registry, match_role
from memory_weighted_south_rect_rear_lineage import route
from memory_weighted_west_flank_path_separation import distances


DOC = core.DOC / "northeast_cluster_turn_static"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
STRAIGHT_SEGMENTS = 8
ARC_SEGMENTS = 64


def poses(root, vehicle, audit):
    start = np.asarray(root["start"], dtype=float)
    yaw = root["start_yaw_rad"]
    radius = root["nominal_radius_m"]
    offset = vehicle["rear_to_target_reference_m"]
    runup = root["straight_runup_m"]
    sweep = math.radians(root["turn_deg"])
    assert radius >= vehicle["commanded_rear_turn_radius_m"] and offset == .30
    heading = np.array([math.cos(yaw), math.sin(yaw)])
    axle = start + (runup - offset) * heading
    points = [start + heading * runup * i / STRAIGHT_SEGMENTS for i in range(STRAIGHT_SEGMENTS + 1)]
    yaws = [yaw] * len(points)
    critical = []
    for i in range(1, ARC_SEGMENTS + 1):
        angle = sweep * i / ARC_SEGMENTS
        turn_yaw = yaw + angle
        if audit:
            half = yaw + .5 * angle
            step = 2. * radius * math.sin(.5 * angle) * np.array([math.cos(half), math.sin(half)])
        else:
            step = radius * np.array([math.sin(turn_yaw) - math.sin(yaw), math.cos(yaw) - math.cos(turn_yaw)])
        point = axle + step + offset * np.array([math.cos(turn_yaw), math.sin(turn_yaw)])
        points.append(point)
        yaws.append(turn_yaw)
        if math.degrees(angle) >= root["critical_start_deg"] - 1e-10:
            critical.append(point)
    # Bound the displacement from any sampled interval to its nearest sample.
    angular_pad = sweep / (2 * ARC_SEGMENTS)
    arc_pad = math.hypot(radius, offset) * angular_pad
    point_pad = max(arc_pad, runup / (2 * STRAIGHT_SEGMENTS))
    body_pad = point_pad + angular_pad * float(np.linalg.norm(np.maximum(-BODY_LO, BODY_HI)))
    assert len(critical) == 37 and len(points) == 73
    return np.asarray(points), np.asarray(yaws), np.asarray(critical), point_pad, body_pad


def solve(auth, role, isolated):
    started = time.monotonic()
    audit = role == "audit"
    guard = make_guard(min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]) - 5, audit=True)
    root = core.read(DOC / "ROOT.json")
    atlas = core.read(core.ROOT / auth["geometry"][role])
    assert atlas["identity"]["scene_sha256"] == auth["scene_sha256"]
    obstacles = atlas["obstacles"]
    assert len(obstacles) == 21 and obstacles[root["obstacle"]]["kind"] == "box"
    points, yaws, critical, point_pad, body_pad = poses(root, auth["vehicle"], audit)
    point_clearance = scalar_clearance if audit else clearance
    goal = root["goal"]
    goal_clearance = {name: point_clearance(goal, {name: shape}) for name, shape in obstacles.items()}
    goal_clearance["arena_boundary"] = 7. - max(map(abs, goal))
    goal_obstacle = min(goal_clearance, key=goal_clearance.get)
    reference_clearance = {name: min(point_clearance(pt, {name: shape}) for pt in points) - point_pad
                           for name, shape in obstacles.items()}
    reference_clearance["arena_boundary"] = 7. - float(np.abs(points).max()) - point_pad
    reference_obstacle = min(reference_clearance, key=reference_clearance.get)
    body = template_clearances(points, yaws, obstacles, body_pad, guard, audit)
    goal_entry = float(np.linalg.norm(points - goal, axis=1).min())

    known = core.read(core.ROOT / auth["role_source"][role])["checked"]
    allowed = {row["root"] for row in known if row["role"] == "clear_in_fixed_scope"}
    allowed.add("train_wide_southeast_rect9_westbound")
    eval_match = match_role(root, {"integration_sha256": "pending_zero_step"}, eval_registry(auth), .65, audit)
    comparisons = []
    for item in auth["prior_paths"]:
        guard()
        assert item["root"] in allowed or item.get("format") == "t792"
        trace = route(item, audit)
        comparisons.append(dict(root=item["root"], arm=item["weight"],
                                corridor_m=round(float(distances(critical, trace, guard, audit).min()) - point_pad, 8),
                                start_m=round(math.dist(root["start"], trace[0]), 8),
                                goal_m=round(math.dist(goal, item["identity"]["goal_xy"]), 8)))
    assert len(comparisons) == 34
    gates = dict(goal_entry=goal_entry <= .20, goal_clearance=goal_clearance[goal_obstacle] >= .50,
                 reference_clearance=reference_clearance[reference_obstacle] >= .30,
                 body_clearance=min(body.values()) > 0., role=not eval_match["exact"] and not eval_match["joint_near"],
                 train_corridor=min(row["corridor_m"] for row in comparisons) >= .65,
                 train_lineage=min(min(row["start_m"], row["goal_m"]) for row in comparisons) >= .65)
    guard()
    return dict(state="NORTHEAST_CLUSTER_TURN_STATIC_AUDITED", root=root["id"], gates=gates, qualified=all(gates.values()),
                goal_clearance_m=round(goal_clearance[goal_obstacle], 8), goal_obstacle=goal_obstacle,
                reference_clearance_m=round(reference_clearance[reference_obstacle], 8), reference_obstacle=reference_obstacle,
                goal_entry_m=round(goal_entry, 8), body_clearance_m=body, body_pad_m=round(body_pad, 8),
                comparisons=comparisons, evaluation_metadata=eval_match, native=0, native_initializations=0,
                native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0,
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    arguments = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if arguments.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        with patch.object(SUPERVISOR, "run_once", supervise_role):
            SUPERVISOR.main()
    else:
        role = "audit" if arguments.audit else "main"
        progress = core.read(RUN / "PROGRESS.json")
        gate = progress["role_isolation"][role]
        assert progress["supervisor_pid"] == os.getppid() and os.sched_getaffinity(0) == {14}
        assert gate["sampled_seconds"] >= 30 and auth["start_epoch"] <= gate["end_epoch"] < auth["stop_epoch"]
        isolated = gate["sampled_seconds"]
        if any(SUPERVISOR.overlapping_pids().values()):
            isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
        core.write(RUN / f"{role}_result.json", solve(auth, role, isolated))
