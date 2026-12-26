"""Screen one training-only passage along the north face of Stage rectangle four."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco
import numpy as np

import memory_weighted_vehicle_envelope as execution
from memory_weighted_center_gap_identity import clearance
from memory_weighted_northwest_lineage_screen import lower_bound
from memory_weighted_northwest_lineage_screen_recovery import scalar_clearance
from memory_weighted_remaining_endpoint_role_audit import eval_registry, match_role
from memory_weighted_south_rect_rear_lineage import route, slab_intersection
from memory_weighted_west_flank_path_separation import distances
from memory_weighted_wide_southeast_short_approach import circle_hit, envelope_clearance

core = execution.core
DOC = execution.DOC.with_name("northwest_rect4_north_face_departure")
RUN = execution.RUN.with_name(DOC.name)


def side_return(point, yaw, obstacles, wall, audit):
    origin = np.array([point[0] + .48 * math.cos(yaw), point[1] + .48 * math.sin(yaw), .36])
    hits = []
    for ray, theta in enumerate(np.linspace(-.75 * math.pi, .75 * math.pi, 48)):
        if theta > -math.pi / 4:
            continue
        direction = np.array([math.cos(yaw + theta), math.sin(yaw + theta), 0.])
        ranges = []
        for name, shape in obstacles.items():
            box = shape["kind"] == "box"
            height = shape["size"][2 if box else 1]
            if abs(origin[2] - shape["position"][2]) >= height:
                continue
            if not audit:
                kind = mujoco.mjtGeom.mjGEOM_BOX if box else mujoco.mjtGeom.mjGEOM_CYLINDER
                distance = mujoco.mju_rayGeom(np.array(shape["position"]), np.eye(3).ravel(),
                                             np.array(shape["size"]), origin, direction, kind)
            elif box:
                distance = slab_intersection(origin, direction, shape["position"], shape["size"])
            else:
                distance = circle_hit(origin[:2], direction[:2], shape, True)
            if 0. <= distance < 6.:
                ranges.append((distance, name))
        if ranges:
            nearest, name = min(ranges)
            if name == wall:
                hits.append((nearest, ray, theta))
    if not hits:
        return None
    value, index, angle = min(hits)
    return dict(distance_m=round(value, 8), ray=index, relative_bearing_deg=round(math.degrees(angle), 7))


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = execution.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    load = lambda path: core.read(core.ROOT / path)
    atlas, body = (load(auth[key][role]) for key in ("geometry", "envelope"))
    assert atlas["identity"] == body["identity"]
    obstacles = atlas["obstacles"]
    assert len(obstacles) == 21 and all(g["quaternion"] == [1., 0., 0., 0.] for g in obstacles.values())
    root = core.read(DOC / "ROOT.json")
    assert root["split"] == "training_only" and root["obstacle"] == "real_rect_obs_4"
    start, goal = np.array(root["start"]), np.array(root["goal"])
    yaw = math.atan2(*(goal - start)[::-1])
    cos, sin = math.cos(yaw), math.sin(yaw)
    wall = obstacles[root["obstacle"]]
    assert wall["kind"] == "box"
    north_face = wall["position"][1] + wall["size"][1]
    left, right = root["critical_x_m"]
    assert wall["position"][0] - wall["size"][0] <= left < right <= wall["position"][0] + wall["size"][0]
    assert start[0] < left < right < goal[0] and north_face < start[1] < goal[1]
    assert max(abs(start[1] - north_face - 1.4), abs(goal[1] - north_face - 1.65)) < 1e-6
    assert root["start_yaw_rad"] == yaw

    bound = body["bounds"]["all_geometries"]
    local = [(x, y) for x in (bound["lower_m"][0], bound["upper_m"][0])
             for y in (bound["lower_m"][1], bound["upper_m"][1])]
    if audit:
        corners = np.array([(cos * x - sin * y, sin * x + cos * y) for x, y in local])
    else:
        corners = np.array(local) @ np.array([[cos, sin], [-sin, cos]])
    lo = corners.min(axis=0) + np.minimum(start, goal)
    hi = corners.max(axis=0) + np.maximum(start, goal)
    body_gaps = {name: round(envelope_clearance(lo, hi, geom, audit) - .01, 8)
                 for name, geom in obstacles.items()}
    body_gaps["arena_boundary"] = round(float(min((7 - hi).min(), (7 + lo).min())) - .01, 8)

    point_gap = scalar_clearance if audit else clearance
    line = np.linspace(start, goal, 65)
    reference = lower_bound(np.array([point_gap(point, obstacles) for point in line]), line)
    goal_gap = round(point_gap(goal, obstacles), 8)
    x = np.linspace(left, right, 65)
    critical = np.column_stack((x, start[1] + (x - start[0]) * math.tan(yaw)))
    returns = [side_return(critical[i], yaw, obstacles, root["obstacle"], audit) for i in (0, 16, 32, 48, 64)]

    roles = {row["root"] for row in load(auth["role_source"][role])["checked"]
             if row["role"] == "clear_in_fixed_scope"} | {"train_wide_southeast_rect9_westbound",
                                                         "train_north_inner_southbound"}
    starts = list(auth["known_starts"])
    goals = list(auth["known_goals"])
    gaps = []
    for item in auth["prior_paths"]:
        guard()
        assert item["root"] in roles or item.get("format") == "t792"
        track = route(item, audit)
        starts.append(track[0])
        goals.append(item["identity"]["goal_xy"])
        samples = distances(critical, track, guard, audit)
        gaps.append(dict(root=item["root"], weight=item["weight"], lower_m=lower_bound(samples, critical),
                         smallest_sample_m=round(float(samples.min()), 8)))
    nearest_start = round(min(math.dist(start, point) for point in starts), 8)
    nearest_goal = round(min(math.dist(goal, point) for point in goals), 8)
    registry = match_role(root, {"integration_sha256": "pending"}, eval_registry(auth), .65, audit)
    departure = round(float(critical[-1, 1] - critical[0, 1]), 8)
    gates = dict(
        clearance=min(body_gaps.values()) > 0., reference=reference >= .30, goal=goal_gap >= .50,
        departure=departure >= .05, visibility=any(hit and .80 <= hit["distance_m"] <= 1.80 for hit in returns),
        lineage=min(nearest_start, nearest_goal) >= .65, route=min(item["lower_m"] for item in gaps) >= .65,
        role=not registry["exact"] and not registry["joint_near"],
    )
    guard()
    return dict(state="STAGE_NORTHWEST_RECT4_NORTH_FACE_STATIC_AUDITED", root=root["id"], gates=gates,
                static_qualified=all(gates.values()), swept_lower_m=lo.round(9).tolist(),
                swept_upper_m=hi.round(9).tolist(), body_gaps_m=body_gaps,
                reference_gap_m=reference, goal_gap_m=goal_gap, side_departure_m=departure,
                nominal_right_returns=returns, route_separations=gaps, min_start_m=nearest_start,
                min_goal_m=nearest_goal, evaluation_metadata=registry,
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                optimizer_steps=0, sampling=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(execution, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            execution.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
