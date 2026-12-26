"""Qualify one locked westbound route through Stage's expanded north band."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_interior_left_arc as prior
import memory_weighted_south_extension_rect8_eastbound as south

runner, core = prior.runner, prior.core
DOC = runner.DOC.with_name("north_band_crosswall")
RUN = runner.RUN.with_name(DOC.name)


def route_bound(screen, start, goal):
    assert screen["state"] == "STAGE_NORTH_BAND_ROUTE_SCREEN"
    assert (screen["archives"], screen["timeout_telemetry"], screen["boundary_telemetry"]) == (42, 2, 2)
    col = screen["columns"].index("all_routes_lower_m")
    tiles = {(row[0], row[1]): row[col] for row in screen["cells"]}
    low = np.minimum(start, goal)
    high = np.maximum(start, goal)
    lower = np.floor((low + 7.) / .5).astype(int)
    upper = np.ceil((high + 7.) / .5).astype(int)
    keys = [(x, y) for x in range(lower[0], upper[0]) for y in range(lower[1], upper[1])]
    assert keys
    return min(tiles.get(cell, -math.inf) for cell in keys), keys


def lineage(auth, root, guard, audit):
    starts, goals = list(auth["known_starts"]), list(auth["known_goals"])
    for source in auth["closed_roots"]:
        item = core.read(core.ROOT / source)
        assert item["split"] == "training_only"
        starts.append(item["start"])
        goals.append(item["goal"])
    for item in auth["prior_paths"] + auth["extended_records"]:
        guard()
        pose = item["identity"].get("actual_execution_pose")
        if pose is None:
            pose = prior.route(item, audit)[0]
        starts.append(pose[:2])
        goals.append(item["identity"]["goal_xy"])
    return (min(math.dist(root["start"], point) for point in starts),
            min(math.dist(root["goal"], point) for point in goals))


def echoes(root, points, angles, shapes, guard, audit):
    engine = None
    if not audit:
        import mujoco as engine
    hits = []
    for point, angle in zip(points, angles, strict=True):
        guard()
        frame = dict(poses=np.array([[*point, root["start_yaw_rad"] + angle]]),
                     states=np.zeros((1, 120)), actions=np.zeros((1, 2)))
        rays = [prior.ray_row(frame, 0, i, shapes, audit, engine) for i in range(48)]
        allowed = [ray for ray in rays if -80. <= ray["relative_bearing_deg"] <= -15.
                   and ray["predicted_surface"] == root["obstacle"] and ray["predicted_m"] <= 2.20]
        best = min(allowed, key=lambda ray: (ray["predicted_m"], ray["ray"]), default=None)
        hits.append(None if best is None else dict(ray=best["ray"], distance_m=best["predicted_m"]))
    return hits


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    worker = RUN / role
    worker.mkdir()
    os.chdir(worker)
    audit = role == "audit"
    root = core.read(DOC / "ROOT.json")
    atlas, topology, turn_data = (
        core.read(core.ROOT / auth[key][role]) for key in ("geometry", "topology", "turn_shape")
    )
    turn = turn_data["shape"]
    assert atlas["identity"] == topology["identity"]
    assert atlas["identity"]["scene_sha256"] == turn["scene_sha256"]
    assert root["split"] == "training_only" and root["start_yaw_rad"] == math.pi

    start, goal = (np.asarray(root[key]) for key in ("start", "goal"))
    forward, lateral = start - goal
    assert min(forward, lateral) > 0.
    offset = turn["rear_to_target_reference_m"]
    radius = float((forward**2 + lateral**2 + 2*offset*forward) / (2*lateral))
    end = math.atan2(forward + offset, radius - lateral) - math.atan2(offset, radius)
    assert radius >= turn["commanded_rear_turn_radius_m"] and 0. < end < math.pi / 2
    assert offset >= 0. and radius * math.cos(end) > offset * math.sin(end)
    span = np.linspace(0., end, 65)
    points = prior.arc(start, radius, offset, span, audit)
    np.testing.assert_allclose(points[[0, -1]], [start, goal], rtol=0., atol=1e-10)
    reference_radius = math.hypot(radius, offset)
    screen = core.read(core.ROOT / auth["route_screen"][role])
    route_gap, route_tiles = route_bound(screen, start, goal)
    start_gap, goal_gap = lineage(auth, root, guard, audit)
    match = prior.match_role(root, {"integration_sha256": "pending"}, prior.eval_registry(auth), .65, audit)

    shapes = deepcopy(atlas["obstacles"])
    obstacle = shapes[root["obstacle"]]
    assert len(shapes) == 21 and obstacle["kind"] == "box"
    assert obstacle["quaternion"] == [1., 0., 0., 0.]
    assert obstacle["size"][0] > 1. and obstacle["size"][1] < .10
    old_position = obstacle["position"][:]
    obstacle["position"][:2] = root["obstacle_xy"]
    field = south.field_boxes(**root["field_xy_m"])
    bounds = south.occupancy(auth, role, points, root["start_yaw_rad"] + span, reference_radius,
                            shapes, field, guard)
    solids = [{key: value} for key, value in {**shapes, **field}.items()]
    gap = prior.occupied.scalar_clearance if audit else prior.occupied.clearance
    reference_gap = min(gap(p, solid) for p in points for solid in solids) - reference_radius * end / 128
    target_gap = min(gap(goal, solid) for solid in solids)
    early = end * np.asarray(root["early_probe_fractions"])
    returns = echoes(root, prior.arc(start, radius, offset, early, audit), early, shapes, guard, audit)
    full = all(row["full_m"] > 0. for row in bounds.values())
    conditioned = all(row["conditional_m"] > 0. for row in bounds.values())
    boundary = min(min(bounds[key]["full_m"], bounds[key]["conditional_m"]) for key in field)
    gates = dict(lineage=min(start_gap, goal_gap) >= .65, route=route_gap >= .80,
                 role=not match["exact"] and not match["joint_near"],
                 clearance=full or conditioned, boundary=boundary >= root["minimum_body_boundary_reserve_m"],
                 reference=reference_gap >= .30, target=target_gap >= .50,
                 visibility=bool(returns[0]) and sum(hit is not None for hit in returns) >= 3)
    guard()
    return dict(state="STAGE_NORTH_BAND_CROSSWALL_STATIC_AUDITED", root=root["id"],
                gates=gates, static_qualified=all(gates.values()),
                admit="full" if full else "conditioned" if conditioned else "none",
                route_lower_m=route_gap, route_tiles=route_tiles,
                start_gap_m=round(start_gap, 8), goal_gap_m=round(goal_gap, 8),
                old_obstacle_xyz=old_position, new_obstacle_xyz=obstacle["position"],
                evidence_role=match, rear_radius_m=round(radius, 8), departure_yaw_deg=round(math.degrees(end), 8),
                reference_gap_m=round(reference_gap, 8), target_gap_m=round(target_gap, 8),
                bounds=bounds, body_boundary_reserve_m=round(boundary, 8), early_right_returns=returns,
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
