"""Check a locked Stage training arc and an unexecuted target reentry witness."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_alternating_cylinders as east
import memory_weighted_north_band_crosswall as north
import memory_weighted_north_band_route_screen as screen
import memory_weighted_northwest_corner_box_departure as northwest
import memory_weighted_south_extension_rect8_eastbound as south

prior, runner, core = north.prior, north.runner, north.core
DOC = runner.DOC.with_name("northeast_reentry_two_post")
RUN = runner.RUN.with_name(DOC.name)


def arc(start, yaw, angles, radius, offset, audit):
    forward = np.array([math.cos(yaw), math.sin(yaw)])
    right = np.array([forward[1], -forward[0]])
    local = northwest.local_arc(radius, offset, angles, audit)
    return start + local[:, :1] * forward + local[:, 1:] * right


def route_gaps(auth, blocks, pads, guard, audit):
    results = []
    samples = np.concatenate(blocks)
    count = len(blocks[0])

    def emit(source, low):
        critical = round(float(min(low[:count])) - pads[0], 8)
        whole = round(float(min(low[count:])) - pads[1], 8)
        results.append(dict(source=source, critical_lower_m=critical, whole_arc_lower_m=whole))

    for item in auth["prior_paths"] + auth["extended_records"]:
        guard()
        if "restore_index" in item:
            data = east.visibility.record(item, item["identity"]["scene_sha256"], guard)
            path = np.vstack((data["poses"][0, :2], data["next_poses"][:, :2]))
        else:
            path = prior.route(item, audit)
        emit(item["path"], prior.distances(samples, path, guard, audit))
    assert len(results) == 42
    for source in auth["telemetry"]:
        boxes = screen.telemetry_boxes(source, guard, audit)
        bounds = np.asarray(boxes).transpose(1, 0, 2)
        lower = [screen.box_distance(point, bounds, audit) for point in samples]
        emit(source["path"], lower)
    assert len(results) == 48
    return results


def returns(root, points, yaws, obstacles, guard, audit):
    engine = None
    if not audit:
        import mujoco as engine
    hits = {post["name"]: [] for post in root["posts"]}
    for point, yaw in zip(points, yaws, strict=True):
        guard()
        frame = dict(poses=np.array([[*point, yaw]]), states=np.zeros((1, 120)), actions=np.zeros((1, 2)))
        readings = [prior.ray_row(frame, 0, i, obstacles, audit, engine) for i in range(48)]
        for name, series in hits.items():
            visible = [ray for ray in readings if 15. <= ray["relative_bearing_deg"] <= 80.
                       and ray["predicted_surface"] == name and ray["predicted_m"] <= 2.20]
            best = min(visible, key=lambda row: (row["predicted_m"], row["ray"]), default=None)
            series.append(None if best is None else dict(ray=best["ray"], distance_m=best["predicted_m"]))
    return hits


def bound_summary(auth, role, points, decreasing_yaws, radius, obstacles, field, guard):
    return south.occupancy(auth, role, points[::-1], decreasing_yaws[::-1], radius, obstacles, field, guard)


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    worker = RUN / role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    root = core.read(DOC / "ROOT.json")
    atlas, topology, shape_data = (core.read(core.ROOT / auth[key][role])
                                  for key in ("geometry", "topology", "turn_shape"))
    turn = shape_data["shape"]
    assert atlas["identity"] == topology["identity"]
    assert turn["scene_sha256"] == atlas["identity"]["scene_sha256"]
    assert root["split"] == "training_only" and root["start_yaw_rad"] == -math.pi/2
    start, goal = (np.asarray(root[key]) for key in ("start", "goal"))
    sideways, forward = start - goal
    offset = turn["rear_to_target_reference_m"]
    radius = float((forward**2 + sideways**2 + 2*offset*forward)/(2*sideways))
    end = math.atan2(forward + offset, radius - sideways) - math.atan2(offset, radius)
    assert radius >= turn["commanded_rear_turn_radius_m"] and 0. < end < math.pi/2
    initial_yaw = root["start_yaw_rad"]
    span = np.linspace(0., end, 65)
    points = arc(start, initial_yaw, span, radius, offset, audit)
    np.testing.assert_allclose(points[[0, -1]], [start, goal], rtol=0., atol=1e-10)
    reference_radius = math.hypot(radius, offset)
    critical = np.linspace(*(end*np.array(root["critical_progress_fraction"])), 65)
    critical_points = arc(start, initial_yaw, critical, radius, offset, audit)
    gaps = route_gaps(auth, (critical_points, points),
                      (.5 * reference_radius * float(critical[1]-critical[0]), reference_radius*end/128),
                      guard, audit)
    start_gap, goal_gap = north.lineage(auth, root, guard, audit)
    roles = prior.match_role(root, {"integration_sha256": "pending"}, prior.eval_registry(auth), .65, audit)

    shapes = deepcopy(atlas["obstacles"])
    assert len(shapes) == 21 and len(root["posts"]) == 2
    for post in root["posts"]:
        obstacle = shapes[post["name"]]
        assert obstacle["kind"] == "cylinder" and abs(obstacle["size"][0] - .25) < 1e-7
        obstacle["position"][:2] = post["xy"]
    field = south.field_boxes(**root["field_xy_m"])
    primary = bound_summary(auth, role, points, initial_yaw - span, reference_radius, shapes, field, guard)
    loop_radius = 1.05 * turn["commanded_rear_turn_radius_m"]
    cycle = np.linspace(0., math.tau, 129)
    goal_yaw = initial_yaw - end
    loop = arc(goal, goal_yaw, cycle, loop_radius, offset, audit)
    np.testing.assert_allclose(loop[[0, -1]], [goal, goal], rtol=0., atol=1e-10)
    loop_reference_radius = math.hypot(loop_radius, offset)
    reentry = bound_summary(auth, role, loop, goal_yaw - cycle, loop_reference_radius, shapes, field, guard)

    solids = [{key: val} for key, val in {**shapes, **field}.items()]
    gap = prior.occupied.scalar_clearance if audit else prior.occupied.clearance
    reference_gap = min(gap(p, o) for p in points for o in solids) - reference_radius*end/128
    loop_gap = min(gap(p, o) for p in loop for o in solids) - loop_reference_radius*math.tau/256
    target_gap = min(gap(goal, o) for o in solids)
    early = end * np.asarray(root["early_probe_fractions"])
    echoes = returns(root, arc(start, initial_yaw, early, radius, offset, audit),
                     initial_yaw - early, shapes, guard, audit)
    first_post = echoes[root["posts"][0]["name"]]
    body = [*primary.values(), *reentry.values()]
    full = all(row["full_m"] > 0. for row in body)
    conditioned = all(row["conditional_m"] > 0. for row in body)
    boundary = min(min(part[key]["full_m"], part[key]["conditional_m"])
                   for part in (primary, reentry) for key in field)
    gates = dict(lineage=min(start_gap, goal_gap) >= .65,
                 route=min(row["critical_lower_m"] for row in gaps) >= .65,
                 role=not roles["exact"] and not roles["joint_near"],
                 clearance=full or conditioned, boundary=boundary >= root["minimum_body_boundary_reserve_m"],
                 reference=min(reference_gap, loop_gap) >= .30, target=target_gap >= .50,
                 visibility=bool(first_post[0]) and sum(hit is not None for hit in first_post) >= 3)
    guard()
    return dict(state="STAGE_NORTHEAST_REENTRY_TWO_POST_STATIC_AUDITED", root=root["id"],
                gates=gates, static_qualified=all(gates.values()),
                admit="full" if full else "conditioned" if conditioned else "none",
                route_gaps=gaps, start_gap_m=round(start_gap, 8), goal_gap_m=round(goal_gap, 8),
                evidence_role=roles, bounds=primary, reentry_bounds=reentry,
                rear_radius_m=round(radius, 8), departure_turn_deg=round(math.degrees(end), 8),
                reentry_radius_m=round(loop_radius, 8), goal_heading_deg=round(math.degrees(goal_yaw), 8),
                reference_gap_m=round(reference_gap, 8), reentry_gap_m=round(loop_gap, 8),
                target_gap_m=round(target_gap, 8), body_boundary_reserve_m=round(boundary, 8), echoes=echoes,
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
