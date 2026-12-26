"""Screen the single registered northwest short departure without stepping physics."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_alternating_cylinders as east
import memory_weighted_south_extension_rect8_eastbound as south

prior, core, runner = east.prior, east.core, east.runner
DOC = runner.DOC.with_name("northwest_corner_box_departure")
RUN = runner.RUN.with_name(DOC.name)


def local_arc(radius, offset, angles, audit):
    if audit:
        return np.array([(radius*math.sin(a) - 2*offset*math.sin(a/2)**2,
                          2*radius*math.sin(a/2)**2 + offset*math.sin(a)) for a in angles])
    return np.column_stack((radius*np.sin(angles) + offset*(np.cos(angles)-1),
                            radius*(1-np.cos(angles)) + offset*np.sin(angles)))


def censored_bounds(rows, critical, sampling_pad, audit):
    # Both continuous polylines stay in their axis-aligned bounding rectangles.
    if audit:
        lo = [min(map(float, rows[:, j])) for j in (0, 1)]
        hi = [max(map(float, rows[:, j])) for j in (0, 1)]
        gap = min(math.hypot(*(max(l-p, p-h, 0.) for p, l, h in zip(point, lo, hi, strict=True)))
                  for point in critical)
    else:
        delta = np.maximum(rows.min(axis=0) - critical, critical - rows.max(axis=0))
        gap = np.linalg.norm(np.maximum(delta, 0.), axis=1).min()
    return float(gap) - sampling_pad


def solve(auth, role):
    progress = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    worker = RUN/role
    worker.mkdir()
    os.chdir(worker)
    audit = role == "audit"
    guard = runner.front.make_guard(progress["roles_deadline_epoch"]-4, audit=True)
    engine = None
    if not audit:
        import mujoco as engine

    root = core.read(DOC/"ROOT.json")
    assert root["split"] == "training_only" and root["start_yaw_rad"] == -math.pi/2
    atlas = core.read(core.ROOT/auth["geometry"][role])
    turn = core.read(core.ROOT/auth["turn_shape"][role])["shape"]
    assert turn["scene_sha256"] == atlas["identity"]["scene_sha256"]
    assert core.read(core.ROOT/auth["topology"][role])["identity"] == atlas["identity"]
    start, goal = (np.asarray(root[key]) for key in ("start", "goal"))
    lateral, dy = goal - start
    forward, offset = -dy, turn["rear_to_target_reference_m"]
    radius = float((forward**2 + lateral**2 + 2*offset*forward) / (2*lateral))
    end = math.atan2(forward+offset, radius-lateral) - math.atan2(offset, radius)
    reference_radius = math.hypot(radius, offset)
    assert radius >= turn["commanded_rear_turn_radius_m"] and 0. < end < math.pi/2

    def world_points(angles):
        local = local_arc(radius, offset, angles, audit)
        return start + np.column_stack((local[:, 1], -local[:, 0]))

    span = np.linspace(0., end, 65)
    points = world_points(span)
    np.testing.assert_allclose(points[[0, -1]], [start, goal], rtol=0., atol=1e-10)
    window = end*np.linspace(*root["critical_progress_fraction"], 65)
    critical = world_points(window)
    sampling_pad = reference_radius*float(window[1]-window[0])/2
    starts, goals = list(auth["known_starts"]), list(auth["known_goals"])
    for path in auth["closed_roots"]:
        old = core.read(core.ROOT/path)
        starts.append(old["start"])
        goals.append(old["goal"])
    paths = [(item, prior.route(item, audit)) for item in auth["prior_paths"]]
    for item in auth["extended_records"]:
        arm = east.visibility.record(item, item["identity"]["scene_sha256"], guard)
        paths.append((item, np.vstack((arm["poses"][0, :2], arm["next_poses"][:, :2]))))
    assert len(paths) == 42
    separation = []
    for item, track in paths:
        guard()
        starts.append(track[0])
        goals.append(item["identity"]["goal_xy"])
        lower = float(prior.distances(critical, track, guard, audit).min()) - sampling_pad
        separation.append(dict(root=item["root"], arm=item.get("weight", item.get("arm")), lower_m=round(lower, 8)))
    closed_lower = []
    closed_start = core.read(core.ROOT/auth["censored_root"])["start"]
    for path in auth["censored_telemetry"]:
        guard()
        rows = np.fromfile(core.ROOT/path, dtype="<f8").reshape(-1, 20)[:, 2:4]
        assert rows[-2, 1] >= -9. > rows[-1, 1] and np.isfinite(rows).all()
        track = np.vstack((closed_start, rows))
        closed_lower.append(round(censored_bounds(track, critical, sampling_pad, audit), 8))

    identity = prior.match_role(root, {"integration_sha256":"pending"}, prior.eval_registry(auth), .65, audit)
    start_gap = min(math.dist(start, point) for point in starts)
    goal_gap = min(math.dist(goal, point) for point in goals)
    target = root["obstacle"]
    obstacles = deepcopy(atlas["obstacles"])
    assert len(obstacles) == 21 and obstacles[target]["kind"] == "box"
    obstacles[target]["position"][:2] = root["obstacle_xy"]
    field = east.field_boxes(**root["field_xy_m"])
    headings = root["start_yaw_rad"] + span
    # The existing occupation helper reverses its arrays before applying the
    # continuous spacing deduction. Give it decreasing headings.
    assert np.all(np.diff(headings) > 0.)
    bounds = south.occupancy(auth, role, points[::-1], headings[::-1], reference_radius, obstacles, field, guard)
    solids = [{name: value} for name, value in {**obstacles, **field}.items()]
    distance = prior.occupied.scalar_clearance if audit else prior.occupied.clearance
    free_line = min(distance(point, shape) for point in points for shape in solids) - reference_radius*end/128
    free_goal = min(distance(goal, shape) for shape in solids)

    early = end*np.asarray(root["early_probe_fractions"])
    echoes = []
    for point, delta in zip(world_points(early), early, strict=True):
        guard()
        frame = dict(poses=np.array([[*point, root["start_yaw_rad"]+delta]]),
                     states=np.zeros((1, 120)), actions=np.zeros((1, 2)))
        rays = [prior.ray_row(frame, 0, i, obstacles, audit, engine) for i in range(48)]
        hits = [ray for ray in rays if -80. <= ray["relative_bearing_deg"] <= -15.
                and ray["predicted_surface"] == target and ray["predicted_m"] <= 2.20]
        hit = min(hits, key=lambda ray: (ray["predicted_m"], ray["ray"]), default=None)
        echoes.append(None if hit is None else dict(ray=hit["ray"], distance_m=hit["predicted_m"]))
    full = all(value["full_m"] > 0. for value in bounds.values())
    conditioned = all(value["conditional_m"] > 0. for value in bounds.values())
    boundary = min(min(bounds[key]["full_m"], bounds[key]["conditional_m"]) for key in field)
    gates = dict(lineage=min(start_gap, goal_gap) >= .65,
                 route=min([row["lower_m"] for row in separation] + closed_lower) >= .65,
                 role=not identity["exact"] and not identity["joint_near"], clearance=full or conditioned,
                 boundary=boundary >= root["minimum_body_boundary_reserve_m"],
                 reference=free_line >= .30, target=free_goal >= .50,
                 visibility=bool(echoes[0]) and sum(map(bool, echoes)) >= 3)
    return dict(state="STAGE_NORTHWEST_CORNER_BOX_STATIC_AUDITED", root=root["id"],
                gates=gates, static_qualified=all(gates.values()),
                admit="full" if full else "conditioned" if conditioned else "none",
                start_gap_m=round(start_gap, 8), goal_gap_m=round(goal_gap, 8),
                route_separations=separation, censored_route_lower_m=closed_lower,
                evaluation_metadata=identity, new_obstacle_xyz=obstacles[target]["position"],
                bounds=bounds, body_boundary_reserve_m=round(boundary, 8),
                rear_radius_m=round(radius, 8), departure_yaw_deg=round(math.degrees(end), 8),
                reference_gap_m=round(free_line, 8), target_gap_m=round(free_goal, 8), early_right_returns=echoes,
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json", solve(auth, role))
