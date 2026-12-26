"""Qualify one fixed eastbound rectangular-face departure south of the old field."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_interior_left_arc as prior
import memory_weighted_south_interior_right_arc as right
from memory_weighted_west_extension_northbound import field_boxes

runner, core = prior.runner, prior.core
DOC = runner.DOC.with_name("south_extension_rect8_eastbound")
RUN = runner.RUN.with_name(DOC.name)


def occupancy(auth, role, points, headings, radius, obstacles, field, guard):
    audit = role == "audit"
    topology, envelope, heights = (
        core.read(core.ROOT / auth[key][role]) for key in ("topology", "envelope", "height_domain")
    )
    assert topology["identity"] == envelope["identity"] == heights["identity"]
    assert heights["camera_certified"] and heights["observed_domain_complete"]
    geoms = {row["id"]: row for row in topology["geometries"]}
    joints = {row["id"]: row for row in topology["joints"]}
    floors = {row["id"]: row["floor_m"] for row in heights["conditional_heights"]}
    assert len(geoms) == len(envelope["rows"]) == 26
    pads = {i: right.tilt_pad(geom, joints, heights["domain"]["tilt_deg_max"], audit)
            for i, geom in geoms.items()}
    results = {}
    for name, shape in {**obstacles, **field}.items():
        bounds = prior.clearance_by_shape(
            points[::-1], headings[::-1], {name: shape}, envelope["rows"],
            geoms, joints, radius, guard, audit,
        )
        top = shape["position"][2] + shape["size"][2 if shape["kind"] == "box" else 1]
        assert name in field or top <= .50
        kept = [i for i in bounds if name in field or floors.get(i, -math.inf) < top + .01]
        conditional = {i: math.floor((bounds[i] - pads[i] - 1e-8)*1e8)/1e8 for i in kept}
        full_min = min(bounds, key=lambda i: (bounds[i], i))
        conditional_min = min(conditional, key=lambda i: (conditional[i], i))
        results[name] = dict(full_m=bounds[full_min], full_id=full_min,
                             conditional_m=conditional[conditional_min], conditional_id=conditional_min,
                             full_by_geometry_m=bounds, conditional_by_geometry_m=conditional)
    return results


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    root = core.read(DOC / "ROOT.json")
    atlas = core.read(core.ROOT / auth["geometry"][role])
    turn = core.read(core.ROOT / auth["turn_shape"][role])["shape"]
    assert turn["scene_sha256"] == atlas["identity"]["scene_sha256"]
    assert core.read(core.ROOT / auth["topology"][role])["identity"] == atlas["identity"]
    assert root["split"] == "training_only" and root["start_yaw_rad"] == 0.
    start, goal = (np.asarray(root[key]) for key in ("start", "goal"))
    dx, south = goal - start
    dy = -south
    offset = turn["rear_to_target_reference_m"]
    radius = float((dx*dx + dy*dy + 2*offset*dx)/(2*dy))
    end = math.atan2(dx + offset, radius - dy) - math.atan2(offset, radius)
    assert radius >= turn["commanded_rear_turn_radius_m"] and 0. < end < math.pi/2
    span = np.linspace(0., end, 65)
    points = 2*start - right.arc(start, radius, offset, span, audit)
    np.testing.assert_allclose(points[[0, -1]], [start, goal], rtol=0., atol=1e-10)
    reference_radius = math.hypot(radius, offset)
    window = end*np.linspace(*root["critical_progress_fraction"], 65)
    critical = 2*start - right.arc(start, radius, offset, window, audit)
    critical_pad = reference_radius*float(window[1]-window[0])/2

    starts, goals, tracks = list(auth["known_starts"]), list(auth["known_goals"]), []
    for path in auth["closed_roots"]:
        closed = core.read(core.ROOT / path)
        starts.append(closed["start"])
        goals.append(closed["goal"])
    for item in auth["prior_paths"]:
        guard()
        track = prior.route(item, audit)
        starts.append(track[0])
        goals.append(item["identity"]["goal_xy"])
        gap = float(prior.distances(critical, track, guard, audit).min()) - critical_pad
        tracks.append(dict(root=item["root"], weight=item["weight"], lower_m=round(gap, 8)))
    start_gap = min(math.dist(start, p) for p in starts)
    goal_gap = min(math.dist(goal, p) for p in goals)
    match = prior.match_role(root, {"integration_sha256": "pending"}, prior.eval_registry(auth), .65, audit)

    field = field_boxes(**root["field_xy_m"])
    obstacles = deepcopy(atlas["obstacles"])
    name = root["obstacle"]
    assert len(obstacles) == 21 and obstacles[name]["kind"] == "box"
    old_position = obstacles[name]["position"][:]
    obstacles[name]["position"][:2] = root["obstacle_xy"]
    bounds = occupancy(auth, role, points, -span, reference_radius, obstacles, field, guard)
    solids = [{key: value} for key, value in {**obstacles, **field}.items()]
    gap = prior.occupied.scalar_clearance if audit else prior.occupied.clearance
    reference_gap = min(gap(p, solid) for p in points for solid in solids) - reference_radius*end/128
    target_gap = min(gap(goal, solid) for solid in solids)
    first = right.target_return(start, 0., obstacles, name, False, audit)
    sides = [right.target_return(points[i], -span[i], obstacles, name, True, audit)
             for i in (32, 36, 40, 44, 48)]
    full = min(row["full_m"] for row in bounds.values()) > 0.
    conditioned = (min(row["conditional_m"] for row in bounds.values()) > 0.
                   and all(bounds[key]["full_m"] > 0. for key in field))
    gates = dict(lineage=min(start_gap, goal_gap) >= .65,
                 route=min(row["lower_m"] for row in tracks) >= .65,
                 role=not match["exact"] and not match["joint_near"],
                 clearance=full or conditioned, reference=reference_gap >= .30, target=target_gap >= .50,
                 visibility=bool(first and 1.70 <= first["distance_m"] <= 2.90
                                 and any(hit and hit["distance_m"] <= 2.20 for hit in sides)))
    guard()
    return dict(state="STAGE_SOUTH_EXTENSION_RECT8_EASTBOUND_STATIC_AUDITED", root=root["id"],
                gates=gates, static_qualified=all(gates.values()),
                admit="full" if full else "conditioned" if conditioned else "none",
                rear_radius_m=round(radius, 8), turn_deg=round(math.degrees(end), 8),
                start_gap_m=round(start_gap, 8), goal_gap_m=round(goal_gap, 8), route_separations=tracks,
                evaluation_metadata=match, old_obstacle_xyz=old_position, new_obstacle_xyz=obstacles[name]["position"],
                reference_gap_m=round(reference_gap, 8), target_gap_m=round(target_gap, 8),
                bounds=bounds, first_return=first, left_returns=sides,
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
