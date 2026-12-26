"""Screen one fixed, independently routed Stage training arc."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_per_geometry_all_angle_clearance as occupied
from memory_weighted_north_suffix_ray_transition import ANGLES, ray_row
from memory_weighted_northwest_rect4_north_face_departure import side_return
from memory_weighted_remaining_endpoint_role_audit import eval_registry, match_role
from memory_weighted_south_rect_rear_lineage import route
from memory_weighted_southwest_rect8_north_arc import clearance_by_shape
from memory_weighted_west_flank_path_separation import distances

runner, core = occupied.runner, occupied.core
DOC = runner.DOC.with_name("east_northeast_circle_arc")
RUN = runner.RUN.with_name(DOC.name)


def arc(start, radius, offset, angles, audit):
    if audit:
        return np.asarray([(start[0] + offset * (1 - math.cos(a)) - radius * math.sin(a),
                            start[1] - radius - offset * math.sin(a) + radius * math.cos(a))
                           for a in angles])
    forward = radius * np.sin(angles) + offset * (np.cos(angles) - 1)
    lateral = radius * (1 - np.cos(angles)) + offset * np.sin(angles)
    return start - np.column_stack((forward, lateral))


def first_return(point, yaw, shapes, obstacle, audit):
    if audit:
        engine = None
    else:
        import mujoco as engine
    frame = dict(poses=np.array([[*point, yaw]]), states=np.zeros((1, 120)), actions=np.zeros((1, 2)))
    hits = []
    for i, angle in enumerate(ANGLES):
        if abs(angle) <= math.radians(15):
            ray = ray_row(frame, 0, i, shapes, audit, engine)
            if ray["predicted_surface"] == obstacle:
                hits.append(dict(beam=i, distance_m=ray["predicted_m"]))
    return min(hits, key=lambda hit: (hit["distance_m"], hit["beam"]), default=None)


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"

    def source(name):
        return core.read(core.ROOT / auth[name][role])

    atlas, topology, body = (source(key) for key in ("geometry", "topology", "envelope"))
    assert atlas["identity"] == topology["identity"] == body["identity"]
    shape = source("turn_shape")["shape"]
    assert shape["scene_sha256"] == atlas["identity"]["scene_sha256"]
    offset = shape["rear_to_target_reference_m"]
    root = core.read(DOC / "ROOT.json")
    assert root["split"] == "training_only" and root["start_yaw_rad"] == math.pi
    start, goal = (np.asarray(root[key]) for key in ("start", "goal"))
    x, y = start - goal
    radius = float((x*x + y*y + 2 * offset * x) / (2 * y))
    end = math.atan2(x + offset, radius - y) - math.atan2(offset, radius)
    assert radius >= shape["commanded_rear_turn_radius_m"]
    assert 0. < root["critical_angles_rad"][0] < root["critical_angles_rad"][1] < end
    span = np.linspace(0., end, 65)
    points = arc(start, radius, offset, span, audit)
    np.testing.assert_allclose(points[0], start, rtol=0., atol=1e-10)
    np.testing.assert_allclose(points[-1], goal, rtol=0., atol=1e-10)
    reference_radius = math.hypot(radius, offset)

    window = np.linspace(*root["critical_angles_rad"], 65)
    critical = arc(start, radius, offset, window, audit)
    arc_pad = reference_radius * float(window[1] - window[0]) / 2
    starts, goals = list(auth["known_starts"]), list(auth["known_goals"])
    separation = []
    for item in auth["prior_paths"]:
        guard()
        track = route(item, audit)
        starts.append(track[0])
        goals.append(item["identity"]["goal_xy"])
        gap = float(distances(critical, track, guard, audit).min()) - arc_pad
        separation.append(dict(root=item["root"], weight=item["weight"], lower_m=round(gap, 8)))
    start_gap = min(math.dist(start, p) for p in starts)
    goal_gap = min(math.dist(goal, p) for p in goals)
    role_match = match_role(root, {"integration_sha256": "pending"}, eval_registry(auth), .65, audit)
    gates = dict(lineage=min(start_gap, goal_gap) >= .65,
                 route=min(row["lower_m"] for row in separation) >= .65,
                 role=not role_match["exact"] and not role_match["joint_near"])
    result = dict(state="STAGE_EAST_NORTHEAST_CIRCLE_ARC_AUDITED", root=root["id"], gates=gates,
                  rear_radius_m=round(radius, 8), terminal_rotation_deg=round(math.degrees(end), 8),
                  route_separation=separation, start_gap_m=round(start_gap, 8), goal_gap_m=round(goal_gap, 8),
                  evaluation_metadata=role_match, geometry=None, native_initializations=0, native=0,
                  native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)
    if not all(gates.values()):
        return dict(result, static_qualified=False)

    shapes = deepcopy(atlas["obstacles"])
    obstacle = root["obstacle"]
    assert len(shapes) == 21 and shapes[obstacle]["kind"] == "cylinder"
    original = list(shapes[obstacle]["position"])
    shapes[obstacle]["position"][:2] = root["obstacle_xy"]
    geoms = {g["id"]: g for g in topology["geometries"]}
    joints = {j["id"]: j for j in topology["joints"]}
    assert len(geoms) == len(body["rows"]) == 26
    obstacles = {name: {name: value} for name, value in shapes.items()}
    obstacles["arena_boundary"] = None
    clearances = {}
    for name, value in obstacles.items():
        bounds = clearance_by_shape(points, root["start_yaw_rad"] + span, value, body["rows"],
                                    geoms, joints, reference_radius, guard, audit)
        index = min(bounds, key=lambda key: (bounds[key], key))
        clearances[name] = dict(id=index, lower_m=bounds[index])
    point_gap = occupied.scalar_clearance if audit else occupied.clearance
    solid = [{name: value} for name, value in shapes.items()]
    ref_gap = min(point_gap(p, block) for p in points for block in solid) - reference_radius * end / 128
    target_gap = min(point_gap(goal, block) for block in solid)
    first = first_return(start, root["start_yaw_rad"], shapes, obstacle, audit)
    tail = [side_return(points[i], root["start_yaw_rad"] + span[i], shapes, obstacle, audit)
            for i in (48, 52, 56, 60, 64)]
    gates.update(clearance=min(value["lower_m"] for value in clearances.values()) > 0.,
                 reference=ref_gap >= .30, target=target_gap >= .50,
                 visibility=bool(first and 1.50 <= first["distance_m"] <= 2.50
                                 and any(hit and hit["distance_m"] <= 1.80 for hit in tail)))
    guard()
    return dict(result, static_qualified=all(gates.values()), geometry=dict(clearances=clearances,
                original_obstacle_xyz=original, moved_obstacle_xyz=shapes[obstacle]["position"],
                reference_gap_m=round(ref_gap, 8), target_gap_m=round(target_gap, 8),
                first_return=first, right_tail_returns=tail))


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
