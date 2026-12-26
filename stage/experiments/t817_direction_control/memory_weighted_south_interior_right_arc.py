"""Screen a new training arc with full and conditional occupancy bounds."""

from copy import deepcopy
from itertools import pairwise
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_interior_left_arc as prior

runner, core, occupied = prior.runner, prior.core, prior.occupied
DOC = runner.DOC.with_name("south_interior_right_arc")
RUN = runner.RUN.with_name(DOC.name)


def arc(start, radius, offset, angles, audit):
    points = prior.arc(start, radius, offset, angles, audit)
    points[:, 1] = 2 * start[1] - points[:, 1]
    return points


def target_return(point, yaw, shapes, target, side, audit):
    if audit:
        engine = None
    else:
        import mujoco as engine
    archive = dict(poses=np.array([[*point, yaw]]), states=np.zeros((1, 120)), actions=np.zeros((1, 2)))
    hits = []
    for beam, angle in enumerate(prior.ANGLES):
        in_sector = angle >= math.pi / 4 if side else abs(angle) <= math.radians(15)
        if in_sector:
            ray = prior.ray_row(archive, 0, beam, shapes, audit, engine)
            if ray["predicted_surface"] == target:
                hits.append(dict(beam=beam, distance_m=ray["predicted_m"]))
    return min(hits, key=lambda hit: (hit["distance_m"], hit["beam"]), default=None)


def tilt_pad(geom, joints, maximum_tilt, audit):
    points = [(0., 0., 0.), *(joints[i]["anchor_body_m"] for i in geom["ancestor_joints"]),
              geom["center_body_m"]]
    distances = [math.dist(a, b) if audit else float(np.linalg.norm(np.asarray(a) - b))
                 for a, b in pairwise(points)]
    radius = max(geom["radius_m"], math.hypot(*geom["size_m"]),
                 sum(geom["size_m"][:2]))  # Encloses each supported shape; conservative for boxes.
    return 2 * (math.fsum(distances) + radius) * math.sin(math.radians(maximum_tilt) / 2) + 1e-6


def occupancy(points, span, reference_radius, shapes, body, topology, heights, guard, audit):
    geometry = {g["id"]: g for g in topology["geometries"]}
    joints = {j["id"]: j for j in topology["joints"]}
    assert len(geometry) == len(body["rows"]) == 26
    floors = {g["id"]: g["floor_m"] for g in heights["conditional_heights"]}
    pads = {i: tilt_pad(g, joints, heights["domain"]["tilt_deg_max"], audit) for i, g in geometry.items()}
    obstacle_names = {**shapes, "arena_boundary": None}
    records = {}
    for key, shape in obstacle_names.items():
        guard()
        value = None if shape is None else {key: shape}
        full = prior.clearance_by_shape(points[::-1], (math.pi - span)[::-1], value, body["rows"],
                                       geometry, joints, reference_radius, guard, audit)
        top = None if shape is None else shape["position"][2] + shape["size"][2 if shape["kind"] == "box" else 1]
        kept = [i for i in full if top is None or floors.get(i, -math.inf) < top + .01]
        original_id = min(full, key=lambda i: (full[i], i))
        conditional_id = min(kept, key=lambda i: (full[i] - pads[i], i))
        records[key] = dict(full_m=full[original_id], full_id=original_id, conditional_id=conditional_id,
                            conditional_m=math.floor((full[conditional_id] - pads[conditional_id] - 1e-8) * 1e8) / 1e8,
                            excluded=sorted(set(full) - set(kept)))
    return records


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"

    def source(name):
        return core.read(core.ROOT / auth[name][role])

    atlas, topology, body, heights = (source(key) for key in ("geometry", "topology", "envelope", "height_domain"))
    assert atlas["identity"] == topology["identity"] == body["identity"] == heights["identity"]
    assert heights["camera_certified"] and heights["observed_domain_complete"]
    shape = source("turn_shape")["shape"]
    assert shape["scene_sha256"] == atlas["identity"]["scene_sha256"]
    offset = shape["rear_to_target_reference_m"]
    root = core.read(DOC / "ROOT.json")
    assert root["split"] == "training_only" and root["start_yaw_rad"] == math.pi
    start, goal = (np.asarray(root[key]) for key in ("start", "goal"))
    x, y = start[0] - goal[0], goal[1] - start[1]
    radius = float((x*x + y*y + 2 * offset*x) / (2*y))
    end = math.atan2(x + offset, radius - y) - math.atan2(offset, radius)
    assert radius >= shape["commanded_rear_turn_radius_m"]
    assert 0. < root["critical_angles_rad"][0] < root["critical_angles_rad"][1] < end
    span = np.linspace(0., end, 65)
    points = arc(start, radius, offset, span, audit)
    np.testing.assert_allclose(points[[0, -1]], [start, goal], rtol=0., atol=1e-10)
    reference_radius = math.hypot(radius, offset)
    window = np.linspace(*root["critical_angles_rad"], 65)
    critical = arc(start, radius, offset, window, audit)
    arc_pad = reference_radius * float(window[1] - window[0]) / 2
    starts, goals = list(auth["known_starts"]), list(auth["known_goals"])
    separations = []
    for item in auth["prior_paths"]:
        track = prior.route(item, audit)
        starts.append(track[0])
        goals.append(item["identity"]["goal_xy"])
        gap = float(prior.distances(critical, track, guard, audit).min()) - arc_pad
        separations.append(dict(root=item["root"], weight=item["weight"], lower_m=round(gap, 8)))
    start_gap = min(math.dist(start, point) for point in starts)
    goal_gap = min(math.dist(goal, point) for point in goals)
    match = prior.match_role(root, {"integration_sha256": "pending"}, prior.eval_registry(auth), .65, audit)
    gates = dict(lineage=min(start_gap, goal_gap) >= .65,
                 route=min(row["lower_m"] for row in separations) >= .65,
                 role=not match["exact"] and not match["joint_near"])
    result = dict(state="STAGE_SOUTH_INTERIOR_RIGHT_ARC_AUDITED", root=root["id"], gates=gates,
                  rear_radius_m=round(radius, 8), terminal_rotation_deg=round(math.degrees(end), 8),
                  start_gap_m=round(start_gap, 8), goal_gap_m=round(goal_gap, 8),
                  route_separations=separations, evaluation_metadata=match, geometry=None,
                  native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                  sampling_calls=0, optimizer_steps=0, acceptance=0)
    if not all(gates.values()):
        return dict(result, static_qualified=False, admits="none")

    shapes = deepcopy(atlas["obstacles"])
    target = root["obstacle"]
    assert len(shapes) == 21 and shapes[target]["kind"] == "cylinder"
    original = list(shapes[target]["position"])
    shapes[target]["position"][:2] = root["obstacle_xy"]
    clearances = occupancy(points, span, reference_radius, shapes, body, topology, heights, guard, audit)
    gap = occupied.scalar_clearance if audit else occupied.clearance
    solid = [{name: value} for name, value in shapes.items()]
    reference = min(gap(p, item) for p in points for item in solid) - reference_radius * end / 128
    goal_clearance = min(gap(goal, item) for item in solid)
    first = target_return(start, math.pi, shapes, target, False, audit)
    tail = [target_return(points[i], math.pi - span[i], shapes, target, True, audit) for i in (48, 52, 56, 60, 64)]
    passes_full = min(row["full_m"] for row in clearances.values()) > 0.
    passes_conditional = min(row["conditional_m"] for row in clearances.values()) > 0.
    gates.update(clearance=passes_full or passes_conditional, reference=reference >= .30, target=goal_clearance >= .50,
                 visibility=bool(first and 1.70 <= first["distance_m"] <= 2.50
                                 and any(hit and hit["distance_m"] <= 1.80 for hit in tail)))
    mode = ("full" if passes_full else "conditional") if all(gates.values()) else "none"
    guard()
    return dict(result, static_qualified=all(gates.values()), admits=mode,
                geometry=dict(clearances=clearances, original_obstacle_xyz=original,
                              moved_obstacle_xyz=shapes[target]["position"], first_return=first,
                              left_tail_returns=tail, reference_gap_m=round(reference, 8),
                              target_gap_m=round(goal_clearance, 8)))


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
