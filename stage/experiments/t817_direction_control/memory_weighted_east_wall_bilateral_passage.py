"""Qualify one fixed Stage training passage using only archived geometry."""
from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco
import numpy as np

import memory_weighted_per_geometry_all_angle_clearance as occupied
from memory_weighted_center_gap_collision_trace import RAYS
from memory_weighted_remaining_endpoint_role_audit import eval_registry, match_role
from memory_weighted_south_rect_rear_lineage import route, slab_intersection
from memory_weighted_west_flank_path_separation import distances
from memory_weighted_wide_southeast_short_approach import circle_hit

runner = occupied.runner
core = runner.core
DOC = core.DOC / "east_wall_bilateral_passage"
RUN = core.BASE_RUN / DOC.name


def side_hits(point, shapes, audit):
    origin = np.array([point[0] + .48, point[1], .36])
    sides = {"left": [], "right": []}
    for ray, theta in enumerate(RAYS):
        if abs(theta) < math.pi / 4:
            continue
        direction = np.array([math.cos(theta), math.sin(theta), 0.])
        hits = []
        for name, shape in shapes.items():
            box = shape["kind"] == "box"
            if abs(origin[2] - shape["position"][2]) >= shape["size"][2 if box else 1]:
                continue
            if not audit:
                kind = mujoco.mjtGeom.mjGEOM_BOX if box else mujoco.mjtGeom.mjGEOM_CYLINDER
                gap = mujoco.mju_rayGeom(np.array(shape["position"]), np.eye(3).ravel(),
                                         np.array(shape["size"]), origin, direction, kind)
            elif box:
                gap = slab_intersection(origin, direction, shape["position"], shape["size"])
            else:
                gap = circle_hit(origin[:2], direction[:2], shape, True)
            if 0. <= gap < 6.:
                hits.append((float(gap), name))
        if hits:
            gap, name = min(hits)
            sides["left" if theta > 0 else "right"].append((gap, ray, name))
    return {side: dict(distance_m=round(d, 8), ray=ray, obstacle=name) if hits else None
            for side, hits in sides.items() for d, ray, name in [min(hits, default=(0, 0, ""))]}


def swept_gaps(line, shapes, topology, body, audit, guard):
    geometry = {g["id"]: g for g in topology["geometries"]}
    joints = {j["id"]: j for j in topology["joints"]}
    assert len(geometry) == len(body["rows"]) == 26 and len(shapes) == 21
    obstacles = {key: {key: shape} for key, shape in shapes.items()}
    obstacles["arena_boundary"] = None
    minima = {}
    half_sample = math.dist(line[0], line[-1]) / (2 * (len(line) - 1))
    for item in body["rows"]:
        guard()
        lo, hi = np.array(item["lower_m"]), np.array(item["upper_m"])
        center, radius = None, None
        if item["mode"] == "serial_hinges":
            center, radius = occupied.disk_from_chain(geometry[item["id"]], joints, audit)
            assert np.all(lo <= center - radius + 1e-12)
            assert np.all(hi >= center + radius - 1e-12)
        for name, shape in obstacles.items():
            samples = occupied.component_gap(line, shape, center, radius, lo, hi, audit)
            value = round(float(samples.min()) - half_sample - .01, 8)
            minima[name] = min(minima.get(name, (math.inf, 0)), (value, item["id"]))
    return {name: dict(lower_m=gap, geom_id=geom) for name, (gap, geom) in minima.items()}


def solve(auth, role):
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    atlas, topology, body = (core.read(core.ROOT / auth[key][role])
                             for key in ("geometry", "topology", "envelope"))
    assert atlas["identity"] == topology["identity"] == body["identity"]
    root = core.read(DOC / "ROOT.json")
    assert root["split"] == "training_only" and root["start_yaw_rad"] == 0.
    start, goal = root["start"], root["goal"]
    original = atlas["obstacles"]
    shifted = deepcopy(original)
    wall = shifted[root["shifted_box"]]
    assert wall["kind"] == "box" and all(g["quaternion"] == [1., 0., 0., 0.] for g in shifted.values())
    wall["position"] = [a + b for a, b in zip(wall["position"], root["box_translation_m"], strict=True)]
    left_tip = min(shifted[n]["position"][1] - shifted[n]["size"][0]
                   for n in root["left_obstacles"] if shifted[n]["kind"] == "cylinder")
    wall_tip = wall["position"][1] + wall["size"][1]
    assert start[1] == goal[1] and abs(start[1] - (left_tip + wall_tip) / 2) < 1e-6
    line = np.linspace(start, goal, 65)
    gaps = swept_gaps(line, shifted, topology, body, audit, guard)
    control = swept_gaps(line, original, topology, body, audit, guard)
    shape_gap = occupied.scalar_clearance if audit else occupied.clearance
    obstacles = [{k: v} for k, v in shifted.items()]
    reference = min(shape_gap(p, g) for p in line for g in obstacles) - math.dist(start, goal) / 128
    target = min(shape_gap(goal, g) for g in obstacles)
    critical = np.column_stack((np.linspace(*root["critical_x"], 65), np.full(65, start[1])))
    allowed = {row["root"] for row in core.read(core.ROOT / auth["role_source"][role])["checked"]
               if row["role"] == "clear_in_fixed_scope"} | set(auth["additional_training_ids"])
    starts, goals = list(auth["known_starts"]), list(auth["known_goals"])
    separation = []
    for item in auth["prior_paths"]:
        guard()
        assert item["root"] in allowed or item.get("format") == "t792"
        trace = route(item, audit)
        starts.append(trace[0])
        goals.append(item["identity"]["goal_xy"])
        distance = distances(critical, trace, guard, audit)
        separation.append(dict(root=item["root"], weight=item["weight"],
                               lower_m=occupied.lower_bound(distance, critical)))
    nearest_start = min(math.dist(start, p) for p in starts)
    nearest_goal = min(math.dist(goal, p) for p in goals)
    role_match = match_role(root, {"integration_sha256": "pending"}, eval_registry(auth), .65, audit)
    first = side_hits(start, shifted, audit)
    middle = [side_hits(critical[i], shifted, audit) for i in (0, 16, 32, 48, 64)]

    def visible(hit, names):
        return hit and hit["obstacle"] in names and .80 <= hit["distance_m"] <= 1.55

    gates = dict(body=min(row["lower_m"] for row in gaps.values()) > 0.,
                 reference=reference >= .30, target=target >= .50,
                 lineage=min(nearest_start, nearest_goal) >= .65,
                 route=min(row["lower_m"] for row in separation) >= .65,
                 role=not role_match["exact"] and not role_match["joint_near"],
                 visibility=bool(visible(first["right"], {root["shifted_box"]}) and any(
                     visible(h["left"], root["left_obstacles"]) and visible(h["right"], {root["shifted_box"]})
                     for h in middle)))
    guard()
    return dict(state="EAST_WALL_BILATERAL_PASSAGE_STATIC_SCREEN", root=root["id"], gates=gates,
                static_qualified=all(gates.values()), body_m=gaps, unshifted_body_m=control,
                reference_m=round(reference, 8), target_m=round(target, 8), first_hits=first,
                critical_hits=middle, route_separation=separation, min_start_m=round(nearest_start, 8),
                min_goal_m=round(nearest_goal, 8), evaluation_metadata=role_match,
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                sampling=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
