"""Screen a fixed Stage training reset with a conservative turning-arc witness."""

from itertools import product
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_per_geometry_all_angle_clearance as occupied
from memory_weighted_northwest_rect4_north_face_departure import side_return
from memory_weighted_remaining_endpoint_role_audit import eval_registry, match_role
from memory_weighted_south_rect_rear_lineage import route
from memory_weighted_west_flank_path_separation import distances

runner = occupied.runner
core = occupied.core
DOC = runner.DOC.with_name("southwest_rect8_north_arc")
RUN = runner.RUN.with_name(DOC.name)


def arc_points(start, radius, angles, audit):
    if audit:
        return np.asarray([(start[0] + radius * math.sin(a), start[1] + radius * (1. - math.cos(a)))
                           for a in angles])
    return start + radius * np.column_stack((np.sin(angles), 1. - np.cos(angles)))


def clearance_by_shape(points, angles, obstacle, bounds, geometry, joints, radius, guard, audit):
    result = {}
    step = float(angles[1] - angles[0])
    for row in bounds:
        guard()
        if row["mode"] == "serial_hinges":
            local_center, footprint_radius = occupied.disk_from_chain(geometry[row["id"]], joints, audit)
            certified_lo = np.array(row["lower_m"])
            certified_hi = np.array(row["upper_m"])
            assert np.all(certified_lo <= local_center - footprint_radius + 1e-12)
            assert np.all(certified_hi >= local_center + footprint_radius - 1e-12)
            reach = math.hypot(*local_center) + footprint_radius
        else:
            lo, hi = row["lower_m"], row["upper_m"]
            corners = tuple(product((lo[0], hi[0]), (lo[1], hi[1])))
            reach = max(math.hypot(*corner) for corner in corners)
            footprint_radius = None
        gaps = []
        for point, yaw in zip(points, angles, strict=True):
            cos, sin = math.cos(yaw), math.sin(yaw)
            rotation = np.array([[cos, -sin], [sin, cos]])
            if footprint_radius is not None:
                center = rotation @ local_center
                gaps.append(occupied.component_gap(point[None], obstacle, center, footprint_radius, None, None, audit)[0])
            else:
                if audit:
                    moved = np.array([(cos*x - sin*y, sin*x + cos*y) for x, y in corners])
                else:
                    moved = np.asarray(corners) @ rotation.T
                corner_lo, corner_hi = moved.min(axis=0), moved.max(axis=0)
                gaps.append(occupied.component_gap(point[None], obstacle, None, None, corner_lo, corner_hi, audit)[0])
        pad = .5 * step * (radius + math.sqrt(2.) * reach) + .01
        result[row["id"]] = round(float(min(gaps) - pad), 8)
    return result


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"

    def read(key):
        return core.read(core.ROOT / auth[key][role])

    topology, envelope, atlas = (read(key) for key in ("topology", "envelope", "geometry"))
    assert topology["identity"] == envelope["identity"] == atlas["identity"]
    root = core.read(DOC / "ROOT.json")
    assert root["split"] == "training_only" and root["start_yaw_rad"] == 0.
    start, goal = (np.asarray(root[k]) for k in ("start", "goal"))
    dx, dy = goal - start
    yaw_max = 2 * math.atan2(dy, dx)
    radius = float((dx * dx + dy * dy) / (2 * dy))
    assert 0. < yaw_max < math.pi / 2
    angles = np.linspace(0., yaw_max, 65)
    points = arc_points(start, radius, angles, audit)
    np.testing.assert_allclose(points[-1], goal, rtol=0., atol=1e-10)
    shapes = {key: {key: value} for key, value in atlas["obstacles"].items()}
    assert len(shapes) == 21
    shapes["arena_boundary"] = None
    geometry = {g["id"]: g for g in topology["geometries"]}
    joints = {j["id"]: j for j in topology["joints"]}
    assert len(geometry) == len(envelope["rows"]) == 26
    whole = [dict(id=-1, mode="fixed", **{key: envelope["bounds"]["all_geometries"][key]
                                          for key in ("lower_m", "upper_m")})]
    clearance, whole_clearance = {}, {}
    for key, shape in shapes.items():
        result = clearance_by_shape(points, angles, shape, envelope["rows"], geometry, joints, radius, guard, audit)
        geom_id = min(result, key=lambda i: (result[i], i))
        clearance[key] = dict(id=geom_id, lower_m=result[geom_id])
        whole_clearance[key] = clearance_by_shape(points, angles, shape, whole, geometry, joints, radius, guard, audit)[-1]

    point_fn = occupied.scalar_clearance if audit else occupied.clearance
    target_gap = min(point_fn(goal, shape) for shape in shapes.values() if shape is not None)
    reference_gap = min(point_fn(p, shape) for p in points for shape in shapes.values() if shape is not None)
    reference_gap -= radius * yaw_max / 128
    x_low, x_high = root["critical_x_m"]
    wall = atlas["obstacles"][root["obstacle"]]
    assert wall["kind"] == "box" and wall["position"][0] - wall["size"][0] <= x_low < x_high <= wall["position"][0] + wall["size"][0]
    a0, a1 = (math.asin((x - start[0]) / radius) for x in (x_low, x_high))
    critical_angles = np.linspace(a0, a1, 65)
    critical = arc_points(start, radius, critical_angles, audit)
    assert 0. < a0 < a1 < yaw_max and critical[0, 1] > wall["position"][1] + wall["size"][1]
    arc_pad = radius * (a1 - a0) / 128
    departure = round(float(critical[-1, 1] - critical[0, 1]), 8)
    initial_return = side_return(start, 0., atlas["obstacles"], root["obstacle"], audit)
    returns = [side_return(critical[i], critical_angles[i], atlas["obstacles"], root["obstacle"], audit)
               for i in (0, 16, 32, 48, 64)]

    role_ids = {x["root"] for x in read("role_source")["checked"] if x["role"] == "clear_in_fixed_scope"}
    role_ids |= {"train_wide_southeast_rect9_westbound", "train_north_inner_southbound"}
    starts, goals, separations = list(auth["known_starts"]), list(auth["known_goals"]), []
    for item in auth["prior_paths"]:
        guard()
        assert item["root"] in role_ids or item.get("format") == "t792"
        track = route(item, audit)
        starts.append(track[0])
        goals.append(item["identity"]["goal_xy"])
        distance = float(distances(critical, track, guard, audit).min())
        separations.append(dict(root=item["root"], weight=item["weight"],
                                lower_m=round(distance - arc_pad, 8), smallest_sample_m=round(distance, 8)))
    nearest_start = min(math.dist(start, x) for x in starts)
    nearest_goal = min(math.dist(goal, x) for x in goals)
    registry = match_role(root, {"integration_sha256": "pending"}, eval_registry(auth), .65, audit)

    def visible(hit):
        return bool(hit and .80 <= hit["distance_m"] <= 1.80)

    gates = dict(clearance=min(x["lower_m"] for x in clearance.values()) > 0.,
                 reference=reference_gap >= .30, goal=target_gap >= .50,
                 departure=departure >= .05, visibility=visible(initial_return) and any(map(visible, returns)),
                 lineage=min(nearest_start, nearest_goal) >= .65,
                 route=min(x["lower_m"] for x in separations) >= .65,
                 role=not registry["exact"] and not registry["joint_near"])
    guard()
    return dict(state="STAGE_SOUTHWEST_RECT8_NORTH_ARC_STATIC_AUDITED", root=root["id"],
                static_qualified=all(gates.values()), gates=gates, radius_m=round(radius, 8),
                terminal_yaw_deg=round(math.degrees(yaw_max), 7),
                clearance_m=clearance, whole_rectangle_m=whole_clearance,
                reference_gap_m=round(reference_gap, 8), goal_gap_m=round(target_gap, 8),
                side_departure_m=departure, initial_right_return=initial_return, nominal_right_returns=returns,
                route_separations=separations, min_start_m=round(nearest_start, 8), min_goal_m=round(nearest_goal, 8),
                evaluation_metadata=registry, native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, sampling=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
