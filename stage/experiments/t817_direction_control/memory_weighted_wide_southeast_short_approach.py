"""Qualify one fixed westbound short approach in the archived wide Stage layout."""

import argparse
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_identity import clearance
from memory_weighted_hold_guard import make_guard
from memory_weighted_north_suffix_path_alignment_resource_recovery import supervise_role
from memory_weighted_northwest_lineage_screen import lower_bound
from memory_weighted_northwest_lineage_screen_recovery import scalar_clearance
from memory_weighted_remaining_endpoint_role_audit import eval_registry, match_role
from memory_weighted_south_rect_rear_lineage import route, slab_intersection
from memory_weighted_west_flank_path_separation import distances


DOC = core.DOC/"wide_southeast_short_approach"
RUN = core.BASE_RUN/DOC.name
SUPERVISOR = core.supervisor


def envelope_clearance(lo, hi, shape, audit):
    center = shape["position"][:2]
    widths = shape["size"][:2]
    if shape["kind"] == "box":
        assert shape["quaternion"] == [1., 0., 0., 0.]
        bounds = widths
    else:
        assert shape["kind"] == "cylinder"
        bounds = (0., 0.)
    if audit:
        delta = [max(c-w-high, low-c-w) for c, w, low, high in zip(center, bounds, lo, hi, strict=True)]
        distance = math.hypot(*(max(0., x) for x in delta))
    else:
        delta = np.maximum(np.asarray(center)-bounds-hi, lo-np.asarray(center)-bounds)
        distance = float(np.linalg.norm(np.maximum(delta, 0.)))
    return distance + min(max(delta), 0.) if shape["kind"] == "box" else distance-widths[0]


def circle_hit(origin, direction, shape, audit):
    delta = np.asarray(shape["position"][:2]) - origin
    radius = shape["size"][0]
    forward = float(delta @ direction)
    if audit:
        side = float(delta[0]*direction[1] - delta[1]*direction[0])
        disc = radius**2-side**2
    else:
        disc = radius**2 - float((delta @ delta)-forward**2)
    if disc < 0. or forward < 0.:
        return -1.
    return forward-math.sqrt(disc)


def first_returns(point, obstacles, cylinder, audit):
    origin = np.asarray([point[0]-.48, point[1]])
    nearest = []
    for i, theta in enumerate(np.linspace(-.75*math.pi, .75*math.pi, 48)):
        if abs(theta) > math.pi/4:
            continue
        direction = np.asarray([-math.cos(theta), -math.sin(theta)])
        hits = []
        for name, shape in obstacles.items():
            extent = shape["size"][2] if shape["kind"] == "box" else shape["size"][1]
            if abs(.36-shape["position"][2]) >= extent:
                continue
            if shape["kind"] == "box":
                assert shape["quaternion"] == [1., 0., 0., 0.]
                value = slab_intersection(origin, direction, shape["position"][:2], shape["size"][:2])
            else:
                value = circle_hit(origin, direction, shape, audit)
            if 0. <= value < 6.:
                hits.append((value, name))
        if hits:
            value, name = min(hits)
            if name == cylinder:
                nearest.append(dict(ray=i, bearing_deg=round(math.degrees(theta), 8), distance_m=round(value, 8)))
    return min(nearest, key=lambda row: row["distance_m"], default=None), len(nearest)


def solve(auth, role, isolated):
    started = time.monotonic()
    audit = role == "audit"
    guard = make_guard(min(auth["stop_epoch"], time.time()+auth[f"{role}_limit_s"])-5, audit=True)
    root = core.read(DOC/"ROOT.json")
    start, goal = root["start"], root["goal"]
    assert root["start_yaw_rad"] == math.pi and root["split"] == "training_only"
    x0, x1 = root["critical_x"]
    assert start[1] == goal[1] and start[0] >= x1 > x0 > goal[0]
    assert math.isclose(x0, goal[0]+.2)
    atlas = core.read(core.ROOT/auth["geometry"][role])
    assert atlas["identity"]["scene_sha256"] == auth["narrow_scene_sha256"]
    narrow = atlas["obstacles"]
    assert len(narrow) == 21
    wall = narrow[root["wall"]]
    right = narrow[root["start_obstacle"]]
    assert math.isclose(start[0], right["position"][0]-right["size"][0]-.5, abs_tol=1e-6)
    assert math.isclose(start[1], wall["position"][1]-wall["size"][1]-.55, abs_tol=1e-6)
    assert math.isclose(goal[0], wall["position"][0], abs_tol=1e-6)
    wide = dict(narrow)
    cylinder = root["cylinder"]
    shape = narrow[cylinder]
    assert auth["explicit_shift_m"] == .60
    wide[cylinder] = dict(shape, position=[shape["position"][0]+auth["explicit_shift_m"], *shape["position"][1:]])
    point_gap = scalar_clearance if audit else clearance
    direct = {}
    for name, item in wide.items():
        center_x = item["position"][0]
        nearest_x = max(goal[0], min(center_x, start[0])) if audit else float(np.clip(center_x, goal[0], start[0]))
        direct[name] = round(point_gap((nearest_x, start[1]), {name:item}), 8)
    goal_gap = round(min(point_gap(goal, {name:item}) for name,item in wide.items()), 8)
    envelope = np.asarray([x0-.60, start[1]-.25]), np.asarray([start[0]+.25, start[1]+.25])
    swept = {name:round(envelope_clearance(*envelope, item, audit), 8) for name,item in wide.items()}
    narrow_hit, n_narrow = first_returns((x0,start[1]), narrow, cylinder, audit)
    wide_hit, n_wide = first_returns((x0,start[1]), wide, cylinder, audit)

    jobs = eval_registry(auth)
    eval_match = match_role(root, {"integration_sha256":"pending_zero_step"}, jobs, .65, audit)
    role_rows = core.read(core.ROOT/auth["role_sources"][role])["checked"]
    allowed = {x["root"] for x in role_rows if x["role"]=="clear_in_fixed_scope"}
    samples = np.column_stack((np.linspace(x0,x1,65), np.full(65,start[1])))
    separations, starts, goals = [], [auth["closed_start"]], [auth["closed_goal"]]
    for item in auth["prior_paths"]:
        guard()
        assert item["root"] in allowed or item.get("format") == "t792"
        previous = route(item, audit)
        starts.append(previous[0])
        goals.append(item["identity"]["goal_xy"])
        distance = lower_bound(distances(samples, previous, guard, audit), samples)
        separations.append(dict(root=item["root"], arm=item["weight"], lower_m=distance))
    start_near = round(min(math.dist(start, p) for p in starts), 8)
    goal_near = round(min(math.dist(goal, p) for p in goals), 8)
    assert len(separations) == auth["path_count"]
    gates = dict(reference=min(direct.values()) >= .45, goal=goal_gap >= .50, envelope=min(swept.values()) > 0.,
                 observable=bool(wide_hit and narrow_hit and wide_hit["distance_m"]<=.65 and
                                 narrow_hit["distance_m"]-wide_hit["distance_m"]>=.20),
                 role=not eval_match["exact"] and not eval_match["joint_near"],
                 lineage=min(start_near, goal_near)>=.65,
                 route=min(x["lower_m"] for x in separations)>=.65)
    guard()
    return dict(state="WIDE_SOUTHEAST_SHORT_APPROACH_SCREENED", root=root["id"], gates=gates,
                static_qualified=all(gates.values()), scene_sha256=auth["wide_scene_sha256"],
                reference_clearance_m=direct, goal_clearance_m=goal_gap, envelope_lower_m=swept,
                first_returns=dict(narrow=narrow_hit, wide=wide_hit, narrow_count=n_narrow, wide_count=n_wide),
                min_training_start_gap_m=start_near,min_training_goal_gap_m=goal_near,
                evaluation_metadata=eval_match, separation=separations,
                native=0,native_initializations=0,native_physics_steps=0,model_calls=0,
                sampling_calls=0,optimizer_steps=0,acceptance=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        with patch.object(SUPERVISOR,"run_once",supervise_role):
            SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        progress = core.read(RUN/"PROGRESS.json")
        gate = progress["role_isolation"][role]
        assert progress["supervisor_pid"] == os.getppid()
        assert gate["sampled_seconds"] >= 30 and auth["start_epoch"] <= gate["end_epoch"] < auth["stop_epoch"]
        isolated = gate["sampled_seconds"]
        if any(SUPERVISOR.overlapping_pids().values()):
            isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
        core.write(RUN/f"{role}_result.json",solve(auth,role,isolated))
