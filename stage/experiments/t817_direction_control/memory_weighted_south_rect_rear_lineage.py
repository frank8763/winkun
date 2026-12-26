"""Screen one training-only rear-corner passage against pinned Stage routes."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

from memory_weighted_center_gap_collision_trace import RAYS
from memory_weighted_center_gap_identity import clearance
import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_northwest_lineage_screen import lower_bound, read_route
from memory_weighted_northwest_lineage_screen_recovery import scalar_clearance
from memory_weighted_t792_archive_qualification import identity as t792_identity
from memory_weighted_t792_single_hold_prefix import record, terminal
from memory_weighted_west_flank_path_separation import distances


DOC = core.DOC / "south_rect_rear_lineage"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def route(item, audit):
    if item.get("format") != "t792":
        return read_route(item)
    path = core.ROOT / item["path"]
    assert core.sha(path.read_bytes()) == item["sha256"]
    arm = record(item["path"])
    assert t792_identity(arm) == item["identity"]
    assert terminal(arm, int(arm["step_cap"]), audit) == item["result"]
    assert core.same(arm["poses"][1:], arm["next_poses"][:-1])
    return np.vstack((arm["poses"][0, :2], arm["next_poses"][:, :2]))


def slab_intersection(origin, direction, center, size):
    entry, exit_ = 0., math.inf
    for o, d, c, width in zip(origin[:2], direction[:2], center[:2], size[:2], strict=True):
        if abs(d) < 1e-12:
            if abs(o-c) > width:
                return -1.
            continue
        left, right = sorted(((c-width-o)/d, (c+width-o)/d))
        entry, exit_ = max(entry, left), min(exit_, right)
    return float(entry) if entry <= exit_ else -1.


def sight(point, obstacle, audit):
    import mujoco

    origin = np.asarray([point[0]+.48, point[1], .36])
    center = np.asarray(obstacle["position"])
    size = np.asarray(obstacle["size"])
    assert obstacle["quaternion"] == [1., 0., 0., 0.] and abs(origin[2]-center[2]) < size[2]
    closest = np.clip(origin[:2], center[:2]-size[:2], center[:2]+size[:2])
    dx, dy = closest-origin[:2]
    hits = []
    for ray, theta in enumerate(RAYS):
        vector = np.asarray([math.cos(theta), math.sin(theta), 0.])
        if audit:
            distance = slab_intersection(origin, vector, center, size)
        else:
            distance = mujoco.mju_rayGeom(center, np.eye(3).ravel(), size, origin,
                                         vector, mujoco.mjtGeom.mjGEOM_BOX)
        if 0. <= distance < 6.:
            hits.append(dict(ray=ray, bearing_deg=round(math.degrees(theta), 6), distance_m=round(distance, 8)))
    return dict(nearest_point_bearing_deg=round(math.degrees(math.atan2(dy, dx)), 8),
                nearest_point_distance_m=round(math.hypot(dx, dy), 8), nominal_hit_count=len(hits),
                nearest_nominal_hit=min(hits, key=lambda hit: (hit["distance_m"], hit["ray"])) if hits else None)


def verify(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    deadline = min(auth["stop_epoch"], time.time()+auth[f"{role}_limit_s"])
    guard = make_guard(deadline-5, audit=True)
    root = core.read(DOC / "ROOT.json")
    start, goal = root["start"], root["goal"]
    left, right = root["critical_x"]
    assert root["split"] == "training_only" and root["start_yaw_rad"] == 0.
    assert start[1] == goal[1] and start[0] < left < right and math.isclose(right, goal[0]-.2, abs_tol=1e-12)
    geometry = core.read(core.ROOT / auth["geometry"][role])
    assert geometry["identity"]["scene_sha256"] == auth["scene_sha256"]
    obstacles = geometry["obstacles"]
    assert len(obstacles) == 21 and obstacles[root["obstacle"]]["kind"] == "box"

    samples = np.column_stack((np.linspace(left, right, 65), np.full(65, start[1])))
    separations = []
    excluded_starts, excluded_goals = list(auth["excluded_starts"]), list(auth["excluded_goals"])
    for item in auth["prior_paths"]:
        guard()
        expected_scene = auth["archive_scene_overrides"].get(item["root"], auth["scene_sha256"])
        assert item["identity"]["scene_sha256"] == expected_scene
        previous = route(item, audit)
        excluded_starts.append(previous[0])
        excluded_goals.append(item["identity"]["goal_xy"])
        lower = lower_bound(distances(samples, previous, guard, audit), samples)
        separations.append(dict(root=item["root"], arm=item["weight"], scene_sha256=expected_scene, lower_m=lower))
    lineage = {key: round(min(math.dist(root[key], value) for value in values), 8)
               for key, values in (("start", excluded_starts), ("goal", excluded_goals))}

    shape_gap = scalar_clearance if audit else clearance
    gaps = {}
    for name, obstacle in obstacles.items():
        # Along a horizontal line, both shape distances are minimized at the
        # obstacle center's x coordinate clamped to the reference segment.
        nearest_x = min(goal[0], max(start[0], obstacle["position"][0]))
        gaps[name] = round(shape_gap((nearest_x, start[1]), {name: obstacle}), 8)
    nearest = min(gaps, key=gaps.get)
    goal_gap = round(min(shape_gap(goal, {name: obstacle}) for name, obstacle in obstacles.items()), 8)
    first = sight(start, obstacles[root["obstacle"]], audit)
    terminal_sight = sight((right, start[1]), obstacles[root["obstacle"]], audit)
    threshold = auth["thresholds"]
    gates = dict(lineage=min(lineage.values()) >= threshold["lineage_m"],
                 route=min(row["lower_m"] for row in separations) >= threshold["route_m"],
                 reference_clearance=gaps[nearest] >= threshold["reference_m"],
                 goal_clearance=goal_gap >= threshold["goal_m"],
                 side_initial=(threshold["initial_bearing_deg"][0] <= first["nearest_point_bearing_deg"] <=
                               threshold["initial_bearing_deg"][1] and first["nearest_nominal_hit"] is not None and
                               first["nearest_nominal_hit"]["distance_m"] < threshold["initial_return_m"]),
                 rear_at_entry=terminal_sight["nearest_point_bearing_deg"] > threshold["entry_bearing_deg"])
    guard()
    return dict(state="SOUTH_RECT_REAR_LINEAGE_MEASURED", root=root["id"], separation=separations,
                same_kind_lineage_min_m=lineage, nearest_obstacle=nearest, reference_gap_m=gaps[nearest],
                goal_gap_m=goal_gap, initial_sight=first, goal_entry_sight=terminal_sight,
                gates=gates, static_qualified=all(gates.values()), native_initializations=0, native=0,
                native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", verify(auth, args.audit))
