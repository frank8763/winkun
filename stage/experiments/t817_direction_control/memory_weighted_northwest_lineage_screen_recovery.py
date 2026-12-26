"""Compare a locked northwest archive with the north wall crossing."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

from memory_weighted_center_gap_identity import clearance
import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_west_flank_path_separation import distances


DOC = core.DOC / "northwest_lineage_screen_recovery"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def read_route(item):
    path = core.ROOT / item["path"]
    assert core.sha(path.read_bytes()) == item["sha256"]
    ident = item["identity"]
    with np.load(path, allow_pickle=False) as data:
        assert data["scene"].item() == ident["scene_sha256"]
        assert core.sha(data["initial_native_integration"].tobytes()) == ident["integration_sha256"]
        assert core.sha(data["states"][0].tobytes()) == ident["initial120_sha256"]
        assert data["goal"].tolist() == ident["goal_xy"]
        assert np.all(data["weights"] == item["weight"])
        assert core.same(data["actions"], data["blend"][:, item["weight"]])
        assert core.same(data["next_poses"][:-1, :3], data["poses"][1:, :3])
        assert core.same(data["states"][1:, 117:119], data["actions"][:-1])
        assert not data["end_flags"][:-1].any() and data["end_flags"][-1].tolist() == item["flags"]
        assert int(data["native_counts"].sum()) == item["physics"]
        assert data["max_xy"].max() <= 7.
        return np.vstack((data["poses"][0, :2], data["next_poses"][:, :2])).astype(np.float64)


def scalar_clearance(point, obstacles):
    obstacle, = obstacles.values()
    dx, dy = (abs(float(x) - center) for x, center in zip(point, obstacle["position"][:2], strict=True))
    sx, sy = obstacle["size"][:2]
    if obstacle["kind"] == "cylinder":
        return math.hypot(dx, dy) - sx
    assert obstacle["kind"] == "box" and obstacle["quaternion"] == [1., 0., 0., 0.]
    dx, dy = dx - sx, dy - sy
    return math.hypot(max(dx, 0.), max(dy, 0.)) + min(max(dx, dy), 0.)


def lower_bound(samples, points):
    half_step = .5 * np.linalg.norm(np.diff(points, axis=0), axis=1)
    return round(float((np.minimum(samples[:-1], samples[1:]) - half_step).min()), 8)


def crossings(points, wall_x):
    values = []
    for p, q in zip(points[:-1], points[1:], strict=True):
        if p[0] >= wall_x > q[0]:
            fraction = (wall_x - p[0]) / (q[0] - p[0])
            values.append(round(float(p[1] + fraction * (q[1] - p[1])), 8))
    return values


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"], time.time() + limit), audit=True)
    geometry = core.read(core.ROOT / auth["geometry"]["audit" if audit else "main"])
    sources = auth["records"]
    assert all(row["identity"]["scene_sha256"] == geometry["identity"]["scene_sha256"] for row in sources)
    assert sources[0]["identity"]["integration_sha256"] != sources[1]["identity"]["integration_sha256"]
    assert sources[0]["identity"]["goal_xy"] != sources[1]["identity"]["goal_xy"]
    assert sources[1]["identity"] == sources[2]["identity"]
    northwest, north_t501, north_t786 = (read_route(row) for row in sources)
    wall_name = auth["wall"]
    obstacles = geometry["obstacles"]
    wall = obstacles[wall_name]
    assert wall["kind"] == "box" and wall["quaternion"] == [1., 0., 0., 0.]
    axis, north_tip = wall["position"][0], wall["position"][1] + wall["size"][1]
    distance_to_shape = scalar_clearance if audit else clearance
    wall_samples = np.asarray([distance_to_shape(p, {wall_name: wall}) for p in northwest])
    wall_clearance = lower_bound(wall_samples, northwest)
    start, end = auth["start_decision"], len(north_t786)
    assert start == 60 and start < end <= len(north_t501)
    difference = np.linalg.norm(north_t501[:end] - north_t786, axis=1)
    assert int(np.flatnonzero(difference > .05)[0]) == start
    witness = crossings(north_t501[start:end], axis)
    separation = []
    for route in (north_t501, north_t786):
        guard()
        samples = distances(route[start:end], northwest, guard, audit)
        separation.append(lower_bound(samples, route[start:end]))
    terminals = sorted((round(distance_to_shape(north_t786[-1], {k: v}), 8), k)
                       for k, v in obstacles.items())
    west_only = bool((northwest[:, 0] < axis).all())
    guard()
    return dict(state="NORTHWEST_LINEAGE_SCREEN_MEASURED", northwest_max_x_m=round(float(northwest[:, 0].max()), 8),
                wall_north_tip_m=north_tip, north_t501_crossing_y_m=witness,
                northwest_west_only=west_only, wall_clearance_lower_m=wall_clearance,
                north_window_clearance_lower_m=separation, terminal_reference_candidates=terminals[:3],
                cleared=west_only and any(y > north_tip for y in witness) and min(wall_clearance, *separation) >= .65,
                native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", solve(auth, args.audit))
