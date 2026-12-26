"""Measure separation and static reference-point clearance of two training routes."""

import argparse
from itertools import groupby
import math
from pathlib import Path
import time

import numpy as np

from memory_weighted_center_gap_identity import clearance
import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_west_flank_path_separation import distances


DOC = core.DOC / "south_wall_path_separation"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def route(item, approved):
    path = core.ROOT / item["path"]
    assert core.sha(path.read_bytes()) == item["sha256"]
    with np.load(path, allow_pickle=False) as data:
        assert data["scene"].item() == approved["scene_sha256"]
        assert core.sha(data["initial_native_integration"].tobytes()) == approved["integration_sha256"]
        assert core.sha(data["states"][0].tobytes()) == approved["initial120_sha256"]
        assert data["goal"].tolist() == approved["goal_xy"]
        assert np.all(data["weights"] == item["weight"])
        assert not data["end_flags"][:-1].any() and data["end_flags"][-1].tolist() == [0, 1, 0]
        assert len(data["native_counts"]) == item["decisions"]
        assert int(data["native_counts"].sum()) == item["steps"]
        assert core.same(data["next_poses"][:-1, :3], data["poses"][1:, :3])
        poses = np.vstack([data["poses"][:1, :3], data["next_poses"][:, :3]]).astype(np.float64)
        assert np.isfinite(poses).all()
        first_near = np.flatnonzero(np.linalg.norm(poses[:, :2] - data["goal"], axis=1) <= .65)
        assert len(first_near) and first_near[0] >= 8
        return poses[:first_near[0], :2]


def scalar_clearance(point, obstacles):
    x, y = point
    gaps = [7 - max(abs(x), abs(y))]
    for obstacle in obstacles.values():
        cx, cy = obstacle["position"][:2]
        sx, sy = obstacle["size"][:2]
        if obstacle["kind"] == "cylinder":
            gaps.append(math.hypot(x-cx, y-cy) - sx)
        else:
            assert obstacle["kind"] == "box" and obstacle["quaternion"] == [1., 0., 0., 0.]
            dx, dy = abs(x-cx)-sx, abs(y-cy)-sy
            gaps.append(math.hypot(max(dx, 0.), max(dy, 0.)) + min(max(dx, dy), 0.))
    return min(gaps)


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"], time.time() + limit), audit=True)
    geometry = core.read(core.ROOT / auth["geometry"]["audit" if audit else "main"])
    assert geometry["identity"]["scene_sha256"] == auth["identity"]["scene_sha256"]
    assert len(geometry["obstacles"]) == 21
    assert [row["weight"] for row in auth["records"]] == [0., 1.]
    t501, t786 = (route(item, auth["identity"]) for item in auth["records"])
    assert core.same(t501[0], t786[0])
    rows = []
    for current, other in ((t501, t786), (t786, t501)):
        guard()
        gaps = distances(current, other, guard, audit).round(8)
        run = max((sum(1 for _ in segment) for on, segment in groupby(gaps >= .05) if on), default=0)
        obstacles = geometry["obstacles"]
        static = np.asarray([scalar_clearance(p, obstacles) if audit else
                             min(clearance(p, obstacles), 7 - max(abs(p))) for p in current])
        half_step = .5 * np.linalg.norm(np.diff(current, axis=0), axis=1)
        lower = (np.minimum(static[:-1], static[1:]) - half_step).min()
        rows.append(dict(points=len(current), max_distance_m=float(gaps.max()), longest_run_ge_5cm=run,
                         min_point_clearance_m=round(float(static.min()), 8),
                         min_polyline_clearance_lower_bound_m=round(float(lower), 8)))
    count = min(len(t501), len(t786))
    sync_gap = np.linalg.norm(t501[:count] - t786[:count], axis=1).max()
    guard()
    return dict(state="SOUTH_WALL_STATIC_SEPARATION_MEASURED", rows=rows,
                same_decision_max_m=round(float(sync_gap), 8),
                cleared_reverse_preparation_screen=rows[0]["longest_run_ge_5cm"] >= 8,
                native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolated)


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
