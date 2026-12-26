"""Independently check the archived north-wall crossing and northwest goal approach."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_vehicle_envelope as runner


core = runner.core
DOC = runner.DOC.with_name("reverse_source_geometry_readback")
RUN = runner.RUN.with_name(DOC.name)


def wall_crossing(steps, points, wall, audit):
    axis = wall["position"][0]
    north_end = wall["position"][1] + wall["size"][1]
    if audit:
        index = next(i for i, (left, right) in enumerate(zip(points, points[1:]))
                     if left[0] > axis >= right[0])
        axis_fraction = (axis - points[index + 1, 0]) / (points[index, 0] - points[index + 1, 0])
        y = math.fsum((axis_fraction * points[index, 1], (1 - axis_fraction) * points[index + 1, 1]))
    else:
        index = int(np.flatnonzero((points[:-1, 0] > axis) & (points[1:, 0] <= axis))[0])
        left, right = points[index:index + 2]
        y = left[1] + (right[1] - left[1]) * (axis - left[0]) / (right[0] - left[0])
    return dict(step_interval=steps[index:index + 2].tolist(), y_m=round(float(y), 8),
                center_reference_north_of_wall_m=round(float(y - north_end), 8))


def goal_approach(telemetry, goal, audit):
    if audit:
        minimum_squared = math.inf
        near_step = None
        for step, _, x, y, *_ in telemetry:
            distance_sq = (x - goal[0])**2 + (y - goal[1])**2
            if distance_sq < minimum_squared:
                minimum_squared, nearest = distance_sq, int(step)
            if near_step is None and distance_sq <= .65**2:
                near_step = int(step)
        distance = math.sqrt(minimum_squared)
        final = math.dist(telemetry[-1, 2:4], goal)
    else:
        distances = np.hypot(*(telemetry[:, 2:4] - goal).T)
        best = np.argmin(distances)
        nearest, distance, final = int(telemetry[best, 0]), distances[best], distances[-1]
        inside = np.flatnonzero(distances <= .65)
        near_step = int(telemetry[inside[0], 0]) if inside.size else None
    return dict(nearest_physics_step=nearest, dist_m=round(float(distance), 8),
                final_dist_m=round(float(final), 8), first_within_065m_step=near_step)


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    worker = RUN / role
    worker.mkdir()
    os.chdir(worker)
    audit = role == "audit"
    atlas = core.read(core.ROOT / auth["geometry"][role])
    wall = atlas["obstacles"]["real_rect_obs_0"]
    assert wall["kind"] == "box" and wall["quaternion"] == [1., 0., 0., 0.]
    northwest = core.read(core.ROOT / auth["northwest_root"])
    north, northwest_results, histories = {}, {}, []
    for branch, source in auth["north"].items():
        guard()
        with np.load(core.ROOT / source["path"], allow_pickle=False) as data:
            assert data["scene"].item() == atlas["identity"]["scene_sha256"]
            assert data["end_flags"][-1].tolist() == source["flags"] and not data["end_flags"][:-1].any()
            steps = np.r_[0, np.cumsum(data["native_counts"])]
            assert steps[-1] == source["physics"]
            points = np.vstack((data["poses"][0, :2], data["next_poses"][:, :2]))
            assert np.array_equal(points[:-1], data["poses"][:, :2])
            north[branch] = wall_crossing(steps, points, wall, audit)
            histories.append((steps[:-1], points[:-1]))
    for branch, path in auth["northwest_telemetry"].items():
        guard()
        rows = np.fromfile(core.ROOT / path, dtype="<f8").reshape(-1, 20)
        assert len(rows) == northwest["cap"] == 34697 and np.isfinite(rows).all()
        assert np.array_equal(rows[:, 0], np.arange(1, len(rows) + 1))
        assert not rows[:-1, 16:].any() and rows[-1, 16:].tolist() == [0., 0., 1., 0.]
        northwest_results[branch] = goal_approach(rows, np.array(northwest["goal"]), audit)
    (steps_a, points_a), (steps_b, points_b) = histories
    shared = min(len(steps_a), len(steps_b))
    assert np.array_equal(steps_a[:shared], steps_b[:shared])
    distances = ([math.dist(a, b) for a, b in zip(points_a[:shared], points_b[:shared], strict=True)]
                 if audit else np.hypot(*(points_a[:shared] - points_b[:shared]).T))
    peak = int(np.argmax(distances))
    guard()
    return dict(state="STAGE_REVERSE_SOURCE_GEOMETRY_READBACK", north_wall_crossings=north,
                shared_decisions=shared, peak_same_clock_step=int(steps_a[peak]),
                peak_same_clock_dist_m=round(float(distances[peak]), 8), northwest_goal_approach=northwest_results,
                wall_crossing_advantage_t786_m=round(north["T786"]["y_m"] - north["T501"]["y_m"], 8),
                northwest_goal_advantage_t786_m=round(northwest_results["T501"]["dist_m"] -
                                                     northwest_results["T786"]["dist_m"], 8),
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    role, = sys.argv[1:]
    authorization = core.read(DOC / "AUTHORIZATION.json")
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(authorization)
        else:
            assert role in authorization["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(authorization, role))
