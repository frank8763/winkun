"""Check one archived training family for an actual same-side departure."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_southwest_cylinder_control_window as source
import memory_weighted_vehicle_envelope as execution

core = execution.core
DOC = execution.DOC.with_name("southwest_cylinder_departure")
RUN = execution.RUN.with_name(DOC.name)


def window(start, arm, holds, center, radius, min_gain, minimum_away, audit):
    counts = arm["native_counts"][start:start + holds]
    if start < 0 or len(counts) != holds or not np.all(counts == 100):
        return None

    end = start + holds
    poses = np.vstack([arm["poses"][start:end], arm["next_poses"][end - 1]])
    if audit:
        gaps = [math.dist(point, center) - radius for point in poses[:, :2]]
        length = math.fsum(math.dist(a, b) for a, b in zip(poses[:-1, :2], poses[1:, :2], strict=True))
        projected = (poses[0, 0] + length * math.cos(poses[0, 2]),
                     poses[0, 1] + length * math.sin(poses[0, 2]))
        projected_gap = math.dist(projected, center) - radius
    else:
        gaps = np.linalg.norm(poses[:, :2] - center, axis=1) - radius
        length = float(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum())
        heading = np.array([np.cos(poses[0, 2]), np.sin(poses[0, 2])])
        projected_gap = float(np.linalg.norm(poses[0, :2] + length * heading - center) - radius)

    rows = []
    for i, (first, second) in enumerate(zip(poses[:-1], poses[1:], strict=True)):
        dx, dy = center - first[:2]
        bearing = math.remainder(math.atan2(dy, dx) - first[2], math.tau)
        yaw_change = math.remainder(second[2] - first[2], math.tau)
        drive, steer = arm["actions"][start + i]
        rows.append(dict(
            decision=start + i,
            position_m=first[:2].round(8).tolist(),
            cylinder_bearing_deg=round(math.degrees(bearing), 7),
            radial_gap_m=round(float(gaps[i]), 8),
            actual_drive=float(drive),
            actual_steer=float(steer),
            yaw_change_deg=round(math.degrees(yaw_change), 7),
            command_away=bool(steer * bearing < 0.),
            yaw_change_away=bool(yaw_change * bearing < 0.),
        ))

    gain = float(gaps[-1] - gaps[0])
    straight_gain = float(projected_gap - gaps[0])
    away = sum(row["command_away"] and row["yaw_change_away"] for row in rows)
    west = bool(np.all(poses[:, 0] < center[0]))
    return dict(
        samples=rows, all_reference_points_west=west, both_signals_away_holds=away,
        length_m=round(length, 8), gap_gain_m=round(gain, 8),
        straight_gain_m=round(straight_gain, 8), excess_gain_m=round(gain - straight_gain, 8),
        passes=west and gain >= min_gain and gain - straight_gain >= min_gain and away >= minimum_away,
    )


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = execution.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    atlas = core.read(core.ROOT / auth["geometry"][role])
    assert atlas["identity"]["scene_sha256"] == auth["identity"]["scene_sha256"]
    cylinder = atlas["obstacles"][auth["cylinder"]]
    assert cylinder["kind"] == "cylinder" and cylinder["quaternion"] == [1., 0., 0., 0.]
    center, radius = np.asarray(cylinder["position"][:2]), cylinder["size"][0]
    archived = core.read(core.ROOT / auth["closest_source"][role])
    assert archived["state"] == "SOUTHWEST_CYLINDER_CONTROL_WINDOW_MEASURED"
    assert len(archived["rows"]) == len(auth["sources"]) == 2

    results = []
    for item, original in zip(auth["sources"], archived["rows"], strict=True):
        guard()
        assert original["weight"] == item["weight"] and original["expected_safe_goal_physics"] == item["physics"]
        arm = source.read_arm(item, auth["identity"])
        closest = original["closest"]
        decision = closest["decision"]
        assert closest["physics"] == int(arm["native_counts"][:decision].sum())
        assert closest["command"] == arm["actions"][decision].tolist()
        assert abs(6. * float(arm["states"][decision, closest["ray"]]) - closest["distance_m"]) < 2e-6
        holds = auth["window_holds"]
        args = (arm, holds, center, radius, auth["minimum_clearance_gain_m"], auth["minimum_away_holds"], audit)
        before = window(decision - holds, *args)
        after = window(decision, *args)
        results.append(dict(weight=item["weight"], closest=closest, before=before, after=after,
                            qualifies=bool(after and after["passes"])))

    return dict(state="STAGE_SOUTHWEST_CYLINDER_DEPARTURE_AUDITED", rows=results,
                native_initializations=0, native=0, native_physics_steps=0,
                model_calls=0, sampling=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    role, = sys.argv[1:]
    auth = core.read(DOC / "AUTHORIZATION.json")
    with patch.multiple(execution, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            execution.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
