"""Measure actual same-side motion on the two archived southwest endpoint drives."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco
import numpy as np

import memory_weighted_north_suffix_ray_transition as rays
import memory_weighted_vehicle_envelope as runner

core = runner.core
DOC = runner.DOC.with_name("southwest_rect8_arc_readback")
RUN = runner.RUN.with_name(DOC.name)


def crossings(points, clock, stations, audit):
    result = []
    for station in stations:
        candidates = np.flatnonzero((points[:-1, 0] <= station) & (station < points[1:, 0]))
        if not len(candidates):
            result.append(None)
            continue
        i = int(candidates[0])
        first, second = points[i:i + 2]
        fraction = (station - first[0]) / (second[0] - first[0])
        if audit:
            y = math.fsum((first[1] * (1 - fraction), second[1] * fraction))
            step = math.fsum((clock[i] * (1 - fraction), clock[i + 1] * fraction))
        else:
            y = np.interp(station, points[i:i + 2, 0], points[i:i + 2, 1])
            step = np.interp(station, points[i:i + 2, 0], clock[i:i + 2])
        result.append(dict(x_m=round(float(station), 8), y_m=round(float(y), 8),
                           time_s=round(float(step) * .002, 8)))
    return result


def measure(item, root, identity, obstacles, stations, guard, audit):
    path = core.ROOT / item["path"]
    with np.load(path, allow_pickle=False) as f:
        a = {key: f[key] for key in ("scene", "goal", "initial_native_integration", "poses", "next_poses",
                                    "states", "weights", "actions", "blend", "native_counts", "end_flags")}
    assert a["scene"].item() == identity["scene_sha256"] and a["goal"].tolist() == root["goal"]
    assert core.sha(a["initial_native_integration"].tobytes()) == identity["integration_sha256"]
    assert core.sha(a["states"][0].tobytes()) == identity["initial120_sha256"]
    assert core.same(a["poses"][1:], a["next_poses"][:-1])
    assert core.same(a["actions"], a["blend"][:, item["weight"]]) and np.all(a["weights"] == item["weight"])
    assert not a["end_flags"][:-1].any() and a["end_flags"][-1].tolist() == [0, 1, 0]
    assert np.all(a["native_counts"][:-1] == 100) and int(a["native_counts"].sum()) == item["physics"]

    wall = obstacles[root["obstacle"]]
    center, size = np.asarray(wall["position"][:2]), np.asarray(wall["size"][:2])
    lo, hi = center - size, center + size
    rows, missing = [], 0
    for i, (pose, action, blend, future) in enumerate(zip(a["poses"], a["actions"], a["blend"], a["next_poses"], strict=True)):
        guard()
        readback = [rays.ray_row(a, i, j, obstacles, audit, mujoco) for j in range(48)]
        missing += sum(row["verified_surface"] is None for row in readback)
        matching = [row for row in readback if row["verified_surface"] == root["obstacle"]
                    and row["relative_bearing_deg"] <= -45.]
        if audit:
            nearest = np.array([max(low, min(high, value)) for low, high, value in zip(lo, hi, pose[:2], strict=True)])
        else:
            nearest = np.clip(pose[:2], lo, hi)
        relative = math.remainder(math.atan2(*(nearest - pose[:2])[::-1]) - pose[2], math.tau)
        yaw_delta = math.remainder(float(future[2] - pose[2]), math.tau)
        options = blend[:, 1] * relative
        hit = min(matching, key=lambda row: (row["measured_m"], row["ray"]), default=None)
        rows.append(dict(
            decision=i, time_s=round(i * .2, 6), critical=bool(stations[0] <= pose[0] <= stations[-1]),
            pose_m_rad=pose.round(9).tolist(), steer=float(action[1]), span=round(float(np.ptp(blend[:, 1])), 9),
            yaw_delta_deg=round(math.degrees(yaw_delta), 8), away_steer=bool(float(action[1]) * relative < 0.),
            away_yaw=bool(yaw_delta * relative < 0.), both_away=bool(np.all(options < 0.)),
            selectable_direction=bool(np.min(options) < 0. < np.max(options)),
            rectangle_hit=None if hit is None else dict(ray=hit["ray"], range_m=hit["measured_m"]),
        ))
    path = np.vstack((a["poses"][:, :2], a["next_poses"][-1, :2]))
    clock = np.r_[0, np.cumsum(a["native_counts"])]
    marks = crossings(path, clock, stations, audit)
    dx, dy = np.asarray(root["goal"]) - root["start"]
    radius = (dx ** 2 + dy ** 2) / (2 * dy)
    for mark in marks:
        if mark is not None:
            x_offset = mark["x_m"] - root["start"][0]
            reference = root["start"][1] + radius - math.sqrt(radius ** 2 - x_offset ** 2)
            mark["nominal_y_m"] = round(reference, 8)
            mark["y_above_nominal_m"] = round(mark["y_m"] - reference, 8)
    critical = [row for row in rows if row["critical"]]
    return a["poses"][:, :2], dict(
        weight=item["weight"], decisions=len(rows), attribution_missing=missing,
        all_confirmed_rectangle=sum(row["rectangle_hit"] is not None for row in rows),
        critical_decisions=len(critical),
        critical_confirmed_rectangle=sum(row["rectangle_hit"] is not None for row in critical),
        critical_both_away=sum(row["both_away"] for row in critical),
        critical_away_steer_and_yaw=sum(row["away_steer"] and row["away_yaw"] for row in critical),
        selectable_direction_decisions=sum(row["selectable_direction"] for row in rows),
        first_away_steer_decision=next((row["decision"] for row in rows if row["away_steer"]), None),
        first_away_yaw_decision=next((row["decision"] for row in rows if row["away_yaw"]), None),
        max_nominal_offset_m=max((abs(mark["y_above_nominal_m"]) for mark in marks if mark is not None), default=None),
        measured_departure_m=round(marks[-1]["y_m"] - marks[0]["y_m"], 8) if marks[0] and marks[-1] else None,
        station_marks=marks, rows=rows,
    )


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    def read(key):
        return core.read(core.ROOT / auth[key][role])

    root = core.read(core.ROOT / auth["root_file"])
    identity = read("zero")["reset"]
    atlas, endpoint = read("atlas"), read("endpoint")
    assert len(atlas["obstacles"]) == 21 and root["id"] == endpoint["outcomes"]["root"]
    assert atlas["identity"]["scene_sha256"] == identity["scene_sha256"]
    sources = auth["records"]
    assert [item["weight"] for item in sources] == [0, 1]
    for item, row in zip(sources, endpoint["outcomes"]["endpoints"], strict=True):
        assert row["safe"] and row["physics"] == item["physics"] and row["file_sha256"] == item["sha256"]
    stations = np.linspace(*root["critical_x_m"], 65)
    (left_track, left), (right_track, right) = [
        measure(item, root, identity, atlas["obstacles"], stations, guard, audit) for item in sources]
    common = min(len(left_track), len(right_track))
    if audit:
        time_gap = max(math.dist(a, b) for a, b in zip(left_track[:common], right_track[:common], strict=True))
    else:
        time_gap = float(np.linalg.norm(left_track[:common] - right_track[:common], axis=1).max())
    offsets = [abs(a["y_m"] - b["y_m"]) for a, b in zip(left["station_marks"], right["station_marks"], strict=True)
               if a is not None and b is not None]
    guard()
    return dict(state="STAGE_SOUTHWEST_RECT8_ARC_READBACK_AUDITED", root=root["id"], arms=[left, right],
                common_stations=len(offsets), max_same_x_gap_m=round(max(offsets), 8) if offsets else None,
                max_same_decision_xy_gap_m=round(time_gap, 8), native_initializations=0, native=0,
                native_physics_steps=0, model_calls=0, sampling=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
