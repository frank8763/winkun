"""Compare terminal turning-circle geometry in fixed Stage training archives."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_obstacle_visibility_transition as prior

runner, core = prior.runner, prior.core
DOC = core.DOC / "terminal_turn_reserve"
RUN = core.BASE_RUN / DOC.name
BANDS = (1.30, 0.65)
GOAL_RADIUS = 0.20
MARGIN = 0.05


def read_row(arm, index, radius, offset, audit):
    position = arm["poses"][index, :2]
    goal = arm["goal"]
    dx, dy = goal - position
    yaw = float(arm["poses"][index, 2])
    heading = math.remainder(math.atan2(dy, dx) - yaw, math.tau)
    distance = math.hypot(dx, dy)
    if audit:
        x = distance * math.cos(heading)
        y = distance * math.sin(heading)
        turn = math.copysign(radius, y)
        cx = position[0] - offset * math.cos(yaw) - turn * math.sin(yaw)
        cy = position[1] - offset * math.sin(yaw) + turn * math.cos(yaw)
        center_distance = math.hypot(goal[0] - cx, goal[1] - cy)
    else:
        x = dx * math.cos(yaw) + dy * math.sin(yaw)
        y = -dx * math.sin(yaw) + dy * math.cos(yaw)
        center_distance = math.hypot(x + offset, abs(y) - radius)
    state = arm["states"][index]
    assert abs(float(state[48]) * 10 - min(20, distance)) < 2.5e-5
    assert abs(float(state[49]) - math.sin(heading)) < 2e-5
    assert abs(float(state[50]) - math.cos(heading)) < 2e-5
    target_radius = None if abs(y) <= 1e-9 else (x*x + y*y + 2*offset*x) / (2*abs(y))
    return dict(decision=index, time_s=index / 5, distance_m=round(distance, 8),
                bearing_deg=round(math.degrees(heading), 8),
                axis_comparable=bool(x >= 0 and abs(y) < radius),
                signed_margin_m=round(math.hypot(radius, offset) - center_distance - GOAL_RADIUS, 8),
                center_arc_possible=bool(x >= 0 and (target_radius is None or target_radius >= radius)),
                action=[float(value) for value in arm["actions"][index]])


def window(arm, band, radius, offset, audit):
    poses = arm["poses"][:, :2]
    goal = arm["goal"]
    if audit:
        first = next((i for i, (x, y) in enumerate(poses)
                      if math.hypot(goal[0] - x, goal[1] - y) <= band), None)
    else:
        indices = np.flatnonzero(np.linalg.norm(poses - goal, axis=1) <= band)
        first = int(indices[0]) if indices.size else None
    if first is None:
        return dict(state="BAND_NOT_REACHED", rows=[])
    if first == 0:
        return dict(state="STARTED_IN_BAND", rows=[])
    rows = [read_row(arm, i, radius, offset, audit)
            for i in range(first, min(first + 4, len(poses)))]
    return dict(state="COMPLETE" if len(rows) == 4 else "WINDOW_INCOMPLETE", rows=rows)


def supported(pair):
    first, second = pair
    if first["state"] != "COMPLETE" or second["state"] != "COMPLETE":
        return False
    return all(a["axis_comparable"] and b["axis_comparable"]
               and max(a["distance_m"], b["distance_m"]) <= BANDS[1]
               and a["signed_margin_m"] >= MARGIN and b["signed_margin_m"] <= -MARGIN
               and b["center_arc_possible"] for a, b in zip(first["rows"], second["rows"], strict=True))


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    shape = core.read(core.ROOT / auth["shape_results"][role])["shape"]
    radius, offset = shape["commanded_rear_turn_radius_m"], shape["rear_to_target_reference_m"]
    results = []
    for group in auth["groups"]:
        bands = []
        arms = [prior.record(record, shape["scene_sha256"], guard) for record in group["records"]]
        assert core.same(arms[0]["goal"], arms[1]["goal"])
        assert core.same(arms[0]["initial_native_integration"], arms[1]["initial_native_integration"])
        for band in BANDS:
            bands.append(dict(band_m=band, pair=[window(arm, band, radius, offset, audit) for arm in arms]))
        directions = group["outcomes"]
        gate = group["candidate_scope"] and directions == ["arrival", "arrival"] and supported(bands[1]["pair"])
        results.append(dict(root=group["root"], outcomes=directions, bands=bands, supports_selection=gate))
    guard()
    return dict(state="STAGE_TERMINAL_TURN_RESERVE_AUDITED", groups=results, native=0,
                native_initializations=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
