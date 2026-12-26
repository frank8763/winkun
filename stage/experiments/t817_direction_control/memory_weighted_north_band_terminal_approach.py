"""Compare late goal approaches on four complete Stage training archives."""

import bisect
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_vehicle_envelope as runner

core = runner.core
DOC = runner.DOC.with_name("north_band_terminal_approach")
RUN = runner.RUN.with_name(DOC.name)
DISTANCE_BANDS = (1.30, .65)
FOLLOW_PHYSICS_STEPS = 500


def vector_angle(row, goal):
    _, _, x, y, _, qw, qx, qy, qz = row[:9]
    yaw = math.atan2(2.*(qw*qz + qx*qy), 1. - 2.*(qy*qy + qz*qz))
    dx, dy = goal - [x, y]
    return math.remainder(math.atan2(dy, dx) - yaw, math.tau)


def scalar_angle(row, goal):
    _, _, x, y, _, qw, qx, qy, qz = row[:9]
    # First column of the unit-quaternion rotation is the forward body axis.
    forward_x = qw*qw + qx*qx - qy*qy - qz*qz
    forward_y = 2.*(qx*qy + qw*qz)
    dx, dy = goal[0] - x, goal[1] - y
    return math.atan2(forward_x*dy - forward_y*dx, forward_x*dx + forward_y*dy)


def sample_bands(rows, actions, starts, goal, audit):
    if audit:
        distance = [math.sqrt((goal[0]-x)**2 + (goal[1]-y)**2) for x, y in rows[:, 2:4]]
        closest = min(range(len(distance)), key=distance.__getitem__)
        command_steps = starts.tolist()
    else:
        distance = np.linalg.norm(rows[:, 2:4] - goal, axis=1)
        closest = int(np.argmin(distance))
    bands = {}
    for band in DISTANCE_BANDS:
        if audit:
            point = next((i for i, value in enumerate(distance) if value <= band), None)
        else:
            crossings = np.flatnonzero(distance <= band)
            point = int(crossings[0]) if len(crossings) else None
        if point is None:
            bands[str(band)] = None
            continue
        step = int(rows[point, 0])
        last = min(point + FOLLOW_PHYSICS_STEPS, len(rows) - 1)
        if audit:
            hold = bisect.bisect_left(command_steps, step) - 1
            heading = scalar_angle(rows[point], goal)
        else:
            hold = int(np.searchsorted(starts, step, side="left")) - 1
            heading = vector_angle(rows[point], goal)
        assert 0 <= hold < len(actions) and 1 <= step - int(starts[hold]) <= 100
        bands[str(band)] = dict(first_step=step, distance_m=round(float(distance[point]), 8),
                               target_heading_deg=round(math.degrees(heading), 8),
                               command_issue_step=int(starts[hold]), action=actions[hold].tolist(),
                               follow_steps=last-point, follow_stopped_at_terminal=last == len(rows)-1,
                               follow_min_m=round(float(min(distance[point:last+1])), 8),
                               follow_final_m=round(float(distance[last]), 8))
    return dict(bands=bands, nearest_step=int(rows[closest, 0]), nearest_m=round(float(distance[closest]), 8),
                final_m=round(float(distance[-1]), 8))


def inspect(source, guard, audit):
    guard()
    root = core.read(core.ROOT / source["root"])
    account = core.read(core.ROOT / source["account"])
    expected = source["physics"]
    assert root["id"] == source["id"] and root["split"] == "training_only"
    assert expected <= root["cap"] and account["physics"] == expected
    if source["outcome"] == "timeout":
        assert expected == root["cap"]
    event = account["last_step"]
    assert not event["domain"] and not event["boundary_sides"] and not event["contact_disagrees"]
    assert not event["raw_collision"]
    assert event["raw_arrival"] == (source["outcome"] == "arrival")
    assert event["raw_timeout"] == (source["outcome"] == "timeout")
    rows = np.fromfile(core.ROOT / source["telemetry"], dtype="<f8").reshape(-1, 20)
    assert len(rows) == expected and np.isfinite(rows).all()
    assert np.array_equal(rows[:, 0], np.arange(1, expected+1))
    np.testing.assert_allclose(rows[:, 1], rows[:, 0]*.002, rtol=0., atol=1e-8)
    np.testing.assert_allclose(np.linalg.norm(rows[:, 5:9], axis=1), 1., rtol=0., atol=1e-8)
    assert not rows[:-1, 16:].any()
    assert rows[-1, 16:].tolist() == [0., float(event["raw_arrival"]), float(event["raw_timeout"]), 0.]
    with np.load(core.ROOT / source["commands"], allow_pickle=False) as file:
        actions, starts = file["commands"], file["start_steps"]
        count = len(actions)
        assert count == account["completed_holds"] == account["attempted_holds"]
        assert actions.shape == (count, 2) and np.isfinite(actions).all()
        assert np.array_equal(starts, np.arange(count)*100) and 1 <= expected - starts[-1] <= 100
        result = sample_bands(rows, actions, starts, np.array(root["goal"]), audit)
    guard()
    return dict(root=root["id"], branch=source["branch"], outcome=source["outcome"],
                physics=expected, **result)


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    outcomes = [inspect(source, guard, role == "audit") for source in auth["sources"]]
    assert [row["outcome"] for row in outcomes] == ["arrival", "arrival", "timeout", "timeout"]
    primary = [row["bands"]["0.65"] for row in outcomes]
    heading_gap = None
    if all(band is not None for band in primary):
        bearings = [abs(band["target_heading_deg"]) for band in primary]
        heading_gap = round(min(bearings[2:]) - max(bearings[:2]), 8)
    departures = [round(row["final_m"] - row["nearest_m"], 8) for row in outcomes[2:]]
    advance = heading_gap is not None and heading_gap >= 15. and min(departures) >= .25
    guard()
    return dict(state="STAGE_NORTH_BAND_TERMINAL_APPROACH_AUDITED", outcomes=outcomes,
                timeout_minus_arrival_heading_gap_deg=heading_gap, timeout_departures_m=departures,
                terminal_heading_screen=advance, band_missing=sum(band is None for row in outcomes
                    for band in row["bands"].values()), native_initializations=0, native=0,
                native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
