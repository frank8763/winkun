"""Check forward cylinder observations and available actions on the archived collisions."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_off_axis_short_goal_screen import analytic_distance, engine_distance


LABEL = "center_gap_collision_trace"
DOC = core.DOC / LABEL
RUN = core.BASE_RUN / LABEL
SUPERVISOR = core.supervisor
RAYS = np.linspace(-.75 * math.pi, .75 * math.pi, 48, dtype=np.float32)
FRONT = np.flatnonzero(np.abs(RAYS) <= math.radians(15))


def read_record(source, identity):
    path = core.ROOT / source["path"]
    assert core.sha(path.read_bytes()) == source["sha256"]
    with np.load(path, allow_pickle=False) as archive:
        fields = ("poses", "next_poses", "states", "actions", "blend", "weights", "native_counts",
                  "initial_native_integration", "end_flags", "scene", "max_xy", "goal")
        data = {field: archive[field] for field in fields}
    assert data["scene"].item() == identity["scene_sha256"] and data["goal"].tolist() == identity["goal_xy"]
    assert core.sha(data["states"][0].tobytes()) == identity["initial120_sha256"]
    assert core.sha(data["initial_native_integration"].tobytes()) == identity["integration_sha256"]
    assert data["end_flags"][-1].tolist() == [1, 0, 0] and not data["end_flags"][:-1].any()
    assert int(data["native_counts"].sum()) == source["physics"] and data["max_xy"].max() <= 7.
    arm = source["arm"]
    assert np.all(data["weights"] == arm) and core.same(data["actions"], data["blend"][:, arm])
    assert core.same(data["states"][1:, 117:119], data["actions"][:-1])
    return data


def front_returns(record, center, size, distance):
    matrix = np.eye(3).ravel()
    assert abs(.36 - center[2]) < size[1]
    returns = []
    for index, ((x, y, yaw), lidar) in enumerate(zip(record["poses"], record["states"][:, :48], strict=True)):
        origin = np.array([x + .48 * math.cos(yaw), y + .48 * math.sin(yaw), .36])
        matches = []
        for ray in FRONT:
            angle = yaw + float(RAYS[ray])
            direction = np.array([math.cos(angle), math.sin(angle), 0.])
            predicted = distance(center, matrix, size, origin, direction)
            measured = 6. * float(lidar[ray])
            if 0. <= predicted < 6. and abs(measured - predicted) <= 2e-6:
                matches.append(measured)
        if matches:
            returns.append((index, min(matches)))
    return returns


def summarize(record, returns):
    holds = np.r_[0, np.cumsum(record["native_counts"])[:-1]]

    def event(item):
        if item is None:
            return None
        index, measured = item
        return dict(decision=int(index), step=int(holds[index]), range_m=round(measured, 8),
                    applied=record["actions"][index].tolist(), both_endpoints=record["blend"][index].tolist())

    indices = np.array([index for index, _ in returns], dtype=int)
    gaps = np.abs(record["blend"][indices, 1] - record["blend"][indices, 0])
    breaks = np.flatnonzero(np.diff(indices) != 1)
    prefix_visible = int(breaks[0]) + 1 if len(breaks) else len(indices)
    return dict(decisions=len(holds), visible_decisions=len(returns), continuous_from_first=prefix_visible,
                first=event(returns[0] if returns else None), last=event(returns[-1] if returns else None),
                first_within_1m=event(next((row for row in returns if row[1] <= 1.), None)),
                first_within_half_m=event(next((row for row in returns if row[1] <= .5), None)),
                same_history_command_gap_max=gaps.max(axis=0).tolist() if len(gaps) else None,
                drive_at_positive_limit=int(np.count_nonzero(record["actions"][indices, 0] == 1.)),
                terminal_pose=record["next_poses"][-1].tolist())


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    center, size = (np.asarray(auth[field], dtype=np.float64) for field in ("cylinder_xyz", "cylinder_size"))
    distance = analytic_distance if audit else engine_distance
    records = [read_record(source, auth["reset_identity"]) for source in auth["sources"]]
    rows = []
    for record in records:
        SUPERVISOR.check_resources()
        rows.append(summarize(record, front_returns(record, center, size, distance)))
    first, second = [record["next_poses"][-1, :2] for record in records]
    return dict(state="CENTER_GAP_COLLISION_TRACE_AUDITED", rows=rows, terminal_separation_m=float(np.linalg.norm(first-second)),
                native=0, model_calls=0, native_physics_steps=0, optimizer_steps=0,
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
        core.write(RUN / f"{role}_result.json", solve(auth, args.audit))
