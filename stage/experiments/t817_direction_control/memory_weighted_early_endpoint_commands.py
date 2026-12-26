"""Compare frozen endpoint commands on archived early training histories."""

import argparse
from collections import Counter
import io
from itertools import groupby
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "early_endpoint_commands"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
WINDOWS = (8, 55)
OUTCOMES = ("safe", "contact", "timeout", "boundary", "missing")


def archived(index, relative):
    member = index[relative]
    payload = (core.ROOT / relative).read_bytes()
    assert len(payload) == member["bytes"] and core.sha(payload) == member["sha256"], relative
    return payload


def read_arm(payload, identity, endpoint, weight):
    assert core.sha(payload) == endpoint["file_sha256"]
    keys = ("poses", "next_poses", "states", "actions", "blend", "weights", "native_counts",
            "initial_native_integration", "end_flags", "scene", "max_xy", "goal", "fork_integration")
    with np.load(io.BytesIO(payload), allow_pickle=False) as stored:
        arm = {name: stored[name] for name in keys}
    clock = np.cumsum(arm["native_counts"], dtype=np.int64)
    assert len(clock) > WINDOWS[-1] and np.all(arm["native_counts"][:-1] == 100)
    assert 1 <= arm["native_counts"][-1] <= 100
    assert arm["scene"].item() == identity["scene_sha256"] and arm["goal"].tolist() == identity["goal_xy"]
    assert core.sha(arm["initial_native_integration"].tobytes()) == identity["integration_sha256"]
    assert core.sha(arm["states"][0].tobytes()) == identity["initial120_sha256"]
    assert core.same(arm["fork_integration"], arm["initial_native_integration"])
    assert endpoint["weight"] == weight and np.all(arm["weights"] == weight)
    assert core.same(arm["actions"], arm["blend"][:, weight])
    assert core.same(arm["states"][1:, 117:119], arm["actions"][:-1])
    assert core.same(arm["poses"][1:], arm["next_poses"][:-1])
    assert np.isfinite(arm["blend"]).all() and np.abs(arm["blend"]).max() <= 1
    assert np.isfinite(arm["poses"]).all() and np.isfinite(arm["next_poses"]).all()
    score = core.score(arm)
    assert all(endpoint[key] == value for key, value in score.items())
    terminal, = (key for key in OUTCOMES[:-1] if score[key])
    return arm, clock, terminal


def axis_summary(left, right, audit):
    if audit:
        delta = [float(b) - float(a) for a, b in zip(left, right, strict=True)]
        signs = [(x > 0) - (x < 0) for x in delta]
        runs = [(sign, sum(1 for _ in run)) for sign, run in groupby(signs)]
        count = Counter(signs)
        longest = {sign: max((n for s, n in runs if s == sign), default=0) for sign in (-1, 1)}
        mean = math.fsum(delta) / len(delta)
        rms = math.sqrt(math.fsum(x*x for x in delta) / len(delta))
        maximum = max(map(abs, delta))
    else:
        delta = right.astype(np.float64) - left.astype(np.float64)
        signs = np.sign(delta)
        count = {sign: int(np.count_nonzero(signs == sign)) for sign in (-1, 0, 1)}
        longest = {}
        for sign in (-1, 1):
            edges = np.flatnonzero(np.diff(np.r_[False, signs == sign, False]))
            longest[sign] = int(np.max(edges[1::2] - edges[::2], initial=0))
        mean, rms, maximum = np.mean(delta), np.sqrt(np.mean(delta**2)), np.max(np.abs(delta))
    return dict(mean=round(float(mean), 10), rms=round(float(rms), 10),
                max_abs=round(float(maximum), 10), positive=count[1], negative=count[-1],
                zero=count[0], longest_positive=longest[1], longest_negative=longest[-1])


def angle_deg(end, start):
    difference = float(end) - float(start)
    return round(math.degrees(math.atan2(math.sin(difference), math.cos(difference))), 9)


def early_window(arm, n, audit):
    blend = arm["blend"][:n]
    saturated = {}
    for bound in (-1, 1):
        drive = blend[:, :, 0]
        if audit:
            saturated[bound] = sum(float(a) == float(b) == bound for a, b in drive)
        else:
            saturated[bound] = int(np.count_nonzero((drive == bound).all(axis=1)))
    path = np.vstack((arm["poses"][0, :2], arm["next_poses"][:n, :2])).astype(np.float64)
    if audit:
        traveled = math.fsum(math.dist(a, b) for a, b in zip(path[:-1], path[1:], strict=True))
    else:
        traveled = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    return dict(drive=axis_summary(blend[:, 0, 0], blend[:, 1, 0], audit),
                steering=axis_summary(blend[:, 0, 1], blend[:, 1, 1], audit),
                both_full_forward=saturated[1], both_full_reverse=saturated[-1],
                length_m=round(traveled, 9), displacement_m=round(math.dist(path[0], path[-1]), 9),
                distance_to_goal_m=round(math.dist(path[-1], arm["goal"]), 9),
                yaw_change_deg=angle_deg(arm["next_poses"][n-1, 2], arm["poses"][0, 2]))


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    guard = make_guard(min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]) - 5, audit=True)
    assert tuple(auth["windows"]) == WINDOWS
    roles = core.read(core.ROOT / auth["role_source"][role])
    roles = {(row["root"], row["family"]): row["role"] for row in roles["checked"]}
    rows = []
    for label in auth["blocks"]:
        d, r = core.DOC / label, core.BASE_RUN / label
        index = {item["path"]: item for item in core.read(d / "RESTORE_INDEX.json")["members"]}
        identities = core.read(r / "RESET_CHECKS.json")["resets"]
        producer = core.read(r / f"{role}_result.json")
        for row, identity in zip(producer["rows"], identities, strict=True):
            guard()
            root, family = row["root"], row["family"]
            assert identity["root"] == root and roles[root, family] == "clear_in_fixed_scope"
            arms, clocks, terminal = zip(*(read_arm(archived(index, str((r / f"{root}_{weight}.npz").relative_to(core.ROOT))),
                                                    identity, ep, weight)
                                           for weight, ep in enumerate(row["endpoints"])), strict=True)
            assert len(arms) == 2 and core.same(arms[0]["poses"][0], arms[1]["poses"][0])
            windows = []
            for n in WINDOWS:
                i = n - 1
                steps = int(clocks[0][i])
                assert steps == clocks[1][i] == 100*n
                ends = [arm["next_poses"][i] for arm in arms]
                windows.append(dict(holds=n, physics=steps, time_s=steps*.002,
                                    xy_separation_m=round(math.dist(ends[0][:2], ends[1][:2]), 9),
                                    t786_minus_t501_yaw_deg=angle_deg(ends[1][2], ends[0][2]),
                                    histories=[early_window(arm, n, audit) for arm in arms]))
            rows.append(dict(root=root, family=family, terminal=terminal,
                             original_physics=[int(clock[-1]) for clock in clocks], windows=windows))
    assert len(rows) == len({row["family"] for row in rows}) == 8
    counts = Counter(outcome for row in rows for outcome in row["terminal"])
    guard()
    return dict(state="EARLY_ENDPOINT_COMMANDS_AUDITED", rows=rows,
                original_outcomes={key: counts[key] for key in OUTCOMES},
                native=0, native_initializations=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0,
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
