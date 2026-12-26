"""Measure the archived command and velocity support after fixed perturbations."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

from memory_weighted_approach_alignment import geometry
import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_low_drive_right_turn_support import extent
from memory_weighted_response_feedback import load_branch


DOC = core.DOC / "perturbed_right_turn_support_recovery"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
PHYSICS_STEP_SECONDS = .002


def speed_rows(actions_match, before, after, counts, start, audit):
    offsets = after - before
    if audit:
        lengths = np.asarray([math.hypot(dx, dy) for dx, dy in offsets])
    else:
        lengths = np.linalg.norm(offsets, axis=1)
    speed = lengths / (PHYSICS_STEP_SECONDS * counts)
    rows = []
    for i in np.flatnonzero(actions_match):
        i = int(i)
        if 0 < i < len(speed) - 1:
            rows.append(dict(decision=start+i, speed_m_s=speed[i-1:i+2].round(8).tolist(),
                             change_m_s=np.diff(speed[i-1:i+2]).round(8).tolist()))
    return rows


def inspect(family, label, expected, audit):
    archived, window = load_branch(family, label)
    archive_path = core.ROOT / family["branch_label_index"][label]["path"]
    with np.load(archive_path, allow_pickle=False) as data:
        scene_bytes = data["scene_sha256"]
        assert scene_bytes.shape == (32,) and scene_bytes.dtype == np.uint8
        assert not data["stochastic"].any() and scene_bytes.tobytes().hex() == archived["scene"].item()
        before = data["poses"][window, :2].astype(np.float64)
        after = data["next_poses"][window, :2].astype(np.float64)
        distance, heading = geometry(data["poses"][window, :3], data["task_goal_xy"], audit)

    actions = archived["actions"][window].astype(np.float64)
    counts = archived["native_counts"][window].astype(np.int64)
    assert np.all(counts > 0) and not archived["ownership"][window].any()
    assert core.same(after[:-1], before[1:])
    assert int(archived["native_counts"].sum()) == expected["physics"]
    first = window.start
    start_tick = np.r_[0, archived["native_counts"].cumsum()[:-1]]
    assert start_tick[first] == first * 100
    in_band = (.65 <= distance) & (distance <= 1.30)
    right_heading = (-78.52 <= heading) & (heading <= -32.12)
    commands = (actions[:, 0] <= .62) & (actions[:, 1] <= -.41)
    action_count, action_run = extent(commands, audit)
    matches, longest = extent(commands & in_band & right_heading, audit)
    speeds = speed_rows(commands, before, after, counts, first, audit)
    summary = dict(task=family["task"], branch=label, states=len(actions),
                   min_drive=float(actions[:, 0].min()), min_steering=float(actions[:, 1].min()),
                   in_band=int(in_band.sum()), target_right_in_band=int((in_band & right_heading).sum()),
                   joint_actions=action_count, longest_joint_actions=action_run,
                   matched=matches, longest_match=longest, eligible=longest >= 8, speed_rows=speeds)
    return archived, start_tick[window], summary


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"], time.time() + limit), audit=True)
    families = core.read(core.ROOT / auth["source_manifest"])["families"]
    roots = core.read(core.ROOT / auth["original_result"]["audit" if audit else "main"])["families"]
    rows = []
    for family, source in zip(families, roots, strict=True):
        guard()
        assert source["qualified"] and family["task"] == source["task"]
        assert family["pairs"] == source["paired_autonomous_rows"]
        negative, positive = (inspect(family, label, source["rows"][label], audit)
                              for label in ("negative", "positive"))
        a, b = negative[0], positive[0]
        for key in ("scene", "initial_native_integration", "task_goal_xy"):
            assert core.same(a[key], b[key])
        cut = source["cut_decision"]
        assert core.same(a["states"][:cut+1], b["states"][:cut+1])
        assert a["hold_sha256"][:cut].tolist() == b["hold_sha256"][:cut].tolist()
        assert np.array_equal(negative[1], positive[1])
        rows.extend((negative[2], positive[2]))
    guard()
    return dict(state="PERTURBED_RIGHT_TURN_SUPPORT_MEASURED", rows=rows,
                eligible_records=sum(row["eligible"] for row in rows),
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
