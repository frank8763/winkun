"""Align actual command differences and verified echo transitions in Stage archives."""

from collections import Counter
import hashlib
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_band_terminal_approach as terminal
from memory_weighted_northeast_cluster_zero_step import ray_readback
from memory_weighted_parallel_stage_pause import pause_on_overlap

runner, core = terminal.runner, terminal.core
DOC = runner.DOC.with_name("box_post_echo_command_timing")
RUN = runner.RUN.with_name(DOC.name)
RUN_LENGTH = 4
ACTION_DELTA = .02
SEPARATION = .05


def first_window(mask, after, audit):
    if audit:
        return next((i for i in range(after, len(mask) - RUN_LENGTH + 1)
                     if all(mask[i:i + RUN_LENGTH])), None)
    windows = np.lib.stride_tricks.sliding_window_view(np.asarray(mask), RUN_LENGTH)
    matches = np.flatnonzero(np.all(windows[after:], axis=1))
    return int(matches[0] + after) if len(matches) else None


def transition(states, audit):
    seen = [i for i, state in enumerate(states) if state == "seen"]
    first = first_window([state == "absent" for state in states], seen[0] + 1, audit) if seen else None
    return dict(first_seen_step=None if not seen else seen[0] * 100,
                last_seen_step=None if not seen else seen[-1] * 100,
                first_absent=None if first is None else dict(start_step=first * 100,
                                                            confirmed_step=(first + RUN_LENGTH - 1) * 100),
                seen_after_confirmation=None if first is None else seen[-1] >= first + RUN_LENGTH,
                state_counts=dict(sorted(Counter(states).items())))


def archive(source, atlas, engine, audit, guard):
    summary = terminal.inspect(source, guard, audit)
    root = core.read(core.ROOT / source["root"])
    folder = (core.ROOT / source["account"]).parent
    attempted = core.read(folder / "ATTEMPT.json")
    reset = attempted["reset"]
    assert reset == source["reset"] and reset["native_steps"] == 0 and reset["goal_xy"] == root["goal"]
    rows = np.fromfile(core.ROOT / source["telemetry"], dtype="<f8").reshape(-1, 20)
    with np.load(core.ROOT / source["commands"], allow_pickle=False) as file:
        packets, commands, starts = (file[name] for name in ("packets", "commands", "start_steps"))
    assert packets.shape == (len(commands), 120) and np.isfinite(packets).all()
    assert hashlib.sha256(packets[0].tobytes()).hexdigest() == reset["initial120_sha256"]
    np.testing.assert_array_equal(packets[1:, 117:119], commands[:-1])
    poses = np.vstack((reset["actual_execution_pose"], np.column_stack((rows[:, 2:4], yaw(rows, audit)))))
    field = root["field_xy_m"]
    assert np.all(poses[:, :2] >= field["lower"]) and np.all(poses[:, :2] <= field["upper"])
    obstacles = dict(atlas)
    names = tuple(root["obstacles"])
    assert len(names) == 2 and len(obstacles) == 21
    for name, moved in root["obstacles"].items():
        shape = atlas[name]
        assert moved["kind"] == shape["kind"]
        obstacles[name] = dict(shape, position=[*moved["xy"], shape["position"][2]])
    tracks = {name: [] for name in names}
    unknown_beams = 0
    for pose, packet in zip(poses[starts], packets, strict=True):
        guard()
        rays = ray_readback(packet, pose, obstacles, engine, audit)
        assert len(rays) == 48
        confirmed = {item["predicted_surface"] for item in rays if item["verified"]}
        unknown = sum(not item["verified"] for item in rays)
        unknown_beams += unknown
        for name in names:
            tracks[name].append("seen" if name in confirmed else "unknown" if unknown else "absent")
    any_shape = [next((state for state in ("seen", "unknown", "absent") if state in pair))
                 for pair in zip(*tracks.values(), strict=True)]
    bands = {name: dict(step=event["first_step"], body_target_deg=round(event["target_heading_deg"], 5),
                        echo={shape: states[event["first_step"] // 100] for shape, states in tracks.items()})
             for name, event in summary["bands"].items()}
    summary = dict(root=root["id"], branch=source["branch"], outcome=source["outcome"],
                   physics=source["physics"], packets=len(packets), unknown_beams=unknown_beams,
                   bands=bands, individual={name: transition(track, audit) for name, track in tracks.items()},
                   any_moved_shape=transition(any_shape, audit))
    return summary, poses, commands, any_shape


def yaw(rows, audit):
    q = rows[:, 5:9]
    if audit:
        return [math.atan2(2 * (w*z+x*y), w*w+x*x-y*y-z*z) for w, x, y, z in q]
    w, x, y, z = q.T
    return np.arctan2(2 * (w*z+x*y), 1 - 2 * (y*y+z*z))


def pair(first, second, audit):
    a, pos_a, act_a, states_a = first
    b, pos_b, act_b, states_b = second
    assert a["root"] == b["root"] and [a["branch"], b["branch"]] == ["T501", "T786"]
    np.testing.assert_array_equal(pos_a[0], pos_b[0])
    shared_steps, shared_holds = min(a["physics"], b["physics"]), min(len(act_a), len(act_b))
    state_pairs = list(zip(states_a[:shared_holds], states_b[:shared_holds], strict=True))
    offsets = pos_b[:shared_steps+1, :2] - pos_a[:shared_steps+1, :2]
    if audit:
        gap = np.asarray([math.hypot(dx, dy) for dx, dy in offsets])
        first_split = next((i for i, value in enumerate(gap) if value >= SEPARATION), None)
        diff = np.asarray([[float(y) - float(x) for x, y in zip(row_a, row_b, strict=True)]
                           for row_a, row_b in zip(act_a[:shared_holds], act_b[:shared_holds], strict=True)])
    else:
        gap = np.hypot(*offsets.T)
        split = np.flatnonzero(gap >= SEPARATION)
        first_split = int(split[0]) if len(split) else None
        diff = act_b[:shared_holds].astype("f8") - act_a[:shared_holds].astype("f8")

    events = {}
    for axis, signed in zip(("drive", "steer"), diff.T, strict=True):
        first_event = first_window(np.abs(signed) >= ACTION_DELTA, 0, audit)
        events[axis] = None
        if first_event is not None:
            end = first_event + RUN_LENGTH - 1
            events[axis] = dict(first_step=first_event * 100, confirm_step=end * 100,
                                delta=[round(value, 8) for value in signed[first_event:end+1]],
                                echo_states=state_pairs[first_event:end+1])
    groups = {name: [] for name in ("both_seen", "one_seen", "both_absent", "unknown")}
    for i, states in enumerate(state_pairs):
        if "unknown" in states:
            groups["unknown"].append(i)
        else:
            groups[{2:"both_seen", 1:"one_seen", 0:"both_absent"}[states.count("seen")]].append(i)
    by_echo = {key: dict(holds=len(indices), max_abs_commands=None if not indices else
                        np.abs(diff[indices]).max(axis=0).round(8).tolist()) for key, indices in groups.items()}
    return dict(root=a["root"], common_steps=shared_steps, common_holds=shared_holds,
                first_xy_separation_step=first_split, max_xy_separation_m=round(float(max(gap)), 8),
                first_command_windows=events, phase_by_echo=by_echo)


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN / role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    engine = None
    if not audit:
        import mujoco as engine
    atlas = core.read(core.ROOT / auth["geometry"][role])["obstacles"]
    results = [archive(source, atlas, engine, audit, guard) for source in auth["sources"]]
    summaries = [item[0] for item in results]
    assert [item["outcome"] for item in summaries] == ["timeout", "timeout", "arrival", "arrival"]
    assert sum(item["physics"] for item in summaries) == 90164
    assert sum(item["packets"] for item in summaries) == 903
    pairs = [pair(*results[i:i+2], audit) for i in (0, 2)]
    guard()
    return dict(state="STAGE_BOX_POST_ECHO_COMMAND_TIMING_AUDITED", archive_steps=90164, packets=903,
                rays=43344, outcomes=summaries, pairs=pairs, native_initializations=0, native=0,
                native_physics_steps=0, model_calls=0, optimizer_steps=0, sampling_calls=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
