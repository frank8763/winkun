"""Analyze the first stable forward visibility change in six frozen archives."""
from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_obstacle_visibility_transition as prior
from memory_weighted_center_gap_identity import clearance
from memory_weighted_northwest_lineage_screen_recovery import scalar_clearance
from memory_weighted_north_suffix_ray_transition import ANGLES, ray_row

runner, core = prior.runner, prior.core
DOC = core.DOC / "front_sector_visibility_transition"
RUN = core.BASE_RUN / DOC.name


def packet(arm, decision, shapes, target, audit, engine):
    groups = ([], [])
    for beam, angle in enumerate(ANGLES):
        row = ray_row(arm, decision, beam, shapes, audit, engine)
        groups[int(abs(angle) > math.pi / 6)].append(row)
    values, unknown = [], 0
    for group in groups:
        missing = sum(row["verified_surface"] is None for row in group)
        unknown += missing
        hit = min((row for row in group if row["verified_surface"] == target),
                  key=lambda row: (row["measured_m"], row["ray"]), default=None)
        values.append(dict(state=1 if hit else (-1 if missing else 0),
                           echo=None if hit is None else dict(ray=hit["ray"], range_m=hit["measured_m"],
                                                              bearing_deg=hit["relative_bearing_deg"])))
    return dict(front=values[0], side=values[1]), unknown


def first_change(packets, audit):
    front = [p["front"]["state"] for p in packets]
    side = [p["side"]["state"] for p in packets]
    if audit:
        for i in range(2, len(front) - 1):
            a, b, c, d = front[i - 2:i + 2]
            if a == b and c == d and b != c and min(b, c) >= 0 and side[i - 2:i + 2] == [1] * 4:
                return i
        return None
    f = np.lib.stride_tricks.sliding_window_view(front, 4)
    s = np.lib.stride_tricks.sliding_window_view(side, 4)
    a, b, c, d = f.T
    events = np.flatnonzero((a == b) & (c == d) & (b != c) & (b >= 0) & (c >= 0) & (s == 1).all(axis=1))
    return int(events[0]) + 2 if events.size else None


def window(arm, packets, at, obstacle, audit):
    visible = [p["front"]["state"] for p in packets]
    echo = [p["front"]["echo"] for p in packets]
    output = prior.window(arm, visible, echo, at)
    if "rows" not in output:
        return output
    for row in output["rows"]:
        row["side"] = packets[row["decision"]]["side"]
    if any(row["side"]["state"] < 0 for row in output["rows"]):
        output["state"] = "ATTRIBUTION_MISSING"
    gap = scalar_clearance if audit else clearance
    p, q = arm["poses"][at, :2], arm["next_poses"][at + 3, :2]
    output["reference_departure_m"] = round(float(gap(q, obstacle) - gap(p, obstacle)), 8)
    return output


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    engine = None
    if not audit:
        import mujoco as engine

    atlas = core.read(core.ROOT / auth["atlas"][role])
    center = core.read(core.ROOT / auth["center"][role])
    assert len(atlas["obstacles"]) == 21 and center["prior_identity"]["scene_sha256"] == atlas["identity"]["scene_sha256"]
    base = core.read(core.ROOT / auth["baseline_result"])
    counts = dict(arrival=0, collision=0, timeout=0, boundary=0, missing=0)
    groups = []
    for group, fixed in zip(auth["groups"], base["groups"], strict=True):
        assert fixed["root"] == group["root"] and fixed["obstacle"] == group["obstacle"]
        target = group["obstacle"]
        shapes = deepcopy(atlas["obstacles"])
        shifted = group["block"] == "center_gap_endpoint"
        scene = center["identity"]["scene_sha256"] if shifted else atlas["identity"]["scene_sha256"]
        if shifted:
            shapes[target]["position"] = center["cylinder_xyz"]
        tracks = [prior.record(item, scene, guard) for item in group["records"]]
        packets = [[packet(arm, i, shapes, target, audit, engine) for i in range(len(arm["states"]))]
                   for arm in tracks]
        rows = []
        for i, track in enumerate(tracks):
            obs = [p for p, _ in packets[i]]
            misses = sum(n for _, n in packets[i])
            original = fixed["arms"][i]
            flags = original["original_outcome"]
            assert original["decisions"] == len(track["states"]) and original["ray_missing"] == misses
            assert original["visible"] == sum(any(p[s]["state"] == 1 for s in ("front", "side")) for p in obs)
            index = first_change(obs, audit)
            row = dict(arm=i, original_outcome=flags, decisions=len(obs), ray_missing=misses,
                       front_visible=sum(p["front"]["state"] == 1 for p in obs),
                       front_unknown=sum(p["front"]["state"] < 0 for p in obs),
                       event=None, supports_safe_departure=False)
            if index is not None:
                kind = "lost" if obs[index]["front"]["state"] == 0 else "gained"
                obstacle = {target: shapes[target]}
                own = window(track, obs, index, obstacle, audit)
                paired = window(tracks[1-i], [p for p, _ in packets[1-i]], index, obstacle, audit)
                row["event"] = dict(decision=index, kind=kind, own=own, comparison=paired)
                row["supports_safe_departure"] = bool(kind == "lost" and own["state"] == "COMPLETE"
                    and all(r["side"]["state"] == 1 for r in own["rows"][4:])
                    and own["reference_departure_m"] >= .05 and flags["arrival"]
                    and not any(flags[k] for k in ("collision", "timeout", "boundary", "missing")))
            for key, value in flags.items():
                counts[key] += value
            rows.append(row)
        groups.append(dict(root=group["root"], obstacle=target, arms=rows))
    guard()
    return dict(state="FRONT_SECTOR_VISIBILITY_TRANSITION_AUDITED", groups=groups, original_outcomes=counts,
                native=0, native_initializations=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
