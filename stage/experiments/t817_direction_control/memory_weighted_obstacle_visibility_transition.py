"""Compare one archived lidar visibility transition per frozen endpoint."""
from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from memory_weighted_north_suffix_ray_transition import ray_row
import memory_weighted_vehicle_envelope as runner

core = runner.core
DOC = core.DOC / "obstacle_visibility_transition"
RUN = core.BASE_RUN / DOC.name


def first_transition(states, audit):
    if audit:
        for index in range(2, len(states) - 1):
            earlier, before, after, later = states[index - 2:index + 2]
            if earlier == before and after == later and before != after and 0 <= before and 0 <= after:
                return index
        return None
    a, b, c, d = (np.asarray(states)[offset:len(states) - 3 + offset] for offset in range(4))
    changes = np.flatnonzero((a == b) & (c == d) & (b != c) & (b >= 0) & (c >= 0))
    return int(changes[0]) + 2 if len(changes) else None


def record(item, scene, guard):
    guard()
    receipt = core.read(core.ROOT / item["receipt"])
    assert receipt["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    index = core.ROOT / item["restore_index"]
    assert core.sha(index.read_bytes()) == item["restore_index_sha256"] == receipt["restore_index"]["sha256"]
    members = {row["path"]: row["sha256"] for row in core.read(index)["members"]}
    path = core.ROOT / item["path"]
    assert core.sha(path.read_bytes()) == item["sha256"] == members[item["path"]]
    fields = ("states", "poses", "next_poses", "goal", "actions", "blend",
              "weights", "scene", "end_flags", "native_counts", "max_xy", "initial_native_integration")
    with np.load(path, allow_pickle=False) as f:
        arm = {key: f[key] for key in fields}
    assert arm["scene"].item() == scene and len(arm["states"]) == len(arm["actions"])
    assert core.same(arm["poses"][1:], arm["next_poses"][:-1])
    assert np.all(arm["weights"] == item["arm"]) and core.same(arm["actions"], arm["blend"][:, item["arm"]])
    assert core.same(arm["actions"][:-1], arm["states"][1:,117:119])
    assert np.all(arm["native_counts"][:-1] == 100) and not arm["end_flags"][:-1].any()
    assert arm["end_flags"][-1].tolist() == item["end_flags"] and sum(map(int, arm["native_counts"])) == item["physics"]
    return arm


def visibility(arm, shapes, target, audit, engine, guard):
    states, echoes = [], []
    missing = 0
    for decision in range(len(arm["states"])):
        guard()
        readback = [ray_row(arm, decision, j, shapes, audit, engine) for j in range(48)]
        unverified = sum(row["verified_surface"] is None for row in readback)
        missing += unverified
        echo = min((row for row in readback if row["verified_surface"] == target),
                   key=lambda row: (row["measured_m"], row["ray"]), default=None)
        states.append(1 if echo else (-1 if unverified else 0))
        echoes.append(None if echo is None else dict(ray=echo["ray"], range_m=echo["measured_m"],
                                                     bearing_deg=echo["relative_bearing_deg"]))
    return states, echoes, missing


def window(arm, states, echoes, at):
    if at < 4 or at + 4 > len(states):
        return dict(state="EDGE_WINDOW_MISSING")
    rows = []
    start_indices = [*range(at - 4, at), *range(at, at + 4)]
    for index in start_indices:
        pose = arm["poses"][index]
        next_pose = arm["next_poses"][index]
        dx, dy = arm["goal"] - pose[:2]
        angle = math.remainder(math.atan2(dy, dx) - pose[2], math.tau)
        candidates = arm["blend"][index]
        rows.append(dict(decision=index, visibility=states[index], echo=echoes[index],
                         goal_angle_deg=round(math.degrees(angle), 8),
                         actual_command=arm["actions"][index].tolist(),
                         endpoint_min=candidates.min(axis=0).tolist(), endpoint_max=candidates.max(axis=0).tolist(),
                         endpoint_span=np.abs(candidates[1].astype(np.float64) - candidates[0]).tolist(),
                         displacement_m=round(math.dist(pose[:2], next_pose[:2]), 8),
                         yaw_change_deg=round(math.degrees(math.remainder(next_pose[2] - pose[2], math.tau)), 8)))
    return dict(state="COMPLETE" if all(r["visibility"] >= 0 for r in rows) else "ATTRIBUTION_MISSING",
                rows=rows)


def solve(auth, role):
    audit = role == "audit"
    engine = None
    if not audit:
        import mujoco as engine

    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    atlas = core.read(core.ROOT / auth["atlas"][role])
    center = core.read(core.ROOT / auth["center"][role])
    assert len(atlas["obstacles"]) == 21 and center["prior_identity"]["scene_sha256"] == atlas["identity"]["scene_sha256"]
    groups = []
    total_flags = dict(arrival=0, collision=0, timeout=0, boundary=0, missing=0)
    for group in auth["groups"]:
        shifted = group["block"] == "center_gap_endpoint"
        scene = center["identity"]["scene_sha256"] if shifted else atlas["identity"]["scene_sha256"]
        shapes = deepcopy(atlas["obstacles"])
        if shifted:
            shapes[group["obstacle"]]["position"] = center["cylinder_xyz"]
        first, second = arms = [record(item, scene, guard) for item in group["records"]]
        for key in ("goal", "initial_native_integration"):
            assert core.same(first[key], second[key])
        assert core.same(first["states"][0], second["states"][0])
        observed = [visibility(a, shapes, group["obstacle"], audit, engine, guard) for a in arms]
        origin = []
        for arm_id, (arm, (states, echoes, ray_missing)) in enumerate(zip(arms, observed, strict=True)):
            event = first_transition(states, audit)
            raw = arm["end_flags"][-1]
            flags = dict(arrival=int(raw[1]), collision=int(raw[0]), timeout=int(raw[2]),
                         boundary=int(arm["max_xy"].max() > 7.), missing=0)
            for key, value in flags.items():
                total_flags[key] += value
            row = dict(arm=arm_id, original_outcome=flags, physics=sum(map(int, arm["native_counts"])),
                       decisions=len(states), visible=states.count(1), absent=states.count(0),
                       unknown=states.count(-1), ray_missing=ray_missing, event=None)
            if event is not None:
                other = 1 - arm_id
                paired_states, paired_echoes, _ = observed[other]
                row["event"] = dict(decision=event, before=states[event-1], after=states[event],
                                    own=window(arm, states, echoes, event),
                                    comparison=window(arms[other], paired_states, paired_echoes, event))
            origin.append(row)
        groups.append(dict(root=group["root"], obstacle=group["obstacle"], arms=origin))
    guard()
    return dict(state="OBSTACLE_VISIBILITY_TRANSITION_READBACK_AUDITED", groups=groups,
                original_outcomes=total_flags, native=0, native_initializations=0, native_physics_steps=0,
                model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
