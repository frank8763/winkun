"""Compare the direction of two closed Stage endpoint pairs without new physics."""

import io
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from memory_weighted_early_endpoint_commands import archived, read_arm
from memory_weighted_northeast_cluster_zero_step import ray_readback
from memory_weighted_parallel_stage_pause import pause_on_overlap
import memory_weighted_vehicle_envelope as runner


core = runner.core
DOC = core.DOC / "east_north_signed_endpoint_readback"
RUN = core.BASE_RUN / DOC.name
ENTRY = Path(__file__).resolve()
FRACTIONS = (.25, .50, .75)
STEP_SECONDS = .002


def distance(point, shape, audit):
    center = shape["position"][:2]
    size = shape["size"]
    if audit:
        dx, dy = (abs(float(v) - c) for v, c in zip(point, center, strict=True))
        if shape["kind"] == "cylinder":
            return math.hypot(dx, dy) - size[0]
        x, y = dx - size[0], dy - size[1]
        return math.hypot(max(x, 0.), max(y, 0.)) + min(max(x, y), 0.)
    gap = np.abs(np.asarray(point) - center)
    if shape["kind"] == "cylinder":
        return np.linalg.norm(gap) - size[0]
    gap -= size[:2]
    return np.linalg.norm(np.maximum(gap, 0.)) + min(float(gap.max()), 0.)


def east_arm(payload, reset, expected, weight):
    assert core.sha(payload) == expected["complete_sha256"] and expected["weight"] == weight
    with np.load(io.BytesIO(payload), allow_pickle=False) as file:
        arm = {key: file[key] for key in ("poses", "next_poses", "states", "actions", "native_counts", "goal",
                                        "scene", "weights", "end_flags", "initial_native_integration")}
    clock = np.cumsum(arm["native_counts"], dtype=np.int64)
    assert clock[-1] == expected["physics"] and np.all(arm["native_counts"][:-1] == 100)
    assert 1 <= arm["native_counts"][-1] <= 100 and np.all(arm["weights"] == weight)
    assert arm["scene"].item() == reset["scene_sha256"] and arm["goal"].tolist() == reset["goal_xy"]
    assert core.sha(arm["states"][0].tobytes()) == reset["initial120_sha256"]
    assert core.sha(arm["initial_native_integration"].tobytes()) == reset["integration_sha256"]
    assert core.same(arm["poses"][1:], arm["next_poses"][:-1])
    assert core.same(arm["states"][1:, 117:119], arm["actions"][:-1])
    assert not arm["end_flags"][:-1].any() and arm["end_flags"][-1].tolist() == [0, 1, 0]
    assert expected["outcome"] == "arrival"
    return arm, clock, "safe"


def source(pair, atlas, role, audit):
    parent_doc = core.DOC / pair["block"]
    parent_run = core.BASE_RUN / pair["block"]
    manifest = core.read(parent_doc / "RESTORE_INDEX.json")["members"]
    index = {item["path"]: item for item in manifest}
    report = core.read(parent_run / f"{role}_result.json")
    layout = core.read(core.ROOT / pair["root_file"])
    obstacles = dict(atlas["obstacles"])
    names = pair["obstacles"]
    if pair["kind"] == "east":
        assert layout["split"] == "training_only" and list(layout["obstacles"]) == names
        assert report["root"] == layout["id"] and not report["qualifies_reverse"]
        for name, change in layout["obstacles"].items():
            shape = obstacles[name]
            assert shape["kind"] == change["kind"]
            obstacles[name] = dict(shape, position=[*change["xy"], shape["position"][2]])
        arms = []
        for weight, tag in enumerate(("main", "audit")):
            path = str((parent_run / tag / "complete_episode.npz").relative_to(core.ROOT))
            reset = core.read(parent_run / tag / "ATTEMPT.json")["reset"]
            arms.append(east_arm(archived(index, path), reset, report["arms"][weight], weight))
    else:
        assert pair["kind"] == "north" and names == ["real_rect_obs_0"]
        layout, = (row for row in layout["roots"] if row["id"] == pair["root"])
        reset, = (row for row in core.read(parent_run / "RESET_CHECKS.json")["resets"] if row["root"] == layout["id"])
        row, = (row for row in report["rows"] if row["root"] == layout["id"])
        assert reset["scene_sha256"] == atlas["identity"]["scene_sha256"] and row["qualifies_safe_vs_nonarrival"]
        arms = []
        for weight, endpoint in enumerate(row["endpoints"]):
            path = str((parent_run / f"{layout['id']}_{weight}.npz").relative_to(core.ROOT))
            arms.append(read_arm(archived(index, path), reset, endpoint, weight))
    assert layout["id"] == pair["root"]
    return layout, obstacles, names, arms


def first_crossing(points, clock, origin, along, target, audit):
    delta = points - origin
    if audit:
        progress = [float(dx) * along[0] + float(dy) * along[1] for dx, dy in delta]
        i = next((i for i, value in enumerate(progress) if value >= target), None)
    else:
        progress = delta @ along
        hits = np.flatnonzero(progress >= target)
        i = int(hits[0]) if len(hits) else None
    if i is None:
        return None
    assert i > 0 and progress[i-1] < target <= progress[i]
    weight = (target - progress[i-1]) / (progress[i] - progress[i-1])
    xy = points[i-1] + weight * (points[i] - points[i-1])
    sec = (float(clock[i-1]) + weight * (int(clock[i]) - int(clock[i-1]))) * STEP_SECONDS
    return xy, float(sec)


def describe_pair(layout, obstacles, names, arms, engine, audit, guard):
    origin, goal = map(np.asarray, (layout["start"], layout["goal"]))
    chord = goal - origin
    length = math.hypot(*chord)
    along = chord / length
    left = np.array([-along[1], along[0]])
    tracks, readings = [], []
    rounded = lambda values: [round(float(value), 7) for value in values]
    for arm, clock, terminal in arms:
        guard()
        poses = arm["poses"]
        assert arm["states"].shape == (len(poses), 120) and np.isfinite(arm["states"]).all()
        assert np.isfinite(poses).all() and np.isfinite(arm["next_poses"]).all()
        points = np.vstack((poses[:, :2], arm["next_poses"][-1, :2])).astype(np.float64)
        times = np.r_[0, clock]
        np.testing.assert_allclose(points[0], origin, rtol=0., atol=2e-7)
        tracks.append((points, times))
        echoes = {name: None for name in names}
        unknown = 0
        for i, (pose, packet) in enumerate(zip(poses, arm["states"], strict=True)):
            guard()
            rays = ray_readback(packet, pose, obstacles, engine, audit)
            unknown += sum(not ray["verified"] for ray in rays)
            for name in names:
                candidates = [ray for ray in rays if ray["verified"] and ray["predicted_surface"] == name
                              and ray["measured_m"] <= 2.20]
                if echoes[name] is None and candidates:
                    nearest = min(candidates, key=lambda r: (r["measured_m"], r["ray"]))
                    echoes[name] = dict(step=int(times[i]), beam=nearest["ray"], range_m=nearest["measured_m"],
                                        bearing_deg=nearest["bearing_deg"])
        dist = [math.dist(point, goal) for point in points] if audit else np.linalg.norm(points-goal, axis=1)
        closest = int(min(range(len(dist)), key=dist.__getitem__)) if audit else int(np.argmin(dist))
        readings.append(dict(terminal=terminal, physics=int(clock[-1]), packets=len(poses), unverified_rays=unknown,
                             near_echo=echoes, nearest_sample_step=int(times[closest]),
                             nearest_sample_goal_m=round(float(dist[closest]), 7)))

    common = min(len(arm[0]["actions"]) for arm in arms)
    a, b = (track[0][:common] for track in tracks)
    offsets = b - a
    gap = [math.hypot(*row) for row in offsets] if audit else np.linalg.norm(offsets, axis=1)
    i = int(max(range(len(gap)), key=gap.__getitem__)) if audit else int(np.argmax(gap))
    a_action, b_action = (arm[0]["actions"][:common].astype(np.float64) for arm in arms)
    command_delta = np.abs(b_action - a_action).max(axis=0)
    same_clock = dict(step=i*100, xy_gap_m=round(float(gap[i]), 7), max_abs_drive_steer_delta=rounded(command_delta),
                      along_left_m=rounded((offsets[i] @ along, offsets[i] @ left)))
    for name in names:
        same_clock[name+"_clearance_delta_m"] = round(distance(b[i], obstacles[name], audit) -
                                                       distance(a[i], obstacles[name], audit), 7)
    crossings = {}
    for fraction in FRACTIONS:
        guard()
        pair = [first_crossing(points, clock, origin, along, fraction*length, audit) for points, clock in tracks]
        row = None
        if all(crossing is not None for crossing in pair):
            (p, t), (q, s) = pair
            row = dict(delay_s=round(s-t, 7), left_offset_delta_m=round(float((q-p) @ left), 7),
                       goal_distance_delta_m=round(math.dist(q, goal)-math.dist(p, goal), 7),
                       obstacle_clearance_delta_m={name: round(distance(q, obstacles[name], audit) -
                                                               distance(p, obstacles[name], audit), 7) for name in names})
        crossings[str(fraction)] = row
    return dict(root=layout["id"], arms=readings, same_clock_maximum=same_clock, equal_progress=crossings)


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    folder = RUN / role
    folder.mkdir()
    os.chdir(folder)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    engine = None
    if not audit:
        import mujoco as engine
        engine.mj_step = engine.mj_step1 = engine.mj_step2 = core.forbid
    atlas = core.read(core.ROOT / auth["geometry"][role])
    groups = [describe_pair(*source(pair, atlas, role, audit), engine, audit, guard) for pair in auth["pairs"]]
    assert [[row["terminal"] for row in group["arms"]] for group in groups] == [["safe", "safe"], ["safe", "contact"]]
    assert sum(row["packets"] for group in groups for row in group["arms"]) == 554
    return dict(state="STAGE_EAST_NORTH_SIGNED_ENDPOINT_READBACK_AUDITED", groups=groups, packets=554, rays=26592,
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
                sampling_calls=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
