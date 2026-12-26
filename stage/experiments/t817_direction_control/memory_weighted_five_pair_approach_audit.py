"""Align five paired Stage archives at obstacle exit and goal approach."""

from bisect import bisect_left, bisect_right
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_goal_reapproach_archive_screen as reapproach
import memory_weighted_southwest_apron_driver as driver
import memory_weighted_vehicle_envelope as runner
from memory_weighted_northeast_cluster_zero_step import ray_readback
from memory_weighted_parallel_stage_pause import pause_on_overlap

KEY = "five_pair_approach_audit"
ROOT, ENTRY = driver.ROOT, Path(__file__).resolve()
DOC, RUN = ROOT / driver.DOC / KEY, ROOT / driver.RUN / KEY
ATLAS = ROOT / driver.RUN / "training_geometry_inventory"
SOURCES = (
    ("southwest_apron_open_terminal_box_post", "real_rect_obs_4"),
    ("north_apron_eastbound_right_then_left_posts", "real_circle_obs_4"),
    ("east_outer_northbound_opposed_box_then_post", "real_rect_obs_4"),
    ("southeast_same_side_box_post_eastbound", "real_rect_obs_9"),
    ("north_band_crosswall", "real_rect_obs_2"),
)
EXPECTED = (("timeout", "timeout"), ("boundary", "boundary"), *(("arrival", "arrival"),) * 3)


def rounded(value):
    return round(float(value), 6) or 0.0


def first(mask, start=0):
    matches = np.flatnonzero(mask[start:])
    return int(matches[0]) + start if matches.size else None


def load_arm(folder, arm, root, guard):
    guard()
    files = folder / "physics.f64", folder / "commands.npz"
    assert tuple(map(driver.file_sha, files)) == (arm["telemetry_sha256"], arm["commands_sha256"])
    attempt = driver.read(folder / "ATTEMPT.json")
    account = driver.read(folder / "ACCOUNT.json")
    assert attempt["weight"] == arm["weight"] and attempt["cap"] == root["cap"]
    assert attempt["physics_row_size"] == 20 and attempt["reset"]["native_steps"] == 0
    assert attempt["reset"]["goal_xy"] == root["goal"]
    np.testing.assert_allclose(attempt["reset"]["actual_execution_pose"],
                               [*root["start"], root["start_yaw_rad"]], rtol=0., atol=1e-12)
    rows = np.fromfile(files[0], dtype="<f8").reshape(-1, 20)
    assert len(rows) == account["physics"] == arm["physics"] and np.isfinite(rows).all()
    np.testing.assert_array_equal(rows[:, 0], np.arange(1, len(rows) + 1))
    np.testing.assert_allclose(rows[:, 1], rows[:, 0] * .002, rtol=0., atol=1e-8)
    np.testing.assert_allclose(np.linalg.norm(rows[:, 5:9], axis=1), 1., rtol=0., atol=1e-8)
    assert not rows[:-1, 16:].any()
    last = arm["last_step"]
    assert last == account["last_step"] and not last["domain"] and not last["contact_disagrees"]
    assert rows[-1, 16:].tolist() == [0, int(last["raw_arrival"]), int(last["raw_timeout"]), 0]
    assert last["raw_arrival"] == (arm["outcome"] == "arrival")
    assert last["raw_timeout"] == (arm["outcome"] == "timeout")
    assert bool(last["boundary_sides"]) == (arm["outcome"] == "boundary")
    if arm["outcome"] == "boundary":
        assert last["boundary_sides"] == ["north"]
    if arm["outcome"] == "timeout":
        assert len(rows) == root["cap"]
    low, high = (np.array(root["field_xy_m"][key]) for key in ("lower", "upper"))
    inside = ((rows[:, 2:4] >= low) & (rows[:, 2:4] <= high)).all(axis=1)
    assert inside[:-1].all() and bool(inside[-1]) != bool(last["boundary_sides"])
    with np.load(files[1], allow_pickle=False) as data:
        packets, commands, starts = (data[k] for k in ("packets", "commands", "start_steps"))
    assert packets.shape == (len(commands), 120) and commands.shape == (len(starts), 2)
    assert len(starts) == account["attempted_holds"] and len(starts) <= 347
    assert packets.dtype == commands.dtype == np.dtype("<f4")
    assert np.isfinite(packets).all() and np.isfinite(commands).all()
    assert ((packets[:, :48] >= 0) & (packets[:, :48] <= 1)).all()
    np.testing.assert_array_equal(starts, np.arange(len(commands)) * 100)
    np.testing.assert_array_equal(packets[1:, 117:119], commands[:-1])
    assert 1 <= len(rows) - starts[-1] <= 100
    assert runner.core.sha(packets[0].tobytes()) == attempt["reset"]["initial120_sha256"]
    return rows, packets, commands, starts.tolist(), attempt["reset"]


def scan(pose, packet, obstacles, obstacle, audit, engine):
    rays = [row for row in ray_readback(packet, pose, obstacles, engine, audit)
            if abs(row["bearing_deg"]) <= 90]
    hits = [row for row in rays if row["verified"] and row["predicted_surface"] == obstacle]
    unknown = sum(not row["verified"] for row in rays)
    nearest = min(rays, key=lambda row: (row["measured_m"], row["ray"]))
    return dict(early_seen=bool(hits), unknown_beams=unknown, early_beams=[r["ray"] for r in hits],
                nearest_m=rounded(nearest["measured_m"]),
                nearest_surface=nearest["predicted_surface"] if nearest["verified"] else None)


def measure(folder, arm, root, obstacles, obstacle, audit, engine, guard):
    rows, packets, commands, starts, reset = load_arm(folder, arm, root, guard)
    positions = np.vstack((root["start"], rows[:, 2:4]))
    offsets = np.asarray(root["goal"]) - positions
    dx, dy = offsets.T
    qw, qx, qy, qz = rows[:, 5:9].T
    if audit:
        distance = np.array([math.hypot(x, y) for x, y in offsets])
        yaw = [math.atan2(2*(w*z+x*y), w*w+x*x-y*y-z*z)
               for w, x, y, z in rows[:, 5:9]]
        events = reapproach.scalar_events(distance, .15)
    else:
        distance = np.hypot(dx, dy)
        yaw = np.arctan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))
        events = reapproach.vector_events(distance, .15)
    yaw = np.r_[root["start_yaw_rad"], yaw]
    bearing = np.arctan2(dy, dx)
    raw_angle = bearing - yaw
    heading_error = np.arctan2(np.sin(raw_angle), np.cos(raw_angle))
    chord = offsets[0] / distance[0]
    lateral = (positions - positions[0]) @ [-chord[1], chord[0]]
    forward = np.array([math.cos(yaw[0]), math.sin(yaw[0])])
    shape = obstacles[obstacle]
    reach = float(np.abs(forward) @ shape["size"][:2]) if shape["kind"] == "box" else shape["size"][0]
    exit_step = first((positions - shape["position"][:2]) @ forward >= reach)
    poses = np.column_stack((positions, yaw))
    scans = []
    for i, step in enumerate(starts):
        guard()
        scans.append(scan(poses[step], packets[i], obstacles, obstacle, audit, engine))
    last_echo = max((i for i, obs in enumerate(scans) if obs["early_seen"]), default=None)
    gone = None
    if last_echo is not None and last_echo + 4 < len(scans):
        tests = scans[last_echo + 1:last_echo + 5]
        if all(not obs["unknown_beams"] for obs in tests):
            gone = starts[last_echo + 1]

    def stamp(step):
        if step is None:
            return None
        step = int(step)
        previous = max(0, step - 100)
        motion = positions[step] - positions[previous]
        course = None if math.hypot(*motion) <= 1e-6 else math.remainder(
            float(bearing[step]) - math.atan2(motion[1], motion[0]), math.tau)
        held = max(0, bisect_left(starts, step) - 1)
        packet = bisect_right(starts, step) - 1
        return dict(step=step, distance_m=rounded(distance[step]),
                    nose_deg=rounded(math.degrees(heading_error[step])),
                    course_deg=None if course is None else rounded(math.degrees(course)),
                    lateral_m=rounded(lateral[step]), approach_100_m=rounded(distance[previous]-distance[step]),
                    command_issue_step=starts[held], drive_steer=commands[held].tolist(),
                    observation_step=starts[packet], observation=scans[packet])

    near = events["near"]
    closest = int(np.argmin(distance))
    ahead, impaired, worst = None, None, None
    if near is not None:
        behind = first(np.abs(heading_error) >= math.pi / 2, near)
        changes = distance[near + 500:] - distance[near:-500] if len(distance)-near > 500 else np.array([])
        worst = rounded(np.max(changes)) if changes.size else None
        never_recovered = events["departure"] is not None and events["return_to_minimum"] is None
        ahead = bool(behind is None and events["departure"] is None
                     and (np.all(changes < 0.) if changes.size else arm["outcome"] == "arrival"))
        no_progress = behind is not None and behind+500 < len(distance) and distance[behind+500] >= distance[behind]
        impaired = bool(no_progress or never_recovered)
    metre = first(distance <= 1.)
    gain = None if metre is None or metre + 500 >= len(distance) else float(distance[metre]-distance[metre+500])
    moments = dict(exit_plane=exit_step, last_early_echo=None if last_echo is None else starts[last_echo],
                   four_echo_absent=gone, entry_2m=first(distance <= 2.), entry_1m=metre,
                   closest=closest, terminal=len(rows), **events)
    return dict(outcome=arm["outcome"], steps=len(rows), packets=len(starts),
                unknown_beams=sum(obs["unknown_beams"] for obs in scans),
                sustained_approach=ahead, impaired_approach=impaired,
                worst_near_1s_change_m=worst, one_metre_1s_gain_m=None if gain is None else rounded(gain),
                events={key: stamp(value) for key, value in moments.items()}), reset


def solve(auth, role):
    progress = driver.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"] - 4, audit=True)
    audit = role == "audit"
    engine = None
    if not audit:
        import mujoco as engine
    results = []
    steps, packets = 0, 0
    for (key, obstacle), expected in zip(SOURCES, EXPECTED, strict=True):
        root = driver.read(ROOT / driver.DOC / key / "ROOT.json")
        assert root["split"] == "training_only"
        endpoint = ROOT / driver.RUN / (key + "_endpoints")
        summary = driver.read(endpoint / "main_result.json")
        assert summary == driver.read(endpoint / "audit_result.json") and summary["root"] == root["id"]
        assert tuple(arm["outcome"] for arm in summary["arms"]) == expected
        obstacles = driver.read(ATLAS / (role + "_result.json"))["obstacles"]
        assert len(obstacles) == 21
        if "obstacles" in root:
            moves = {name: shape["xy"] for name, shape in root["obstacles"].items()}
        else:
            moves = {root["obstacle"]: root["obstacle_xy"]}
        for name, xy in moves.items():
            obstacles[name]["position"][:2] = xy
        arms = []
        identities = []
        for index, (folder, arm) in enumerate(zip(("main", "audit"), summary["arms"], strict=True)):
            assert arm["weight"] == index
            report, reset = measure(endpoint / folder, arm, root, obstacles, obstacle, audit, engine, guard)
            steps += report["steps"]
            packets += report["packets"]
            arms.append(report)
            identities.append(reset)
        assert identities[0] == identities[1]
        left, right = arms
        direction = next((label for label, better, worse in (("T501", left, right), ("T786", right, left))
                          if better["sustained_approach"] and worse["impaired_approach"]), None)
        best = rounded(left["events"]["closest"]["distance_m"]-right["events"]["closest"]["distance_m"])
        gains = [arm["one_metre_1s_gain_m"] for arm in arms]
        net = rounded(gains[1]-gains[0]) if None not in gains else None
        results.append(dict(root=root["id"], obstacle=obstacle, arms=arms, terminal_direction=direction,
                            obstacle_passage_evidence="continuous_full_vehicle_clearance_missing",
                            t786_closest_advantage_m=best, t786_1s_net_advantage_m=net,
                            dual_5cm_ranking_hint=net is not None and min(best, net) >= .05))
    assert steps <= auth["max_archived_steps"] and packets <= auth["max_archived_packets"]
    guard()
    return dict(state="STAGE_FIVE_PAIR_APPROACH_ARCHIVES_AUDITED", results=results,
                archived_steps=steps, archived_packets=packets, native_initializations=0, native=0,
                native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)


def register():
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    inputs = {ENTRY, DOC / "PROTOCOL.md"}
    for key, _ in SOURCES:
        root = ROOT / driver.DOC / key / "ROOT.json"
        inputs.add(root)
        label = key + "_endpoints"
        doc, run = ROOT / driver.DOC / label, ROOT / driver.RUN / label
        index, receipt, execution = (doc / name for name in
                                    ("RESTORE_INDEX.json", "BACKUP_READBACK_RECEIPT.json", "EXECUTION.json"))
        inputs.update((index, receipt, execution))
        assert driver.read(execution)["state"] == "INDEPENDENT_AUDIT_PASS"
        proof = driver.read(receipt)
        assert proof["state"] == driver.VERIFIED
        assert driver.file_sha(index) == proof["restore_index"]["sha256"]
        members = {row["path"]: row["sha256"] for row in driver.read(index)["members"]}
        originals = [run / (role + "_result.json") for role in ("main", "audit")]
        originals.extend(run / role / name for role in ("main", "audit")
                         for name in ("ATTEMPT.json", "ACCOUNT.json", "physics.f64", "commands.npz"))
        for path in originals:
            assert driver.file_sha(path) == members[str(path.relative_to(ROOT))], path
        inputs.update(originals)
    inputs.update(ATLAS / (role + "_result.json") for role in ("main", "audit"))
    inputs.update(ENTRY.with_name(name + ".py") for name in (
        "memory_weighted_goal_reapproach_archive_screen", "memory_weighted_northeast_cluster_zero_step",
        "memory_weighted_north_suffix_ray_transition", "memory_weighted_parallel_stage_pause",
        "memory_weighted_vehicle_envelope", "memory_weighted_southwest_apron_driver",
        "memory_weighted_block_readback", "supervise_model_validation", "three_arm_backup",
    ))
    hashes = {str(path.relative_to(ROOT)): driver.file_sha(path) for path in sorted(inputs)}
    unit = "stage-memory-weighted-five-pair-approach-audit"
    now = time.time()
    auth = dict(state="REGISTERED_STAGE_FIVE_PAIR_APPROACH_AUDIT", unit=unit + ".service",
                role_cpus={"main": 14, "audit": 15}, start_epoch=now, scout_wait_stop_epoch=now+120,
                stop_epoch=now+240, role_limit_s=85, run_bytes_max=2*2**20, max_file_bytes=192*2**10,
                max_archived_steps=180000, max_archived_packets=1800, max_native=0, max_physics=0,
                max_model_calls=0, max_optimizer_steps=0, transport_admission_limit_s=40,
                transport_limit_s=150, inputs_sha256=hashes)
    driver.write(DOC / "AUTHORIZATION.json", auth)
    driver.launch(unit, "14-15", 245, (ENTRY, "supervise"), DOC / "LAUNCH.json")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    if mode == "register":
        register()
    else:
        auth = driver.read(DOC / "AUTHORIZATION.json")
        with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY):
            if mode == "supervise":
                with pause_on_overlap(runner, RUN):
                    runner.supervise(auth)
            else:
                assert mode in auth["role_cpus"]
                runner.core.write(RUN / (mode + "_result.json"), solve(auth, mode))
