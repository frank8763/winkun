"""Explain the timing of two archived east-boundary failures without native execution."""

from copy import deepcopy
import hashlib
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_goal_reapproach_archive_screen as approach
import memory_weighted_vehicle_envelope as runner
from memory_weighted_northeast_cluster_zero_step import ray_readback
from memory_weighted_north_suffix_ray_transition import ANGLES, MAX_RANGE, ray_cylinder
from memory_weighted_parallel_stage_pause import pause_on_overlap

core = runner.core
DOC = runner.DOC.with_name("east_apron_southbound_post_release_diagnostic")
RUN = runner.RUN.with_name(DOC.name)


def read(folder, expected, root, identity, weight):
    attempt = core.read(folder / "ATTEMPT.json")
    account = core.read(folder / "ACCOUNT.json")
    assert attempt["reset"] == identity and attempt["weight"] == weight
    assert attempt["physics_row_size"] == 20 and attempt["cap"] == root["cap"]
    assert attempt["posture_columns"] == [*range(7), *range(13, 20)]
    assert identity["goal_xy"] == root["goal"] and identity["native_steps"] == 0
    np.testing.assert_allclose(identity["actual_execution_pose"], [*root["start"], root["start_yaw_rad"]],
                               rtol=0, atol=1e-12)
    rows = np.fromfile(folder / "physics.f64", dtype="<f8").reshape(-1, 20)
    assert len(rows) == account["physics"] == expected <= root["cap"]
    assert np.isfinite(rows).all() and not rows[:, 16:].any()
    np.testing.assert_array_equal(rows[:, 0], np.arange(1, expected + 1))
    np.testing.assert_allclose(rows[:, 1], rows[:, 0] * .002, rtol=0, atol=1e-8)
    lo = np.array(root["field_xy_m"]["lower"])
    hi = np.array(root["field_xy_m"]["upper"])
    assert np.all(rows[:-1, 2:4] >= lo) and np.all(rows[:-1, 2:4] <= hi)
    assert rows[-1, 2] > hi[0] and lo[1] <= rows[-1, 3] <= hi[1]
    assert account["last_step"] == dict(step=expected, domain=[], boundary_sides=["east"],
                                        contact_disagrees=False, raw_collision=False,
                                        raw_arrival=False, raw_timeout=False)
    with np.load(folder / "commands.npz", allow_pickle=False) as archive:
        packets, commands, starts, holds = (archive[k] for k in
                                            ("packets", "commands", "start_steps", "completed_hold_hashes"))
    count = account["attempted_holds"]
    assert packets.shape == (count, 120) and commands.shape == (count, 2)
    assert holds.shape == (count - 1, 32) and account["completed_holds"] == count - 1
    assert packets.dtype == commands.dtype == np.dtype("<f4")
    assert np.isfinite(packets).all() and np.isfinite(commands).all()
    assert np.all((0 <= packets[:, :48]) & (packets[:, :48] <= 1))
    assert 1 <= expected - starts[-1] <= 100
    np.testing.assert_array_equal(starts, np.arange(count) * 100)
    np.testing.assert_array_equal(packets[1:, 117:119], commands[:-1])
    assert hashlib.sha256(packets[0].tobytes()).hexdigest() == identity["initial120_sha256"]
    return rows, packets, commands, starts


def body_yaw(row):
    qw, qx, qy, qz = map(float, row[5:9])
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def echo_packets(poses, packets, obstacles, post, audit, engine, guard):
    summaries = []
    center, size = (obstacles[post][key] for key in ("position", "size"))
    for pose, packet in zip(poses, packets, strict=True):
        guard()
        rows = ray_readback(packet, pose, obstacles, engine, audit)
        beams = [r["ray"] for r in rows if r["verified"] and r["predicted_surface"] == post]
        unknown = [r["ray"] for r in rows if not r["verified"]]
        state = "seen" if beams else "unknown" if unknown else "absent"
        x, y, yaw = pose
        origin = (x + .48 * math.cos(yaw), y + .48 * math.sin(yaw), .36)
        intersecting = []
        for index, relative_bearing in enumerate(ANGLES):
            angle = yaw + float(relative_bearing)
            direction = (math.cos(angle), math.sin(angle), 0.)
            direct = ray_cylinder(origin, direction, center, size)
            if 0. <= direct < MAX_RANGE:
                intersecting.append(index)
        assert set(beams) <= set(intersecting)
        summaries.append(dict(state=state, verified_post_beams=beams, unknown_beams=unknown,
                              direct_post_intersections=intersecting,
                              post_ranges_m=[round(rows[b]["measured_m"], 6) for b in beams],
                              nearest_observed_m=round(float(packet[:48].min()) * 6., 6)))
    return summaries


def inspect(archive, root, obstacles, audit, engine, guard, separation, delta):
    rows, packets, commands, starts = archive
    reset = [*root["start"], root["start_yaw_rad"]]
    poses = np.vstack((reset, [(r[2], r[3], body_yaw(r)) for r in rows]))
    offsets = np.asarray(root["goal"]) - poses[:, :2]
    if audit:
        distance = np.array([math.hypot(x, y) for x, y in offsets])
        events = approach.scalar_events(distance, delta)
        nearest = min(range(len(distance)), key=distance.__getitem__)
    else:
        distance = np.hypot(offsets[:, 0], offsets[:, 1])
        events = approach.vector_events(distance, delta)
        nearest = int(distance.argmin())
    scans = echo_packets(poses[starts], packets, obstacles, root["obstacle"], audit, engine, guard)

    def stamp(step):
        if step is None:
            return None
        step = int(step)
        # On an exact next hold boundary, the command that produced the state is the preceding one.
        held = max(0, int(starts.searchsorted(step, side="left")) - 1)
        scan = int(starts.searchsorted(step, side="right")) - 1
        bearing = math.remainder(math.atan2(*offsets[step, ::-1]) - poses[step, 2], math.tau)
        prior = max(0, step - 100)
        return dict(step=step, time_s=round(step * .002, 6), distance_m=round(float(distance[step]), 6),
                    previous_100_steps_distance_change_m=round(float(distance[step] - distance[prior]), 6),
                    target_bearing_deg=round(math.degrees(bearing), 5), xy=poses[step, :2].round(6).tolist(),
                    actual_hold_start=int(starts[held]), actual_command=commands[held].tolist(),
                    latest_packet_step=int(starts[scan]), packet_command=commands[scan].tolist(), echo=scans[scan])

    changes = [i for i, pair in enumerate(zip(scans, scans[1:]), 1) if pair[0]["state"] != pair[1]["state"]]
    seen = [i for i, scan in enumerate(scans) if scan["state"] == "seen"]
    losses = [i for i in changes if [s["state"] for s in scans[i-1:i+1]] == ["seen", "absent"]]
    after = int(starts.searchsorted(separation, side="left"))
    return dict(outcome="east_boundary", steps=len(rows),
                events={name: stamp(step) for name, step in
                        dict(events, nearest=nearest, terminal=len(rows)).items()},
                separation_bracket=[stamp(starts[after - 1]), stamp(starts[after])],
                first_loss=[stamp(starts[i]) for i in (losses[0]-1, losses[0])] if losses else None,
                last_seen=stamp(starts[seen[-1]]) if seen else None,
                echo_transitions=[dict(step=int(starts[i]), state=scans[i]["state"]) for i in changes],
                packets=len(scans), unknown_packets=sum(bool(scan["unknown_beams"]) for scan in scans),
                unknown_beams=sum(len(scan["unknown_beams"]) for scan in scans),
                unknown_at_steps=[int(step) for step, scan in zip(starts, scans, strict=True)
                                  if scan["unknown_beams"]])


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
    root = core.read(core.ROOT / auth["root_file"])
    assert root["id"] == auth["root_id"] and root["split"] == "training_only"
    zero = core.read(core.ROOT / auth["zero_step"][role])
    assert zero["qualified"] and zero["early_post_return"]["ray"] == 12
    obstacles = deepcopy(core.read(core.ROOT / auth["geometry"][role])["obstacles"])
    assert len(obstacles) == 21 and obstacles[root["obstacle"]]["kind"] == "cylinder"
    obstacles[root["obstacle"]]["position"][:2] = root["obstacle_xy"]
    records = [read(core.ROOT / arm["path"], arm["steps"], root, zero["reset"], arm["weight"])
               for arm in auth["arms"]]
    assert sum(len(r[0]) for r in records) == 66673 and sum(len(r[1]) for r in records) == 667
    (left, left_packets, left_commands, _), (right, right_packets, right_commands, _) = records
    np.testing.assert_array_equal(left_packets[0], right_packets[0])
    assert not np.array_equal(left_commands[0], right_commands[0])
    offsets = left[:len(right), 2:4] - right[:, 2:4]
    if audit:
        separation = next(i for i, (x, y) in enumerate(offsets, 1) if math.hypot(x, y) >= .05)
    else:
        separation = int(np.flatnonzero(np.hypot(*offsets.T) >= .05)[0]) + 1
    assert separation == auth["first_separation_step"]
    arms = {arm["branch"]: inspect(record, root, obstacles, audit, engine, guard, separation,
                                  auth["departure_m"])
            for arm, record in zip(auth["arms"], records, strict=True)}
    assert all(r["packets"] > 32 for r in arms.values())
    guard()
    return dict(state="STAGE_EAST_SINGLE_POST_RELEASE_ARCHIVE_AUDITED", separation_step=separation,
                first_distinct_action_decision=0, arms=arms, native_initializations=0, native=0,
                native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            with pause_on_overlap(runner, RUN):
                runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
