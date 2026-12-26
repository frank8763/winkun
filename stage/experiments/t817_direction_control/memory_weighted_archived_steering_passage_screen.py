"""Audit complete archive passages and distinguish wheel state from control."""

import math
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_archived_box_clearance_tightening as tight
import memory_weighted_post_gate_archive_evidence as paired

driver, runner, prior = tight.driver, tight.runner, tight.prior
ROOT, ENTRY = driver.ROOT, Path(__file__).resolve()
KEY = "archived_steering_passage_screen"
DOC, RUN = ROOT / driver.DOC / KEY, ROOT / driver.RUN / KEY
NORTH = "north_inner_southbound"
SOURCES = (
    (NORTH, ("collision", "collision"), "north_inner_southbound_contacts"),
    ("east_extension_alternating_cylinders", ("collision", "collision"), "east_extension_contact_geometry"),
    ("northeast_reentry_two_post", ("timeout", "collision"), "northeast_reentry_deviation_recovery"),
    ("northwest_corner_box_departure", ("timeout", "timeout"), None),
)
ROLES = ("main", "audit")


def sparse(folder, arm, root, guard):
    guard()
    attempt = driver.read(folder / "ATTEMPT.json")
    account = driver.read(folder / "ACCOUNT.json")
    assert attempt["posture_columns"] == [*range(7), *range(13, 20)]
    assert attempt["physics_row_size"] == 20 and attempt["weight"] == arm["weight"]
    identity = attempt["reset"]
    assert identity["native_steps"] == 0 and identity["goal_xy"] == root["goal"]
    np.testing.assert_allclose(identity["actual_execution_pose"],
                               [*root["start"], root["start_yaw_rad"]], rtol=0., atol=1e-12)
    physics, commands = folder / "physics.f64", folder / "commands.npz"
    assert driver.file_sha(physics) == arm["telemetry_sha256"]
    assert driver.file_sha(commands) == arm["commands_sha256"]
    rows = np.fromfile(physics, dtype="<f8").reshape(-1, 20)
    steps = len(rows)
    assert steps == account["physics"] == arm["physics"] <= attempt["cap"] == root["cap"]
    assert steps == root["cap"] or arm["outcome"] == "collision"
    final = account["last_step"]
    assert final == arm["last_step"] and final["step"] == steps
    assert not (final["domain"] or final["boundary_sides"] or final["contact_disagrees"] or final["raw_arrival"])
    assert [final["raw_collision"], final["raw_timeout"]] == [arm["outcome"] == "collision", arm["outcome"] == "timeout"]
    with np.load(commands, allow_pickle=False) as data:
        packets, actions, starts = (data[name] for name in ("packets", "commands", "start_steps"))
    assert len(packets) == len(starts) == account["attempted_holds"]
    assert runner.core.sha(packets[0].tobytes()) == identity["initial120_sha256"]
    for low, high in zip(np.asarray(root["field_xy_m"]["lower"]), np.asarray(root["field_xy_m"]["upper"]), strict=True):
        assert high > low
    inside = (rows[:, 2:4] >= root["field_xy_m"]["lower"]) & (rows[:, 2:4] <= root["field_xy_m"]["upper"])
    assert inside.all()
    return rows, packets, actions, starts, identity


def full(folder, arm, root, telemetry):
    path = folder / "physics.f64"
    config = driver.read(folder / "ATTEMPT.json")
    complete = driver.read(folder / "COMPLETE.json")
    assert config["nq"] == 20 and config["qvel_columns"] == list(range(12, 19)) and config["weight"] == arm["weight"]
    assert driver.file_sha(path) == telemetry["telemetry_sha256"]
    raw = np.fromfile(path, dtype="<f8").reshape(-1, 28)
    qpos = raw[:, 1:21]
    steps = arm["physics"]
    assert len(raw) == telemetry["samples"] == steps + 1 and np.isfinite(raw).all()
    assert complete["steps"] == steps and complete["telemetry_bytes"] == raw.nbytes
    episode = folder.parent / f"{root['id']}_{int(arm['weight'])}.npz"
    assert driver.file_sha(episode) == arm["file_sha256"]
    with np.load(episode, allow_pickle=False) as data:
        packets, actions, counts = (data[name] for name in ("states", "actions", "native_counts"))
        assert counts.sum() == steps and data["goal"].tolist() == root["goal"]
        np.testing.assert_allclose(qpos[np.cumsum(counts), :2], data["next_poses"][:, :2], rtol=0., atol=1e-10)
        identity = (str(data["scene"]), tuple(data["initial_native_integration"]),
                    runner.core.sha(packets[0].tobytes()))
    np.testing.assert_allclose(qpos[0, :2], root["start"], rtol=0., atol=1e-10)
    assert arm["contact"] and not (arm["reached"] or arm["timeout"] or arm["boundary"])
    rows = np.zeros((steps, 20))
    rows[:, 0] = np.arange(1, steps+1)
    rows[:, 1] = raw[1:, 0]
    rows[:, 2:16] = qpos[1:, [*range(7), *range(13, 20)]]
    rows[-1, 16:] = [1., 0., 0., 1.]
    return (rows, packets, actions, np.r_[0, np.cumsum(counts[:-1])], identity), qpos


def wheel_face(qpos, topology, shape, audit):
    theta = tight.rotations(qpos[:, 3:7], audit)
    wall = shape["position"][0] + shape["size"][0]
    joints = topology["joints"]
    assert [j["id"] for j in joints] == list(range(14))
    assert [j["type"] for j in joints] == [0] + [3] * 13
    wheels = []
    for gid, joint in ((25, 1), (27, 3)):
        geom, = [item for item in topology["geometries"] if item["id"] == gid]
        assert geom["type"] == 5 and geom["ancestor_joints"] == [joint, joint + 1]
        assert joints[joint]["axis_body"] == [0., 0., 1.] and joints[joint+1]["axis_body"] == [0., 1., 0.]
        local_center = geom["center_body_m"]
        assert local_center == joints[joint]["anchor_body_m"] == joints[joint+1]["anchor_body_m"]
        steer, spin = qpos[:, 6+joint], qpos[:, 7+joint]
        x, y, z = geom["axes_body"][2]
        spin_x, spin_z = x*np.cos(spin)+z*np.sin(spin), z*np.cos(spin)-x*np.sin(spin)
        local = np.column_stack((spin_x*np.cos(steer)-y*np.sin(steer),
                                 spin_x*np.sin(steer)+y*np.cos(steer), spin_z))
        axis = np.einsum("nij,nj->ni", theta, local)
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        a = abs(axis[:, 0])
        radial = np.hypot(axis[:, 1], axis[:, 2]) if audit else np.sqrt(np.maximum(1.-a*a, 0.))
        radius, half_axle = geom["size_m"][:2]
        width = radius*radial + half_axle*a
        center_x = qpos[:, 0] + theta[:, 0, :] @ local_center
        gap = center_x - width - wall
        saved = math.hypot(radius, half_axle) - width
        degrees = np.degrees(steer)
        stations = []
        for y_station in (3.25, 2.75, 2.50):
            step = prior.first(qpos[:, 1] <= y_station)
            stations.append(dict(y_m=y_station, step=step,
                                 steer_deg=None if step is None else prior.rounded(degrees[step]),
                                 gap_m=None if step is None else prior.rounded(gap[step]),
                                 sphere_overreach_m=None if step is None else prior.rounded(saved[step])))
        wheels.append(dict(geometry=gid, actual_steer_range_deg=[prior.rounded(degrees.min()), prior.rounded(degrees.max())],
                           max_sphere_overreach_m=prior.rounded(saved.max()),
                           terminal_steer_deg=prior.rounded(degrees[-1]), terminal_face_gap_m=prior.rounded(gap[-1]),
                           stations=stations))
    return wheels


def contact_records(key, archived):
    if key == NORTH:
        return [dict(source="reconstructed", objects=sorted({p["obstacle_name"] for p in row["contact_snapshots"][-1]["pairs"]}),
                     pieces=sorted({p["vehicle_geom"] for p in row["contact_snapshots"][-1]["pairs"]}))
                for row in archived["rows"]]
    if key == SOURCES[1][0]:
        return [dict(source="reconstructed", objects=item["terminal"]["scratch_threshold_obstacles"],
                     pieces=sorted(p["robot_id"] for p in item["terminal"]["recomputed_contacts"] if p["threshold_pass"]))
                for item in archived["arms"]]
    if key == SOURCES[2][0]:
        assert all(row["directly_recorded_collision_object"] is None for row in archived["outcomes"])
        return [dict(source="unresolved" if row["outcome"] == "collision" else "no_contact", objects=[],
                     possible=[item["name"] for item in row["terminal_conditional_candidates"]])
                for row in archived["outcomes"]]
    return [dict(source="no_contact", objects=[]) for _ in ROLES]


def actual_obstacles(root, key, atlas):
    if key == NORTH:
        name = "real_rect_obs_0"
        moves = [(name, atlas[name]["position"][:2])]
    elif "posts" in root:
        moves = [(item["name"], item["xy"]) for item in root["posts"]]
    else:
        moves = [(root["obstacle"], root["obstacle_xy"])]
    start = np.asarray(root["start"])
    forward = np.asarray(root["goal"]) - start
    left = np.array([-forward[1], forward[0]])
    fields = {}
    for name, xy in moves:
        offset = float((np.asarray(xy)-start) @ left)
        assert offset != 0.
        fields[name] = dict(xy=xy, side=1 if offset > 0 else -1)
    return fields


def checked_log(record, outcome):
    rows, packets, actions, starts, _ = record
    assert np.isfinite(rows).all() and not rows[:-1, 16:].any()
    collision = int(outcome == "collision")
    assert rows[-1, 16:].tolist() == [collision, 0, 1-collision, collision]
    np.testing.assert_array_equal(rows[:, 0], np.arange(1, len(rows)+1))
    np.testing.assert_allclose(rows[:, 1], rows[:, 0] * .002, rtol=0., atol=1e-8)
    np.testing.assert_allclose(np.linalg.norm(rows[:, 5:9], axis=1), 1., rtol=0., atol=1e-8)
    assert actions.shape == (len(packets), 2) and packets.shape == (len(starts), 120)
    assert np.isfinite(packets).all() and np.isfinite(actions).all()
    np.testing.assert_array_equal(starts, np.arange(len(starts))*100)
    np.testing.assert_array_equal(packets[1:, 117:119], actions[:-1])
    assert 1 <= len(rows) - starts[-1] <= 100
    return rows, packets, actions, starts.tolist(), record[-1]


def passage_direction(first, second, outcome_a, outcome_b, contact_a, contact_b, name):
    a, b = first["clearance_interval_m"], second["clearance_interval_m"]
    difference = None
    direction = None
    if a is not None and b is not None:
        difference = [prior.rounded(b[0] - a[1]), prior.rounded(b[1] - a[0])]
        direction = "T786" if difference[0] > 0 else "T501" if difference[1] < 0 else None
    elif all(passage["entered"] is not None and passage["entered"]["step"] > 0
             for passage in (first, second)):
        for label, passed, stopped, outcome, contact in (
            ("T501", first, second, outcome_b, contact_b), ("T786", second, first, outcome_a, contact_a),
        ):
            if (passed["clearance_interval_m"] is not None and stopped["exited"] is None
                    and stopped["clearance_missing_reason"] == "missing_passage_boundary"):
                if outcome == "timeout" or (contact["objects"] == [name] and outcome == "collision"):
                    direction = label
    return dict(obstacle=name, direction=direction, difference_m=difference)


def solve(auth, role):
    state = driver.read(RUN / "PROGRESS.json")
    assert os.getppid() == state["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(state["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    engine = None
    if not audit:
        import mujoco as engine
    atlas = driver.read(ROOT / auth["geometry"][role])["obstacles"]
    topology = driver.read(ROOT / auth["topology"][role])
    height = driver.read(ROOT / auth["height_domain"][role])
    west_lo, west_hi = paired.vehicle.body_bounds(auth, role, audit)
    chassis, = [geom for geom in topology["geometries"] if geom["name"] == "chassis_collision"]
    corners = np.asarray([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * chassis["size_m"]
    reports, steps, packets_count = [], 0, 0
    for key, outcomes, diagnostic in SOURCES:
        endpoint = key + "_endpoints"
        path = ROOT / driver.RUN / endpoint
        root_dir = endpoint if key == NORTH else key
        root = driver.read(ROOT / driver.DOC / root_dir / "ROOT.json")
        assert root["split"] == "training_only"
        summary = driver.read(path / f"{role}_result.json")
        arms = summary["outcomes"]["endpoints"] if key == NORTH else summary["arms"]
        archived = None if diagnostic is None else driver.read(ROOT / driver.RUN / diagnostic / f"{role}_result.json")
        contacts = contact_records(key, archived)
        obstacles = {name: dict(atlas_item) for name, atlas_item in atlas.items()}
        root["obstacles"] = actual_obstacles(root, key, atlas)
        for name, item in root["obstacles"].items():
            obstacles[name]["position"] = [*item["xy"], atlas[name]["position"][2]]
        measurements, resets = [], []
        for i, (arm, outcome, source_role) in enumerate(zip(arms, outcomes, ROLES, strict=True)):
            guard()
            assert arm["weight"] == i
            folder = path / source_role
            wheel = None
            if key == NORTH:
                record, qpos = full(folder, arm, root, summary["telemetry"][i])
                wheel = wheel_face(qpos, topology, obstacles["real_rect_obs_0"], audit)
                arm = dict(arm, outcome=outcome)
            else:
                assert arm["outcome"] == outcome and summary["root"] == root["id"]
                record = sparse(folder, arm, root, guard)
            record = checked_log(record, outcome)
            # Reuse the same offline approach, passage and original-ray rules as the last screen.
            with patch.object(prior, "load_arm", return_value=record):
                result, reset = paired.measure(folder, arm, root, obstacles, (-west_hi, -west_lo),
                                               corners, height, audit, engine, guard)
            if outcome == "collision":
                for passage in result["passages"].values():
                    if passage["exited"] is not None and passage["exited"]["step"] == result["steps"]:
                        passage.update(clearance_interval_m=None, clearance_missing_reason="contact_at_exit")
            result.update(actual_front_wheels=wheel, archived_contact=contacts[i])
            measurements.append(result)
            resets.append(reset)
            steps += result["steps"]
            packets_count += result["packets"]
        assert resets[0] == resets[1]
        first, second = measurements
        directions = [passage_direction(first["passages"][name], second["passages"][name], *outcomes, *contacts, name)
                      for name in root["obstacles"]]
        terminal = next((label for label, a, b in (("T501", first, second), ("T786", second, first))
                         if a["sustained_approach"] and b["impaired_approach"]), None)
        gains = [item["one_metre_1s_gain_m"] for item in measurements]
        closest = prior.rounded(first["events"]["closest"]["distance_m"] - second["events"]["closest"]["distance_m"])
        gain = None if None in gains else prior.rounded(gains[1]-gains[0])
        reports.append(dict(root=root["id"], arms=measurements, passages=directions, terminal_direction=terminal,
                            t786_closest_advantage_m=closest, t786_one_second_advantage_m=gain,
                            dual_5cm_ranking_hint=gain is not None and min(gain, closest) >= .05))
    assert steps == auth["max_archived_steps"] and packets_count <= auth["max_archived_packets"]
    return dict(state="STAGE_ARCHIVED_STEERING_PASSAGE_SCREEN_AUDITED", pairs=reports,
                archived_steps=steps, archived_packets=packets_count,
                directional_pair_count=sum(bool(row["terminal_direction"] or any(
                    passage["direction"] for passage in row["passages"])) for row in reports),
                native_initializations=0, native=0, native_physics_steps=0, model_calls=0,
                optimizer_steps=0, sampling_calls=0, acceptance=0)


def register():
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    active = subprocess.check_output(["systemctl", "--user", "list-units", "stage-*.service",
                                      "--state=active,activating,deactivating", "--no-legend"], text=True)
    assert not active.strip()
    inputs = {}

    def lock(path, sha=None):
        path = ROOT / path
        assert not any(task in str(path) for task in ("dev_task6_00", "dev_task6_23", "dev_task6_21"))
        digest = driver.file_sha(path)
        assert sha is None or digest == sha, path
        inputs[str(path.relative_to(ROOT))] = digest

    def archive(key, paths):
        folder = driver.DOC / key
        receipt, index = folder / "BACKUP_READBACK_RECEIPT.json", folder / "RESTORE_INDEX.json"
        report = driver.read(receipt)
        assert report["state"] == driver.VERIFIED
        lock(index, report["restore_index"]["sha256"])
        lock(receipt)
        membership = {member["path"]: member["sha256"] for member in driver.read(index)["members"]}
        for path in paths:
            lock(path, membership[str(path)])

    fields = {field: {role: str(driver.RUN / key / f"{role}_result.json") for role in ROLES}
              for field, key in tight.old.MODELS.items()}
    for field, key in tight.old.MODELS.items():
        archive(key, list(map(Path, fields[field].values())))
    for key, _, diagnostic in SOURCES:
        endpoint = key + "_endpoints"
        path = driver.RUN / endpoint
        paths = [path / f"{role}_result.json" for role in ROLES]
        names = ("ATTEMPT.json", "COMPLETE.json", "physics.f64") if key == NORTH else (
            "ATTEMPT.json", "ACCOUNT.json", "physics.f64", "commands.npz")
        paths.extend(path / role / name for role in ROLES for name in names)
        if key == NORTH:
            paths.extend(path / f"train_{key}_{weight}.npz" for weight in (0, 1))
            paths.append(driver.DOC / endpoint / "ROOT.json")
        else:
            root = driver.DOC / key / "ROOT.json"
            lock(root, driver.read(driver.DOC / endpoint / "AUTHORIZATION.json")["inputs_sha256"][str(root)])
        archive(endpoint, paths)
        if diagnostic is not None:
            archive(diagnostic, [driver.RUN / diagnostic / f"{role}_result.json" for role in ROLES])
    for key in (tight.KEY, tight.POST):
        archive(key, [driver.RUN / key / f"{role}_result.json" for role in ROLES])
    lock(DOC / "PROTOCOL.md")
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename is not None:
            path = Path(filename).resolve()
            if path.is_relative_to(ROOT / "stage/experiments") and path.suffix == ".py":
                lock(path)
    for filename in ("memory_weighted_block_readback.py", "three_arm_backup.py"):
        lock(ENTRY.with_name(filename))
    now = time.time()
    unit = "stage-memory-weighted-" + KEY.replace("_", "-")
    auth = dict(state="REGISTERED_STAGE_ARCHIVED_STEERING_PASSAGE_SCREEN", unit=unit+".service",
                role_cpus={"main": 14, "audit": 15}, start_epoch=now, scout_wait_stop_epoch=now+120,
                stop_epoch=now+250, role_limit_s=100, run_bytes_max=2*2**20, max_file_bytes=192*2**10,
                max_archived_steps=186165, max_archived_packets=1880, max_native=0, max_physics=0,
                max_model_calls=0, max_optimizer_steps=0, transport_admission_limit_s=40, transport_limit_s=150,
                inputs_sha256=inputs, **fields)
    driver.write(DOC / "AUTHORIZATION.json", auth)
    driver.launch(unit, "14-15", 255, (ENTRY, "supervise"), DOC / "LAUNCH.json")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    if mode == "register":
        register()
    else:
        authorization = driver.read(DOC / "AUTHORIZATION.json")
        with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY):
            if mode == "supervise":
                with prior.pause_on_overlap(runner, RUN):
                    runner.supervise(authorization)
            else:
                runner.core.write(RUN / (mode + "_result.json"), solve(authorization, mode))
