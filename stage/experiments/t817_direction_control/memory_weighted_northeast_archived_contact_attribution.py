"""Reconstruct two archived terminal states without running either policy."""

import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_archived_steering_passage_screen as screened
import memory_weighted_east_extension_contact_geometry as contacts
import memory_weighted_northeast_reentry_two_post_zero_step as northeast

driver, runner, core = screened.driver, screened.runner, screened.runner.core
ROOT, ENTRY = driver.ROOT, Path(__file__).resolve()
KEY = "northeast_archived_contact_attribution"
DOC, RUN = ROOT / driver.DOC / KEY, ROOT / driver.RUN / KEY
SOURCE = "northeast_reentry_two_post"
ENDPOINT = SOURCE + "_endpoints"
ZERO = SOURCE + "_zero_step_recovery"
CANDIDATES = ("real_circle_obs_5", "real_rect_obs_5")
OUTCOMES = ("timeout", "collision")
POLICIES = ("T501", "T786")
ROLES = ("main", "audit")
POSE_COLUMNS = contacts.POSE_COLUMNS


def inspect_passage(root, rows, packets, starts, departure, atlas, name, audit, engine):
    shape = atlas[name]
    x, y, _ = shape["position"]
    half_width = shape["size"][0]
    north = y + (shape["size"][1] if shape["kind"] == "box" else half_width)
    upstream, downstream = x + half_width + .65, x - half_width
    xy = np.vstack([root["start"], rows[:, 2:4]])
    yaw = np.r_[root["start_yaw_rad"],
                 np.arctan2(2*(rows[:, 5]*rows[:, 8]+rows[:, 6]*rows[:, 7]),
                            1-2*(rows[:, 7]**2+rows[:, 8]**2))]
    assert departure is not None and 0 < departure < len(rows)
    def cross(level, begin):
        if audit:
            return next((i for i in range(begin, len(xy)) if xy[i-1, 0] > level >= xy[i, 0]), None)
        inds = np.flatnonzero((xy[begin-1:-1, 0] > level) & (xy[begin:, 0] <= level))
        return int(inds[0])+begin if inds.size else None

    def report(step):
        if step is None:
            return None
        i = int(np.searchsorted(starts, step, side="right")-1)
        knot = int(starts[i])
        return dict(step=step, x_m=round(float(xy[step, 0]), 6), y_m=round(float(xy[step, 1]), 6),
                    north_offset_m=round(float(xy[step, 1]-north), 6), packet_step=knot,
                    first_returns=screened.prior.scan([*xy[knot], yaw[knot]], packets[i], atlas, name, audit, engine))

    enter = cross(upstream, departure+1)
    leave = None if enter is None else cross(downstream, enter+1)
    last = len(rows) if leave is None else leave
    segment = None if enter is None else xy[enter:last+1, 1]
    same_side = segment is not None and bool(((segment >= north) & (segment <= north+.65)).all())
    return dict(upstream_m=round(upstream, 6), downstream_m=round(downstream, 6),
                north_edge_m=round(north, 6), entered=report(enter), exited=report(leave),
                in_side_band_until_exit_or_end=same_side,
                traversed=bool(same_side and leave is not None and leave < len(rows)))


def measure(auth, role, root, env, atlas, zero, guard, engine):
    audit = role == "audit"
    archive = ROOT / driver.RUN / ENDPOINT
    endpoint = driver.read(archive / f"{role}_result.json")
    earlier = driver.read(ROOT / driver.RUN / "archived_steering_passage_screen" / f"{role}_result.json")
    pair, = [pair for pair in earlier["pairs"] if pair["root"] == root["id"]]
    baseline = driver.read(ROOT / driver.RUN / "northeast_reentry_deviation_recovery" / f"{role}_result.json")
    assert [row["name"] for row in baseline["outcomes"][1]["terminal_conditional_candidates"]] == list(CANDIDATES)
    assert baseline["outcomes"][1]["directly_recorded_collision_object"] is None
    assert endpoint["root"] == root["id"] and endpoint["policies"] == auth["policies"]
    records, total_physics, total_packets = [], 0, 0
    for index, (arm, source, outcome) in enumerate(zip(endpoint["arms"], ROLES, OUTCOMES, strict=True)):
        guard()
        folder = archive / source
        assert arm["outcome"] == outcome and arm["weight"] == index
        raw = screened.sparse(folder, arm, root, guard)
        rows, packets, actions, starts, identity = screened.checked_log(raw, outcome)
        assert identity == zero["reset"] and len(rows) == pair["arms"][index]["steps"]
        path = folder / "complete_episode.npz"
        assert driver.file_sha(path) == arm["complete_sha256"]
        with np.load(path, allow_pickle=False) as arrays:
            assert arrays["scene"].item() == identity["scene_sha256"] and arrays["goal"].tolist() == root["goal"]
            assert core.sha(arrays["initial_native_integration"].tobytes()) == identity["integration_sha256"]
            np.testing.assert_array_equal(arrays["states"], packets)
            np.testing.assert_array_equal(arrays["actions"], actions)
            assert arrays["end_flags"][-1].tolist() == ([0, 0, 1] if outcome == "timeout" else [1, 0, 0])
            end = arrays["final_native_integration"]
        terminal = contacts.contact_witness(env, end, rows[-1], CANDIDATES, engine, audit)
        near_departure = pair["arms"][index]["near_events"]["departure"]["step"]
        checked = {name: inspect_passage(root, rows, packets, starts, near_departure,
                    atlas, name, audit, None if audit else engine) for name in CANDIDATES}
        records.append(dict(policy=POLICIES[index], original_outcome=outcome, steps=len(rows),
                            first_departure_step=near_departure, terminal=terminal, passages=checked))
        total_physics += len(rows)
        total_packets += len(packets)
    timeout, collision = records
    direction = []
    for name in CANDIDATES:
        passed, stopped = timeout["passages"][name], collision["passages"][name]
        if (passed["traversed"] and stopped["in_side_band_until_exit_or_end"]
                and stopped["exited"] is None and collision["terminal"]["scratch_threshold_obstacles"] == [name]):
            direction.append(dict(obstacle=name, supports="T501"))
    assert total_physics == auth["max_archived_steps"] and total_packets <= auth["max_archived_packets"]
    return dict(state="STAGE_NORTHEAST_ARCHIVED_CONTACT_ATTRIBUTION_AUDITED", root=root["id"], arms=records,
                archived_steps=total_physics, archived_packets=total_packets, directional_passages=direction,
                native_initializations=1, terminal_scratch_queries=2, native=0, native_physics_steps=0,
                model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0)


def solve(auth, role):
    state = driver.read(RUN / "PROGRESS.json")
    assert os.getppid() == state["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    deadline = state["roles_deadline_epoch"]
    guard = runner.front.make_guard(deadline-5, audit=True)
    audit = role == "audit"
    root = driver.read(ROOT / auth["root_file"])
    zero = driver.read(ROOT / auth["zero_step"][role])
    geometry = driver.read(ROOT / auth["geometry"][role])
    assert root["split"] == "training_only" and zero["qualified"] and geometry["identity"]["scene_sha256"] == zero["before"]["scene_sha256"]

    from g_seed0_pressure import modules
    import mujoco

    _, logic, _, factory = modules()
    torch = logic.L.torch
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = core.forbid
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    job, = core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"] = [*root["start"], root["start_yaw_rad"]]
    job["stage_field_xy"] = [root["field_xy_m"]["lower"], root["field_xy_m"]["upper"]]
    folder = RUN / f"{role}_factory"
    folder.mkdir()
    _, session_type, worker = core.setup_native(logic, factory, folder, deadline)
    try:
        assert worker["actor"] is None
        session, before, _, moved, _ = northeast.open_training_session(
            session_type, worker, job, root, guard, core.forbid, audit)
        try:
            assert core.inspect_reset(session) == zero["reset"] and before == zero["before"] and moved == zero["moved"]
            env = session.env
            atlas = {name: dict(shape) for name, shape in geometry["obstacles"].items()}
            for name, point in moved.items():
                atlas[name]["position"] = point
            result = measure(auth, role, root, env, atlas, zero, guard, mujoco)
            assert core.inspect_reset(session) == zero["reset"] and not session.rows
            assert core.same(worker["owner"].E.N.K.R.integration(env), session.initial)
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    return result


def register():
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    active = subprocess.check_output(["systemctl", "--user", "list-units", "stage-*.service",
                                      "--state=active,activating,deactivating", "--no-legend"], text=True)
    assert not active.strip()
    inputs = {}

    def lock(path, expected=None):
        target = ROOT / path
        assert target.is_relative_to(ROOT) and not any(token in str(path)
            for token in ("dev_task6_00", "dev_task6_23", "dev_task6_21", "hold_task6"))
        sha = driver.file_sha(target)
        assert expected is None or sha == expected, target
        inputs[str(target.relative_to(ROOT))] = sha

    def archive(key, paths):
        folder = driver.DOC / key
        receipt, index = folder / "BACKUP_READBACK_RECEIPT.json", folder / "RESTORE_INDEX.json"
        record = driver.read(ROOT / receipt)
        assert record["state"] == driver.VERIFIED
        lock(index, record["restore_index"]["sha256"])
        lock(receipt)
        members = {member["path"]: member["sha256"] for member in driver.read(ROOT / index)["members"]}
        for path in paths:
            lock(path, members[str(path)])

    previous = driver.read(ROOT / driver.DOC / "east_extension_contact_geometry" / "AUTHORIZATION.json")
    original = driver.read(ROOT / driver.DOC / ENDPOINT / "AUTHORIZATION.json")
    for registration in (previous, original):
        for name, sha in registration["inputs_sha256"].items():
            if name.startswith(("stage/experiments/", "stage/runtime/")):
                lock(name, sha)
    lock(driver.DOC / ENDPOINT / "AUTHORIZATION.json")
    root_file = Path(original["root_file"])
    lock(root_file, original["inputs_sha256"][str(root_file)])
    for name in ("northeast_reentry_deviation_recovery", "archived_steering_passage_screen", "training_geometry_inventory", ZERO):
        archive(name, [driver.RUN / name / f"{role}_result.json" for role in ROLES])
    path = driver.RUN / ENDPOINT
    paths = [path / f"{role}_result.json" for role in ROLES]
    paths.extend(path / role / filename for role in ROLES for filename in
                 ("ACCOUNT.json", "ATTEMPT.json", "physics.f64", "commands.npz", "complete_episode.npz"))
    archive(ENDPOINT, paths)
    lock(DOC / "PROTOCOL.md")
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename is not None:
            path = Path(filename).resolve()
            if path.is_relative_to(ROOT / "stage/experiments") and path.suffix == ".py":
                lock(path)
    for filename in ("memory_weighted_block_readback.py", "three_arm_backup.py"):
        lock(ENTRY.with_name(filename))
    unit = "stage-memory-weighted-" + KEY.replace("_", "-")
    now = time.time()
    auth = dict(state="REGISTERED_STAGE_NORTHEAST_ARCHIVED_CONTACT_ATTRIBUTION", unit=unit+".service",
                role_cpus={"main": 14, "audit": 15}, start_epoch=now, scout_wait_stop_epoch=now+120,
                stop_epoch=now+250, role_limit_s=110, run_bytes_max=2*2**20, max_file_bytes=192*2**10,
                max_archived_steps=64739, max_archived_packets=649, max_initializations_per_role=1,
                max_native=0, max_physics=0, max_model_calls=0, max_optimizer_steps=0,
                transport_admission_limit_s=40, transport_limit_s=150, root_file=str(root_file),
                policies=original["policies"],
                zero_step={role: str(driver.RUN / ZERO / f"{role}_result.json") for role in ROLES},
                geometry={role: str(driver.RUN / "training_geometry_inventory" / f"{role}_result.json") for role in ROLES},
                inputs_sha256=inputs)
    driver.write(DOC / "AUTHORIZATION.json", auth)
    driver.launch(unit, "14-15", 255, (ENTRY, "supervise"), DOC / "LAUNCH.json")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    if mode == "register":
        register()
    else:
        auth = driver.read(DOC / "AUTHORIZATION.json")
        with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY):
            if mode == "supervise":
                with screened.prior.pause_on_overlap(runner, RUN):
                    runner.supervise(auth)
            else:
                runner.core.write(RUN / f"{mode}_result.json", solve(auth, mode))
