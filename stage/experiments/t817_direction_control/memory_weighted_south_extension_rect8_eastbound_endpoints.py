"""Run each frozen endpoint once with the qualified south-extension constraints."""

import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_endpoint_qualification as endpoint
import memory_weighted_north_inner_southbound_endpoints as pair
import memory_weighted_south_extension_rect8_eastbound_zero_step as zero
from memory_weighted_drive_domain_stop_contract import AdministrativeStop, domain_violations

runner, core = pair.runner, pair.core
DOC = runner.DOC.with_name("south_extension_rect8_eastbound_endpoints")
RUN = runner.RUN.with_name(DOC.name)
ROLE_WEIGHT = pair.ROLE_WEIGHT
POSTURE = [*range(7), *range(13, 20)]
ROW_SIZE = 20  # step, time, 14 pose fields, raw collision/arrival/timeout, contact recheck


def check_row(row, home, domain, field, audit):
    pose = row[2:16]
    status = domain_violations(pose, list(range(7, 14)), home, domain, audit)
    lower, upper = field
    sides = []
    if status != ["missing"]:
        x, y = pose[:2]
        sides = [side for crossed, side in zip(
            (x < lower[0], y < lower[1], x > upper[0], y > upper[1]),
            ("west", "south", "east", "north"), strict=True
        ) if crossed]
    raw_collision, arrival, timeout, collision = map(bool, row[16:])
    return dict(step=int(row[0]), domain=status, boundary_sides=sides,
                contact_disagrees=collision != raw_collision, raw_collision=raw_collision,
                raw_arrival=arrival, raw_timeout=timeout)


def inadmissible(event):
    return bool(event["domain"] or event["boundary_sides"] or event["contact_disagrees"])


def collect(session, worker, mix, root, weight, space, height, folder, audit):
    env = session.env
    assert env.frame_skip == 1 and env.model.opt.timestep == .002
    home = np.asarray(height["reference_joint_positions"])
    domain = height["domain"]
    cols = [int(env.model.jnt_qposadr[env.model.joint(f"fr3_joint{i}").id]) for i in range(1, 8)]
    assert cols == POSTURE[7:]
    assert not domain_violations(env.data.qpos, cols, home, domain, audit)
    assert not env._collision()
    core.write(folder/"ATTEMPT.json", dict(weight=weight, cap=root["cap"], reset=core.inspect_reset(session),
                                           physics_row_size=ROW_SIZE, posture_columns=POSTURE))
    base_step, base_charge = session.step, session.physics
    packets, commands, starts = [], [], []
    last_event = None

    with (folder/"physics.f64").open("xb") as stream:
        def step(forced=None):
            packets.append(session.packet().copy())
            commands.append(np.asarray(forced, dtype=np.float32).copy())
            starts.append(session.steps)
            return base_step(forced=forced)

        def charge():
            nonlocal last_event
            base_charge()
            assert session.steps <= root["cap"]
            assert env.step_count == session.steps
            row = np.array([session.steps, env.data.time, *env.data.qpos[POSTURE],
                            bool(session.info.get("collision")), bool(session.info.get("reach_goal")),
                            bool(session.trunc), env._collision()], dtype="<f8")
            stream.write(row.tobytes())
            last_event = check_row(row, home, domain, space, audit)
            if session.steps % 100 == 0 or session.done():
                stream.flush()
            if inadmissible(last_event):
                stream.flush()
                raise AdministrativeStop("First out-of-domain, boundary, or inconsistent-contact step")

        session.step, session.physics = step, charge
        try:
            with patch.object(core, "intended_weight", endpoint.whole_episode_weight):
                record = core.episode(session, worker, mix, root, float(weight))
            endpoint.pack(folder/"complete_episode.npz", record)
        except AdministrativeStop:
            assert last_event and inadmissible(last_event)
            assert len(session.rows) == len(commands) - 1
        finally:
            session.step, session.physics = base_step, base_charge
            endpoint.pack(folder/"commands.npz", dict(packets=np.asarray(packets, dtype=np.float32),
                          commands=np.asarray(commands, dtype=np.float32), start_steps=np.asarray(starts),
                          completed_hold_hashes=np.asarray(session.digests)))
            core.write(folder/"ACCOUNT.pending.json", dict(physics=session.steps, completed_holds=len(session.rows),
                                                           attempted_holds=len(commands), last_step=last_event))
    assert last_event is not None
    assert (folder/"physics.f64").stat().st_size == ROW_SIZE*8*session.steps
    (folder/"ACCOUNT.pending.json").rename(folder/"ACCOUNT.json")


def verify(logic, actor, mix, root, identity, weight, folder, space, height, audit, guard):
    auth_row = core.read(folder/"ATTEMPT.json")
    assert auth_row["weight"] == weight and auth_row["reset"] == identity
    account = core.read(folder/"ACCOUNT.json")
    with np.load(folder/"commands.npz", allow_pickle=False) as file:
        attempts = dict(file)
    actions, packets, starts = (attempts[key] for key in ("commands", "packets", "start_steps"))
    assert len(actions) == account["attempted_holds"] == len(packets) == len(starts)
    assert actions.shape[1:] == (2,) and packets.shape[1:] == (120,)
    assert core.sha(packets[0].tobytes()) == identity["initial120_sha256"]
    np.testing.assert_array_equal(starts, np.arange(len(starts))*100)
    assert core.same(packets[1:, 117:119], actions[:-1])
    actor.reset_noise()
    actor.sample = False
    hidden = None
    with logic.L.torch.no_grad():
        for packet, command in zip(packets, actions, strict=True):
            guard()
            action, _, hidden, _ = actor.step(logic.L.torch.from_numpy(packet[None]), hidden)
            assert core.same(action[0].numpy(), command)

    telemetry = np.fromfile(folder/"physics.f64", dtype="<f8").reshape(-1, ROW_SIZE)
    assert account["physics"] == len(telemetry) <= root["cap"]
    assert 1 <= len(telemetry)-int(starts[-1]) <= 100
    assert len(attempts["completed_hold_hashes"]) == account["completed_holds"]
    np.testing.assert_array_equal(telemetry[:, 0], np.arange(1, len(telemetry)+1))
    np.testing.assert_allclose(telemetry[:, 1], telemetry[:, 0]*.002, atol=1e-8, rtol=0.)
    assert not telemetry[:-1, 16:].any()
    home, domain = np.asarray(height["reference_joint_positions"]), height["domain"]
    for index, row in enumerate(telemetry):
        if index % 128 == 0:
            guard()
        event = check_row(row, home, domain, space, audit)
        if index == len(telemetry)-1:
            assert event == account["last_step"]
        else:
            assert not inadmissible(event)

    censored = inadmissible(event)
    complete = folder/"complete_episode.npz"
    assert complete.exists() != censored
    if not censored:
        with np.load(complete, allow_pickle=False) as data:
            record = dict(data)
        assert core.same(record["actions"], actions) and core.same(record["states"], packets)
        # Reuse the frozen bundle checks, with the rectangle and posture already
        # audited above on every physical step.
        with patch.object(core, "intended_weight", endpoint.whole_episode_weight), patch.object(
                core, "score", lambda _: dict(physics=account["physics"])):
            core.verify_episode(record, mix, identity, root, weight)
        assert core.same(record["initial_native_integration"], record["fork_integration"])
        assert core.same(record["hold_hash"], attempts["completed_hold_hashes"])
        raw = [event[key] for key in ("raw_collision", "raw_arrival", "raw_timeout")]
        np.testing.assert_array_equal(record["end_flags"][-1], raw)
        assert any(raw) and int(record["native_counts"].sum()) == len(telemetry)
        assert not record["end_flags"][:-1].any()
    if event["contact_disagrees"] or event["domain"] == ["missing"]:
        outcome = "missing"
    elif event["boundary_sides"]:
        outcome = "boundary"
    elif event["domain"]:
        outcome = "posture_domain_exit"
    elif event["raw_collision"]:
        outcome = "collision"
    elif event["raw_arrival"]:
        outcome = "arrival"
    else:
        assert event["raw_timeout"]
        outcome = "timeout"
    result = dict(weight=weight, outcome=outcome, physics=account["physics"],
                  completed_holds=account["completed_holds"], last_step=event,
                  telemetry_sha256=runner.front.sync.file_sha(folder/"physics.f64"),
                  commands_sha256=runner.front.sync.file_sha(folder/"commands.npz"),
                  complete_sha256=runner.front.sync.file_sha(complete) if complete.exists() else None)
    return result, attempts


def solve(auth, role):
    progress = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    deadline = progress["roles_deadline_epoch"]
    guard = runner.front.make_guard(deadline-8)
    audit = role == "audit"
    root = core.read(core.ROOT/auth["root_file"])
    zero_step = core.read(core.ROOT/auth["zero_step"][role])
    height = core.read(core.ROOT/auth["height_domain"][role])
    assert zero_step["qualified"] and zero_step["root"] == root["id"] and root["split"] == "training_only"
    identity = zero_step["reset"]
    job, = core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"] = [*root["start"], root["start_yaw_rad"]]
    job["stage_field_xy"] = [root["field_xy_m"]["lower"], root["field_xy_m"]["upper"]]
    space = np.array(job["stage_field_xy"])
    _, logic, _, factory = pair.modules()
    assert logic.L.torch.get_num_threads() == 1 and not logic.L.torch.cuda.is_initialized()
    anchor, adapted, backbone = core.load_models(logic, auth)
    mix = core.Mixture(logic.L.torch, anchor, adapted)
    weight = ROLE_WEIGHT[role]
    folder = RUN/role
    folder.mkdir()
    _, session_type, worker = core.setup_native(logic, factory, folder, deadline)
    try:
        session, _, _, _, _ = zero.open_training_session(session_type, worker, job, root, guard, lambda: None, audit)
        try:
            assert core.inspect_reset(session) == identity and session.cap == root["cap"]
            collect(session, worker, mix, root, weight, space, height, folder, audit)
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()

    guard = runner.front.make_guard(deadline-8, audit=True)
    while not all((RUN/tag/"ACCOUNT.json").is_file() for tag in ROLE_WEIGHT):
        guard()
        time.sleep(.25)
    arms, attempts = [], []
    for tag, arm in ROLE_WEIGHT.items():
        result, log = verify(logic, (anchor, adapted)[arm], mix, root, identity, arm,
                             RUN/tag, space, height, audit, guard)
        arms.append(result)
        attempts.append(log)
    a, b = attempts
    common = min(len(a["commands"]), len(b["commands"]))
    differing = np.flatnonzero(np.any(
        a["commands"][:common].view(np.uint32) != b["commands"][:common].view(np.uint32), axis=1))
    first = int(differing[0]) if len(differing) else None
    prefix = first if first is not None else min(len(a["completed_hold_hashes"]), len(b["completed_hold_hashes"]))
    assert core.same(a["completed_hold_hashes"][:prefix], b["completed_hold_hashes"][:prefix])
    if first is not None:
        assert core.same(a["packets"][first], b["packets"][first])
    left, right = (arm["outcome"] for arm in arms)
    nonarrival = {"collision", "timeout"}
    reverse = left in nonarrival and right == "arrival"
    qualifies = reverse or (left == "arrival" and right in nonarrival)
    assert not qualifies or first is not None
    physics = sum(arm["physics"] for arm in arms)
    assert physics <= auth["max_physics"]
    assert [anchor.phash(), adapted.phash()] == auth["policies"]
    return dict(state="STAGE_SOUTH_EXTENSION_RECT8_ENDPOINTS_AUDITED", root=root["id"], family=root["family"],
                arms=arms, first_distinct_command_decision=first, prefix_holds_exact=prefix,
                qualifies_safe_vs_nonarrival=qualifies, qualifies_reverse=reverse,
                native_initializations=2, native_attempts=2,
                native=sum(arm["complete_sha256"] is not None for arm in arms),
                native_physics_steps=physics, optimizer_steps=0, acceptance=0,
                backbone_sha256=backbone, policies=auth["policies"])


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()), patch.multiple(
            pair, DOC=DOC, RUN=RUN):
        if role == "supervise":
            pair.supervise(auth)
        else:
            assert role in ROLE_WEIGHT
            core.write(RUN/f"{role}_result.json", solve(auth, role))
