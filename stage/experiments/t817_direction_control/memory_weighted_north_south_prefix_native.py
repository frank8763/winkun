"""Zero-step reconstruction and one new fork per frozen Stage family."""

from pathlib import Path
import os
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_north_south_prefix as pair

cycle, core, south = pair.cycle, pair.core, pair.south
ENTRY = Path(__file__).resolve()
ZERO_DOC, ZERO_RUN = pair.DOC / "zero_step", cycle.RUN / (pair.DOC.name + "_zero_step")
END_DOC, END_RUN = pair.DOC / "endpoints", cycle.RUN / (pair.DOC.name + "_endpoints")
STATIC_DOC, STATIC_RUN = pair.DOC / "static_recovery", cycle.RUN / (pair.DOC.name + "_static_recovery")
extended = south.endpoints
actual_box = south.zero.original.initial_body
south_geometry = south.zero.original.inventory.geometry


def pin_parent(doc, run):
    cycle.verified_close(doc)
    resume = doc / "TRANSPORT_RESUME_LAUNCH.json"
    if resume.exists():
        assert cycle.exited(cycle.read(resume))["Result"] == "success"
        cycle.verified_index(doc, [resume])
    files = [doc / "AUTHORIZATION.json", doc / "EXECUTION.json",
             *(run / f"{role}_result.json" for role in pair.KEYS)]
    return set(files) | set(cycle.verified_index(doc, files)) | ({resume} if resume.exists() else set())


def native_inputs():
    auth = cycle.read(south.DOC / "AUTHORIZATION.json")
    sources = {cycle.ROOT / path for path in auth["inputs_sha256"]}
    assert all(cycle.file_sha(cycle.ROOT / path) == sha for path, sha in auth["inputs_sha256"].items()
               if (cycle.ROOT / path).name.endswith((".pt", ".npz")))
    return sources


def config_and_sources():
    source = cycle.read(STATIC_DOC / "AUTHORIZATION.json")
    end_auth = cycle.read(south.DOC / "AUTHORIZATION.json")
    config = {key: source[key] for key in ("geometry", "sources", "fork_decision")}
    config.update(policies=end_auth["policies"], height_domain=end_auth["height_domain"])
    paths = (pin_parent(STATIC_DOC, STATIC_RUN) | pair.static_inputs() | native_inputs() |
             {ENTRY, south.DOC / "AUTHORIZATION.json"})
    return config, paths


def zero_register(entry):
    config, paths = config_and_sources()
    cycle.register(ZERO_DOC, ZERO_RUN, entry, "stage-memory-weighted-pair-prefix-zero", config, paths, zero=True)


def endpoint_register(entry):
    config, paths = config_and_sources()
    paths.update(pin_parent(ZERO_DOC, ZERO_RUN))
    snapshots = [ZERO_RUN / role / "ZERO_STEP.npz" for role in pair.KEYS]
    paths.update(snapshots)
    paths.update(cycle.verified_index(ZERO_DOC, snapshots))
    z = cycle.read(ZERO_RUN / "main_result.json")
    assert z["state"] == "SAME_PREFIX_ZERO_STEP_PASS" and len(z["families"]) == 2
    cycle.register(END_DOC, END_RUN, entry, "stage-memory-weighted-pair-prefix-endpoints",
                   config, paths, endpoints=True)


def field(root):
    return root.get("field_xy_m", {"lower": [-7., -7.], "upper": [7., 7.]})


def setup(folder, deadline, *, zero=False):
    import mujoco
    from g_seed0_pressure import modules

    _, logic, _, factory = modules()
    torch = logic.L.torch
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    if zero:
        torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = core.forbid
        logic.L.make_actor = lambda: None
        mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    os.chdir(folder)
    runtime, session_type, worker = core.setup_native(logic, factory, folder, deadline)
    return logic, runtime, session_type, worker


def open_root(key, root, session_type, worker, guard, charge, audit, folder):
    job, = core.jobs(dict(roots=[root]))
    if key == "north":
        return core.open_session(session_type, worker, job, guard, charge)
    job["fullfield_start_pose"] = [*root["start"], root["start_yaw_rad"]]
    space = field(root)
    job["stage_field_xy"] = [space["lower"], space["upper"]]
    session, _, _, _ = south.zero.open_training_session(session_type, worker, job, root,
                                                         guard, charge, audit, evidence_folder=folder)
    return session


def zero_solve(auth, role):
    import mujoco

    key, audit = pair.KEYS[role], role == "audit"
    root, reset, records, _, _ = pair.sources(auth, key, audit)
    donor = records[pair.DONORS[key]]
    folder = ZERO_RUN / role
    folder.mkdir()
    guard = cycle.worker_guard(ZERO_RUN, auth, role)
    deadline = cycle.read(ZERO_RUN / "PROGRESS.json")["roles_deadline_epoch"]
    logic, _, session_type, worker = setup(folder, deadline, zero=True)
    height = cycle.read(cycle.ROOT / auth["height_domain"][role])
    atlas = cycle.read(cycle.ROOT / auth["geometry"][role])
    try:
        assert worker["actor"] is None
        session = open_root(key, root, session_type, worker, guard, core.forbid, audit, folder)
        try:
            reading = core.inspect_reset(session)
            assert reading == reset and session.steps == session.env.step_count == session.env.data.time == 0
            env, native = session.env, worker["owner"].E.N.K
            integration = native.R.integration(env).copy()
            packet = session.packet().copy()
            assert core.same(integration, donor["initial_native_integration"]) and core.same(packet, donor["states"][0])
            assert not env._collision() and env.model.opt.timestep == .002 and session.cap == root["cap"]
            start_pose = session.w.get(env)
            for live, saved in zip(start_pose, (donor[k][0] for k in ("history_poses", "history_goals",
                                                                    "history_times")), strict=True):
                assert core.same(live, saved)
            expected_geometry = dict(atlas["obstacles"])
            if key == "south":
                expected_geometry = south.static.layout(root, {"obstacles": expected_geometry})
            assert south_geometry(env, mujoco, audit) == expected_geometry
            body = actual_box(env, mujoco, root, expected_geometry, audit)
            space = field(root)
            lo = np.asarray(body["world_xy_lower_m"]) - space["lower"]
            hi = np.asarray(space["upper"]) - body["world_xy_upper_m"]
            margin = float(min(lo.min(), hi.min()))
            assert margin >= .30
            posture = extended.domain_violations(env.data.qpos, extended.POSTURE[7:],
                np.asarray(height["reference_joint_positions"]), height["domain"], audit)
            assert not posture
            assert core.same(packet[:48], env._lidar48())
            pair.north.pack(folder / "ZERO_STEP.npz", dict(integration=integration, packet=packet,
                history_poses=start_pose[0], history_goals=start_pose[1], history_times=start_pose[2]))
            cycle.write(folder / "ZERO_READING.pending.json", dict(root=root["id"], key=key, reset=reading,
                        boundary_m=round(margin,8), geometry_identical=True, pose_domain=True,
                        snapshot_sha256=cycle.file_sha(folder / "ZERO_STEP.npz"), native_physics_steps=0))
            (folder / "ZERO_READING.pending.json").rename(folder / "ZERO_READING.json")
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()

    reports = []
    for tag, label in pair.KEYS.items():
        role_dir = ZERO_RUN / tag
        while not (role_dir / "ZERO_READING.json").is_file():
            guard()
            time.sleep(.2)
        root, identity, archives, _, _ = pair.sources(auth, label, audit)
        snap = role_dir / "ZERO_STEP.npz"
        report = cycle.read(role_dir / "ZERO_READING.json")
        baseline = archives[pair.DONORS[label]]
        arrays = pair.load_npz(snap)
        assert report["snapshot_sha256"] == cycle.file_sha(snap) and report["reset"] == identity
        assert core.same(arrays["integration"], baseline["initial_native_integration"])
        assert core.same(arrays["packet"], baseline["states"][0])
        for name in ("history_poses", "history_goals", "history_times"):
            assert core.same(arrays[name], baseline[name][0])
        reports.append(report)
    return dict(state="SAME_PREFIX_ZERO_STEP_PASS", families=reports, native_initializations=2,
                native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0)


def zero_findings(result, status):
    if result is None:
        return "# 同前缀原生零步缺测\n\n保留原尝试与日志。\n"
    values = "／".join(f"{r['boundary_m']:.6f}" for r in result["families"])
    return ("# 南北原生零步通过\n\n各根一次初始化，初积分、120 维首包、四条传感器历史及实际几何"
            f"与存档相符。全车场界余量北墙／南内带 {values} 米。主冷交叉复核逐字节一致。零物理、前向和学习。\n")


def collect(auth, role, logic, models, mix, root, reset, archive, folder, guard, worker, session):
    key, audit = pair.KEYS[role], role == "audit"
    donor = pair.DONORS[key]
    switch = 1 - donor
    fork = pair.FORK
    native = worker["owner"].E.N.K
    assert core.inspect_reset(session) == reset
    original_step = session.step

    def weight_for(index, _fork, _value):
        return float(donor if index < fork else switch)

    def step(forced=None):
        decision = len(session.rows)
        if decision <= fork:
            assert session.steps == decision * 100
            assert core.same(session.packet(), archive["states"][decision])
        if decision < fork:
            assert core.same(forced, archive["actions"][decision])
        if decision == fork:
            assert not core.same(forced, archive["actions"][fork])
            assert core.same(np.asarray(session.digests), archive["hold_hash"][:fork])
            assert not session.done() and not session.env._collision()
            integration = native.R.integration(session.env).copy()
            assert integration.shape == (203,)
            assert session.env.frame_skip == 1 and abs(session.env.data.time - 1.6) < 1e-8
            hp, hg, ht = session.w.get(session.env)
            for observed, saved in zip((hp, hg, ht), (archive[name][fork] for name in (
                    "history_poses", "history_goals", "history_times")), strict=True):
                assert core.same(observed, saved)
            pair.north.pack(folder / "FORK_STATE.npz", dict(integration=integration, packet=session.packet().copy(),
                hidden=mix.hidden.detach().cpu().numpy().copy(), history_poses=hp, history_goals=hg, history_times=ht,
                old_command=archive["actions"][fork], new_command=np.asarray(forced),
                clock_s=np.asarray(session.env.data.time), previous=session.previous.copy()))
        result = original_step(forced=forced)
        if decision < fork:
            assert core.same(session.digests[-1], archive["hold_hash"][decision]), (key, decision)
            assert not session.done()
        return result

    child_root = dict(root, fork_decision=fork)
    height = cycle.read(cycle.ROOT / auth["height_domain"][role])
    space = field(root)
    session.step = step
    try:
        with patch.object(pair.north, "whole_episode_weight", weight_for):
            extended.collect(session, worker, mix, child_root, switch,
                             (space["lower"], space["upper"]), height, folder, audit)
    finally:
        session.step = original_step


def check_commands(logic, models, packets, actions, donor, fork, guard):
    hidden = [None, None]
    fork_hidden = None
    for model in models:
        model.reset_noise()
        model.sample = False
    with logic.L.torch.no_grad():
        for i, packet in enumerate(packets):
            guard()
            branch = donor if i < fork else 1 - donor
            reference = []
            for b, model in enumerate(models):
                row, _, hidden[b], _ = model.step(logic.L.torch.from_numpy(packet[None]), hidden[b])
                reference.append(row[0].cpu().numpy())
            assert core.same(hidden[0].cpu().numpy(), hidden[1].cpu().numpy())
            assert core.same(reference[branch], actions[i]), (i, branch)
            if i == fork:
                fork_hidden = hidden[branch].cpu().numpy().copy()
    return fork_hidden


def archive_hold_digest(record, index, integration):
    """Recreate the original hold digest using the archived row and measured integration."""
    from t665_native import Base

    original = Base.F.FieldSession.step.__globals__["digest"]
    histories = ("history_poses", "history_goals", "history_times")
    fields = {key: np.asarray(record[key][index]) for key in
              ("states", "actions", "poses", "next_poses", "rewards", *histories)}
    fields.update(native_counts=np.asarray(int(record["native_counts"][index])),
                  end_flags=record["end_flags"][index].astype(bool),
                  next_states=record["states"][index+1],
                  next_history=tuple(record[key][index+1] for key in histories),
                  integration=integration, ownership=0, hidden_before=None,
                  hidden_after=None, actor_proposal=None)
    return original(fields)



def verify(auth, auditing_role, role, logic, models, guard):
    audit = auditing_role == "audit"
    key = pair.KEYS[role]
    donor = pair.DONORS[key]
    k = pair.FORK
    root, reset, records, old, old_steps = pair.sources(auth, key, audit)
    archive = records[donor]
    folder = END_RUN / role
    account = cycle.read(folder / "ACCOUNT.json")
    attempt = cycle.read(folder / "ATTEMPT.json")
    assert attempt["reset"] == reset and attempt["weight"] == 1 - donor
    commands = pair.load_npz(folder / "commands.npz")
    packets, actions, starts = (commands[name] for name in ("packets", "commands", "start_steps"))
    assert len(packets) == len(actions) == len(starts) == account["attempted_holds"]
    assert core.same(packets[1:,117:119], actions[:-1])
    np.testing.assert_array_equal(starts, 100*np.arange(len(starts)))
    assert core.same(packets[:k+1], archive["states"][:k+1])
    assert core.same(actions[:k], archive["actions"][:k])
    assert not core.same(actions[k], archive["actions"][k])
    assert core.same(commands["completed_hold_hashes"][:k], archive["hold_hash"][:k])
    fork = pair.load_npz(folder / "FORK_STATE.npz")
    assert core.same(fork["packet"], packets[k]) and core.same(fork["previous"], actions[k-1])
    for name in ("history_poses", "history_goals", "history_times"):
        assert core.same(fork[name], archive[name][k])
    assert core.same(fork["new_command"], actions[k]) and core.same(fork["old_command"], archive["actions"][k])
    assert abs(float(fork["clock_s"]) - 1.6) < 1e-8
    assert archive_hold_digest(archive, k-1, fork["integration"]) == archive["hold_hash"][k-1].tobytes().hex()
    hidden = check_commands(logic, models, packets, actions, donor, k, guard)
    assert core.same(fork["hidden"], hidden)
    check_commands(logic, models, archive["states"], archive["actions"], donor, len(archive["actions"]), guard)

    height = cycle.read(cycle.ROOT / auth["height_domain"][auditing_role])
    space = field(root)
    telemetry = np.fromfile(folder / "physics.f64", dtype="<f8").reshape(-1, extended.ROW_SIZE)
    assert len(telemetry) == account["physics"] <= root["cap"]
    assert 1 <= len(telemetry)-int(starts[-1]) <= 100
    np.testing.assert_array_equal(telemetry[:,0], np.arange(1, len(telemetry)+1))
    np.testing.assert_allclose(telemetry[:,1], telemetry[:,0]*.002, rtol=0., atol=1e-8)
    assert not telemetry[:-1,16:].any()
    home = np.asarray(height["reference_joint_positions"])
    for index, row in enumerate(telemetry):
        if index % 128 == 0:
            guard()
        event = extended.check_row(row, home, height["domain"], (space["lower"],space["upper"]), audit)
        if index < len(telemetry)-1:
            assert not extended.inadmissible(event)
    assert account["last_step"] == event
    complete = folder / "complete_episode.npz"
    outcome = "missing"
    assert complete.exists() != extended.inadmissible(event)
    if complete.exists():
        episode = pair.load_npz(complete)
        assert core.same(episode["fork_integration"], fork["integration"])
        assert core.same(episode["initial_native_integration"], archive["initial_native_integration"])
        assert core.same(episode["actions"], actions) and core.same(episode["states"], packets)
        assert core.same(episode["hold_hash"], commands["completed_hold_hashes"])
        assert episode["scene"].item() == reset["scene_sha256"] and episode["goal"].tolist() == reset["goal_xy"]
        assert not episode["end_flags"][:-1].any()
        flags = episode["end_flags"][-1].tolist()
        assert flags == [int(event["raw_collision"]), int(event["raw_arrival"]), int(event["raw_timeout"])]
        assert sum(flags) == 1 and int(episode["native_counts"].sum()) == len(telemetry)
        outcome = ("collision","arrival","timeout")[flags.index(1)]
    elif event["boundary_sides"]:
        outcome = "boundary"
    elif event["domain"] and event["domain"] != ["missing"]:
        outcome = "posture_domain_exit"

    payload = pair.query(dict(states=packets, actions=actions), audit)
    assert payload == pair.query(archive, not audit)
    return dict(key=key, root=root["id"], donor=pair.POLICY_ORDER[donor], switch_to=pair.POLICY_ORDER[1-donor],
                archived_outcome=old[donor], archived_physics=old_steps[donor], continued_outcome=outcome,
                physics=len(telemetry), fork_step=k*100, matched_holds=k, prefix_verified=True,
                qualifies_pair=outcome=="arrival", query_sha256=core.sha(payload),
                fork_integration_sha256=core.sha(fork["integration"].tobytes()),
                fork_sha256=cycle.file_sha(folder / "FORK_STATE.npz"), commands_sha256=cycle.file_sha(folder / "commands.npz"),
                telemetry_sha256=cycle.file_sha(folder / "physics.f64"), last_step=event)


def endpoint_solve(auth, role):
    audit, key = role == "audit", pair.KEYS[role]
    root, reset, records, _, _ = pair.sources(auth, key, audit)
    deadline = cycle.read(END_RUN / "PROGRESS.json")["roles_deadline_epoch"]
    guard = cycle.runner.front.make_guard(deadline - 8)
    folder = END_RUN / role
    folder.mkdir()
    logic, _, session_type, worker = setup(folder, deadline)
    keep, adapt, backbone = core.load_models(logic, auth)
    mix = core.Mixture(logic.L.torch, keep, adapt)
    active = None
    try:
        active = open_root(key, root, session_type, worker, guard, lambda: None, audit, folder)
        collect(auth, role, logic, (keep, adapt), mix, root, reset, records[pair.DONORS[key]],
                folder, guard, worker, active)
    finally:
        if active is not None:
            active.close()
        assert logic.Native.close() == os.getpid()

    guard = cycle.runner.front.make_guard(deadline - 8, audit=True)
    rows = []
    for target in pair.KEYS:
        while not (END_RUN / target / "ACCOUNT.json").is_file():
            guard()
            time.sleep(.2)
        rows.append(verify(auth, role, target, logic, (keep, adapt), guard))
    total = sum(r["physics"] for r in rows)
    assert total <= auth["max_physics"] and auth["max_native"] == 2 and auth["fork_decision"] == pair.FORK
    assert [keep.phash(), adapt.phash()] == auth["policies"]
    return dict(state="SAME_PREFIX_ENDPOINTS_AUDITED", families=rows,
                same_prefix_verified_families=2, same_prefix_eligible_pairs=sum(r["qualifies_pair"] for r in rows),
                native_attempts=2, native=sum(r["continued_outcome"] in ("collision","arrival","timeout") for r in rows),
                native_initializations=2, native_physics_steps=total, optimizer_steps=0, backbone_sha256=backbone)


def endpoint_findings(result, status):
    if result is None:
        return "# 共同前缀续行缺测\n\n保留已耗预算与原件。\n"
    status.update(native_attempts=result["native_attempts"], same_prefix_eligible_pairs=result["same_prefix_eligible_pairs"])
    names = {"north":"北墙", "south":"南内带"}
    outcomes = dict(arrival="安全到达", collision="碰撞", timeout="超时", boundary="场界截停",
                    posture_domain_exit="姿态超域", missing="缺测")
    lines = ["# 南北两训练家族的同前缀资格", "",
             "| 家族 | 存档碰撞臂 | 新续行 | 物理步 | 合格终局变化 |",
             "|---|---|---|---:|---|"]
    for r in result["families"]:
        lines.append(f"| {names[r['key']]} | {r['donor']} | {r['switch_to']} {outcomes[r['continued_outcome']]} | "
                     f"{r['physics']} | {'通过' if r['qualifies_pair'] else '未过'} |")
    lines += ["", f"两根各锁 8 个持有及 800 步积分，冷审核对实际命令和终止旗标。"
              f"合格同前缀配对 {result['same_prefix_eligible_pairs']}/2，共 {result['native_physics_steps']:,} 物理步，"
              "全部优化器更新为零。"]
    return "\n".join(lines) + "\n"
