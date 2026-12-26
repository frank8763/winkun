"""Native runner for the single-hold South Inner first-steer replication."""

import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_south_inner_900_native as crossover


registered = crossover.registered
cycle, core, pair, replay = crossover.cycle, crossover.core, crossover.pair, crossover.replay
prior, native = crossover.prior, crossover.native
require, ContractViolation = crossover.require, crossover.ContractViolation
CAP, HOLD, DECISION, FORK_STEP = crossover.CAP, crossover.HOLD, crossover.FORK, crossover.FORK_STEP
RESUME_STEP = FORK_STEP + HOLD
DOC = cycle.DOC / "south_inner_900_first_steer"
RUN = cycle.RUN / DOC.name
PREP = cycle.RUN / "south_inner_900_first_steer_native_preflight"
OFFLINE = cycle.RUN / "south_inner_900_first_steer_offline_preflight" / "PREFLIGHT.json"
DRAFT = cycle.DOC / "SOUTH_INNER_900_FIRST_STEER_PREREG_DRAFT.md"
ENTRY = Path(__file__).resolve()
UNIT = "stage-south-inner-900-first-steer.service"
REGISTRATION = DOC / "AUTHORIZATION.json"
LAUNCH_AUTHORIZATION = DOC / "NATIVE_LAUNCH_AUTHORIZATION.json"
INPUT_LOCK = PREP / "NATIVE_INPUT_LOCK.json"
VERIFICATION = PREP / "NATIVE_ENTRY_VERIFICATION.json"
PRIOR_DRAFT_SHA = "3f276e99f48d20af729f3dd5561794cc17a9247aff0ee5353d2b73a3a0ceffaf"
PRIOR_PREFLIGHT_SHA = "a8b874de39e25169c655b80fd0c684f0af4c905ad99ab53da0405ab0543210f7"
BUDGET = dict(max_native=2, max_continuations=2, max_physics=69_394, max_physics_per_arm=34_697,
              max_replay_per_arm=900, max_intervention_per_arm=100, max_autonomous_per_arm=33_697,
              tail_hold_steps=97, max_optimizer_steps=0)
RESOURCES = dict(role_cpus={"main": 14, "audit": 15}, threads_per_role=1, smt_isolation_seconds=30,
                 memory_max_bytes=8 * 2**30, swap_max_bytes=0, admission_limit_s=120, role_limit_s=370,
                 total_computation_limit_s=520, run_bytes_max=18 * 2**20, max_file_bytes=8 * 2**20,
                 min_free_bytes=40 * 2**30, global_guard_bytes=int(9.95 * 2**30),
                 disk_reserve_bytes=128 * 2**20, transport_admission_limit_s=40,
                 transport_limit_s=150, max_transport_recoveries=1)


def digest(array):
    return core.sha(array.tobytes())


def fixed_inputs():
    """Bind each source to its own model and to both crossover artifacts."""
    require(cycle.file_sha(DRAFT) == PRIOR_DRAFT_SHA and cycle.file_sha(OFFLINE) == PRIOR_PREFLIGHT_SHA, "offline_contract")
    receipt = cycle.read(OFFLINE)
    require(receipt["state"] == "ZERO_PHYSICS_FIRST_STEER_PREFLIGHT_PASS"
            and receipt["draft_sha256"] == PRIOR_DRAFT_SHA, "offline_receipt")
    for doc, key in ((registered.PARENT, "original_archive_index_sha256"),
                     (registered.DOC, "crossover_archive_index_sha256")):
        require(cycle.file_sha(doc / "RESTORE_INDEX.json") == receipt[key], key)

    root, sources, old_arms = registered.paired_inputs()
    paths = []
    arms = []
    for index, (source, old_arm, expected) in enumerate(
            zip(reversed(sources), reversed(old_arms), receipt["arms"], strict=True), 1):
        snapshot_path = cycle.ROOT / expected["state_source"]
        command_path = cycle.ROOT / expected["steer_source"]
        require(snapshot_path == registered.RUN / f"arm_{3-index}" / "fork.npz"
                and command_path == registered.RUN / f"arm_{index}" / "commands.npz", "crossover_source_order")
        paths.extend((snapshot_path, command_path))
        snapshot = pair.load_npz(snapshot_path)
        commands = pair.load_npz(command_path)
        replacement = commands["actions"][DECISION].copy()
        original = source["trace"]["actions"][DECISION]
        require(index == expected["arm"] and source["role"] == expected["policy"]
                and source["meta"]["after"] == expected["policy_sha256"]
                and digest(commands["packets"][DECISION]) != expected["packet_9_sha256"], "fixed_arm_identity")
        require(core.same(original, np.asarray(expected["original_drive_steer"], dtype=np.float32))
                and core.same(replacement, np.asarray(expected["replacement_drive_steer"], dtype=np.float32))
                and digest(replacement) == expected["replacement_command_sha256"]
                and not core.same(original[1:], replacement[1:]), "fixed_arm_commands")
        original_evidence = dict(expected, first_drive_steer=original.tolist(),
                                 first_command_sha256=expected["original_command_sha256"])
        require(digest(snapshot["integration"]) == expected["integration_sha256"]
                and core.same(snapshot["packet"], source["trace"]["packets"][DECISION])
                and digest(snapshot["packet"]) == expected["packet_9_sha256"]
                and digest(snapshot["hidden_before"]) == expected["hidden_before_packet_9_sha256"],
                "archived_full_boundary")
        crossover.check_first_command(snapshot["hidden"], original, original_evidence)
        arm = dict(old_arm, arm=index, continuation_checkpoint=registered.rel(source["batch"]),
                   continuation_checkpoint_sha256=source["meta"]["model_file_sha256"],
                   continuation_policy_sha256=expected["policy_sha256"])
        arms.append(dict(source=source, arm=arm, expected=original_evidence, snapshot=snapshot,
                         replacement=replacement))
    cycle.verified_index(registered.DOC, paths)
    return root, arms, receipt["frozen_backbone_sha256"]


def dispatch_intervention(session, context, hidden, integration, advance, emit, save, guard):
    """Verify the whole step-900 boundary before the sole overridden hold."""
    guard()
    require(session.steps == session.env.step_count == FORK_STEP and not session.done(), "step_900_count_or_terminal")
    source, arm, expected = (context[name] for name in ("source", "arm", "expected"))
    packet = session.packet().copy()
    state = crossover.capture_boundary(session, integration, hidden, packet)
    try:
        require(core.same(session.digests[-1], source["trace"]["digests"][DECISION-1]), "hold_8_digest")
        crossover.check_boundary(state, source, arm, expected)
        require(core.same(state["integration"], context["snapshot"]["integration"])
                and digest(state["integration"]) == expected["integration_sha256"], "step_900_full_integration")
        original, carried = advance(packet, hidden)
        state.update(hidden=carried.numpy().copy(), original_command=original.copy())
        crossover.check_first_command(state["hidden"], original, expected)
        replacement = original.copy()
        replacement[1] = context["replacement"][1]
        state["replacement_command"] = replacement.copy()
        require(core.same(replacement, context["replacement"])
                and digest(replacement) == expected["replacement_command_sha256"]
                and not core.same(replacement[1:], original[1:]), "step_900_replacement")
    except ContractViolation:
        save("FAILED_900.npz", state)
        raise
    save("fork.npz", state)
    guard()
    emit(packet, replacement)
    return carried


def dispatch_resume(session, context, hidden, integration, advance, emit, save, guard):
    """Use the live packet and exact carried state, then release the frozen actor."""
    guard()
    expected, replacement = context["expected"], context["replacement"]
    require(FORK_STEP < session.steps == session.env.step_count <= RESUME_STEP
            and abs(session.env.data.time - session.steps * .002) < 1e-8, "step_1000_count_or_clock")
    if session.done():
        require(session.pn == session.steps - FORK_STEP
                and core.same(session.previous, replacement), "intervention_terminal_hold")
        return hidden

    require(session.steps == RESUME_STEP and session.pn == HOLD
            and len(session.rows) == DECISION + 1, "step_1000_hold_count")
    require(core.same(session.previous, replacement), "step_1000_actual_previous")
    packet = session.packet().copy()
    state = crossover.capture_boundary(session, integration, hidden, packet)
    try:
        require(packet.shape == (120,) and packet.dtype == np.float32 and np.isfinite(packet).all(), "step_1000_packet")
        require(core.same(packet[117:], np.r_[replacement, np.float32(1.)]), "step_1000_packet_previous")
        row = session.rows[-1]
        require(row[2] == HOLD and core.same(row[1], replacement) and core.same(row[3], packet)
                and not any(row[6]), "step_1000_completed_hold")
        require(state["integration"].shape == (203,) and state["integration"].dtype == np.float64
                and np.isfinite(state["integration"]).all()
                and state["integration"][0] == state["clock_s"].item(), "step_1000_integration")
        require(core.same(state["hidden_before"], context["snapshot"]["hidden"])
                and digest(state["hidden_before"]) == expected["hidden_after_packet_9_sha256"], "step_1000_hidden")
        command, updated = advance(packet, hidden)
        require(command.shape == (2,) and command.dtype == np.float32 and np.isfinite(command).all()
                and np.abs(command).max() <= 1 and updated.shape == hidden.shape and updated.dtype == hidden.dtype
                and np.isfinite(updated.numpy()).all(), "step_1000_proposal")
        state.update(hidden=updated.numpy().copy(), autonomous_command=command.copy(),
                     previous_count=np.asarray(session.pn, dtype=np.int64))
    except ContractViolation:
        save("FAILED_1000.npz", state)
        raise
    save("resume.npz", state)
    guard()
    emit(packet, command)
    return updated


def run_holds(session, context, actor, torch, integration, emit, save, guard):
    advance = lambda packet, hidden: replay.step_actor(actor, torch, packet, hidden)
    with torch.inference_mode():
        hidden = crossover.replay_prefix(session, context["source"], actor, torch, integration, emit, guard)
        hidden = dispatch_intervention(session, context, hidden, integration, advance, emit, save, guard)
        hidden = dispatch_resume(session, context, hidden, integration, advance, emit, save, guard)
        while not session.done():
            guard()
            require(session.steps < CAP, "arm_step_cap")
            packet = session.packet().copy()
            action, hidden = advance(packet, hidden)
            emit(packet, action)


def collect(auth, root, context, session, integration, actor, torch, folder, guard):
    env, source = session.env, context["source"]
    home, domain, field = prior.domain(auth, "main", root)
    base_charge = session.physics
    packets, actions, starts, poses, flags = [], [], [], [], []
    last = failure = None
    with (folder / "PHYSICS_COUNT.u8").open("xb", buffering=0) as ledger:
        def charge():
            nonlocal last
            ledger.write(b"\x01")
            step = session.steps
            pose = env.data.qpos[prior.extended.POSTURE].copy()
            mark = (bool(session.info.get("collision")), bool(session.info.get("reach_goal")),
                    bool(session.trunc), bool(env._collision()))
            poses.append(pose)
            flags.append(mark)
            require(0 < step == env.step_count <= CAP and abs(env.data.time - step * .002) < 1e-8,
                    "native_step_count_or_clock")
            base_charge()
            last = prior.extended.check_row(np.asarray([step, step*.002, *pose, *mark]), home, domain, field, False)
            if prior.extended.inadmissible(last):
                raise prior.extended.AdministrativeStop("First inadmissible physical step")

        def emit(packet, action):
            require(session.steps < CAP and not session.done() and core.same(packet, session.packet()), "emit_state")
            packets.append(packet.copy())
            actions.append(action.copy())
            starts.append(session.steps)
            session.step(forced=action)

        session.physics = charge
        try:
            require(session.q is None and core.inspect_reset(session) == source["reset"] == auth["scene_and_reset"],
                    "reset_identity_or_execution_owner")
            require(core.same(integration(env), source["episode"]["initial_native_integration"]), "reset_integration")
            require(session.cap == env.max_steps == CAP and env.frame_skip == 1 and env.model.opt.timestep == .002
                    and env.success_radius == .2 and not env._collision(), "native_reset_contract")
            cols = [int(env.model.jnt_qposadr[env.model.joint(f"fr3_joint{i}").id]) for i in range(1, 8)]
            require(cols == prior.extended.POSTURE[7:]
                    and not prior.extended.domain_violations(env.data.qpos, cols, home, domain, False), "reset_domain")
            run_holds(session, context, actor, torch, integration, emit,
                      lambda name, state: crossover.save_arrays(folder / name, state), guard)
            require(replay.outcome(last) in ("arrival", "collision", "timeout"), "terminal_flags")
            episode = session.arrays(actor_fields=False)
            crossover.save_arrays(folder / "episode.npz", dict(episode, scene=np.asarray(session.scene), goal=session.goal.copy()))
        except Exception as exc:
            failure = dict(kind=type(exc).__name__, detail=str(exc))
        finally:
            session.physics = base_charge
            tape = {key: np.asarray([row[key] for row in actor.tape]) for key in prior.TAPE}
            crossover.save_arrays(folder / "commands.npz", dict(
                packets=np.asarray(packets, dtype=np.float32).reshape(-1, 120),
                actions=np.asarray(actions, dtype=np.float32).reshape(-1, 2),
                starts=np.asarray(starts, dtype=np.int64),
                digests=np.asarray(session.digests, dtype=np.uint8).reshape(-1, 32), **tape))
            crossover.save_arrays(folder / "physics.npz", dict(
                poses=np.asarray(poses).reshape(-1, len(prior.extended.POSTURE)).T,
                flags=np.asarray(flags, dtype=np.uint8).reshape(-1, 4)))
            cycle.write(folder / "ACCOUNT.json", dict(physics=session.steps, last_step=last,
                        completed_holds=len(session.rows), failure=failure))
    return failure


def execute(auth, root, contexts, logic, session_type, worker, guard, backbone):
    integration = worker["owner"].E.N.K.R.integration
    for context in contexts:
        guard()
        source, arm = context["source"], context["arm"]
        actor = crossover.actor_for(logic, source, arm["continuation_policy_sha256"], backbone)
        job = crossover.job_for(arm)
        folder = RUN / job["id"]
        folder.mkdir()
        cycle.write(folder / "ATTEMPT.json", dict(job, policy=actor.phash(), reset=source["reset"]))
        try:
            session = crossover.recovery.open_session("south", root, session_type, worker, guard, False, folder)
        except Exception as exc:
            cycle.write(folder / "OPEN_FAILURE.json", dict(kind=type(exc).__name__, detail=str(exc)))
            break
        try:
            failure = collect(auth, root, context, session, integration, actor, logic.L.torch, folder, guard)
        finally:
            session.close()
        if failure is not None:
            break


def verify_pins(pins):
    for name, sha in pins.items():
        path = cycle.ROOT / name
        require(path.resolve().is_relative_to(cycle.ROOT) and not any(word in name for word in cycle.FORBIDDEN)
                and cycle.file_sha(path) == sha, f"input_lock:{name}")


def launch_contract():
    require(__debug__, "assertions_required")
    require(REGISTRATION.is_file(), "first_steer_not_registered")
    require(LAUNCH_AUTHORIZATION.is_file(), "first_steer_launch_not_authorized")
    lock, proof = cycle.read(INPUT_LOCK), cycle.read(VERIFICATION)
    require(lock["state"] == "FIRST_STEER_NATIVE_INPUTS_LOCKED" and lock["runtime_versions"] == crossover.runtime_versions(),
            "native_runtime_lock")
    require(proof["state"] == "FIRST_STEER_NATIVE_ENTRY_ZERO_PHYSICS_PASS"
            and proof["input_lock_sha256"] == cycle.file_sha(INPUT_LOCK)
            and proof["native_physics_steps"] == proof["native_initializations"] == proof["optimizer_updates"] == 0,
            "native_entry_proof")
    verify_pins(lock["inputs_sha256"])
    auth = cycle.read(REGISTRATION)
    root, contexts, _ = fixed_inputs()
    require(all(auth.get(key) == value for key, value in (BUDGET | RESOURCES).items())
            and auth["unit"] == UNIT and auth["state"] == "REGISTERED"
            and auth["root_id"] == root["id"] and auth["seed"] == root["seed"] and auth["goal"] == root["goal"]
            and auth["arms"] == [row["arm"] for row in contexts]
            and auth["scene_and_reset"] == contexts[0]["source"]["reset"]
            and auth["height_domain"] == cycle.read(registered.REGISTRATION)["height_domain"]
            and auth["input_lock_sha256"] == cycle.file_sha(INPUT_LOCK)
            and auth["verification_sha256"] == cycle.file_sha(VERIFICATION), "first_steer_registration")
    require(cycle.read(LAUNCH_AUTHORIZATION) == dict(state="AUTHORIZED", unit=UNIT,
                registration_sha256=cycle.file_sha(REGISTRATION), verification_sha256=cycle.file_sha(VERIFICATION),
                max_native=2, max_physics=69_394), "explicit_first_steer_launch_authorization")
    auth["inputs_sha256"] = dict(lock["inputs_sha256"])
    for path in (REGISTRATION, LAUNCH_AUTHORIZATION, INPUT_LOCK, VERIFICATION):
        auth["inputs_sha256"][registered.rel(path)] = cycle.file_sha(path)
    return auth


def solve(auth, role):
    from memory_weighted_south_inner_900_first_steer_audit import audit_pair

    guard_offline = cycle.worker_guard(RUN, auth, role)
    status = cycle.read(RUN / "PROGRESS.json")
    root, contexts, backbone = fixed_inputs()
    ready = RUN / "NATIVE_DONE.json"
    if role == "main":
        work = RUN / "native"
        work.mkdir()
        deadline = status["roles_deadline_epoch"] - 184
        guard = cycle.runner.front.make_guard(deadline)
        logic, _, session_type, worker = native.setup(work, deadline)
        os.sched_setaffinity(0, {auth["role_cpus"][role]})
        logic.L.torch.optim.Optimizer.__init__ = core.forbid
        try:
            execute(auth, root, contexts, logic, session_type, worker, guard, backbone)
        finally:
            require(logic.Native.close() == os.getpid(), "native_close")
        pending = RUN / "NATIVE_DONE.pending.json"
        cycle.write(pending, dict(epoch=time.time()))
        pending.rename(ready)
    else:
        _, logic, _, _ = registered.modules()
        os.sched_setaffinity(0, {auth["role_cpus"][role]})
        while not ready.exists():
            guard_offline()
            time.sleep(.2)
    replay.install_offline_guard(logic)
    logic.L.torch.optim.Optimizer.__init__ = core.forbid
    guard = cycle.runner.front.make_guard(min(status["roles_deadline_epoch"] - 4,
                cycle.read(ready)["epoch"] + 180), audit=True)
    return audit_pair(auth, role, root, contexts, logic, backbone, RUN, guard)


def findings(result, status):
    status["qualification_state"] = result["interpretation"] if result else "incomplete_pair"
    lines = ["# 南内带第 900 步首令复验", ""]
    if result is None:
        lines.append("执行或独审未完成，详见执行记录和各臂原件。")
    else:
        status.update(native_physics_steps=result["native_physics_steps"],
                      native_attempts=sum(row["attempted"] for row in result["arms"]),
                      native_physics_steps_by_arm=[row["physics"] for row in result["arms"]])
        lines += ["| 臂 | 原生终局或缺测 | 实际步数 |", "|---|---|---|"]
        lines += [f"| {row['arm']} | {row['outcome']} | {row['physics']} |" for row in result["arms"]]
        lines += ["", f"合计 {result['native_physics_steps']:,} 步。配对判读为 `{result['interpretation']}`。"]
    return "\n".join(lines) + "\n"


def main(mode):
    auth = launch_contract()
    if mode == "launch":
        cycle.quiet()
        require(not RUN.exists() and not (DOC / "LAUNCH.json").exists(), "duplicate_first_steer")
        cycle.service.launch(UNIT.removesuffix(".service"), "14-15", auth["total_computation_limit_s"] + 5,
                             (ENTRY, "supervise"), DOC / "LAUNCH.json")
    elif mode == "supervise":
        cutoff = time.time() + 10
        while not (DOC / "LAUNCH.json").exists() and time.time() < cutoff:
            time.sleep(.05)
        launch = cycle.read(DOC / "LAUNCH.json")
        require(launch["unit"] == UNIT and launch["pid"] == os.getpid()
                and str(launch["startticks"]) == cycle.service.startticks(os.getpid()), "launch_identity")
        now = launch["epoch"]
        auth.update(start_epoch=now, scout_wait_stop_epoch=now+auth["admission_limit_s"],
                    stop_epoch=now+auth["total_computation_limit_s"])
        with patch.multiple(cycle.runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY), cycle.pause_on_overlap(cycle.runner, RUN):
            cycle.runner.supervise(auth)
    elif mode in ("main", "audit"):
        cycle.write(RUN / f"{mode}_result.json", solve(auth, mode))
    else:
        with patch.object(cycle, "READBACK", pair.volume.ENTRY):
            if mode == "close":
                cycle.close(DOC, RUN, ENTRY, findings)
            else:
                require(mode == "recover_backup", "unknown_mode")
                cycle.archive(DOC, RUN, ENTRY, recovery=True)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    main(mode)
