"""Native execution for the registered South Inner crossover."""

import os
from importlib.metadata import version
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_south_inner_900_crossover as registered
import memory_weighted_t786_prefix_ppo_recovery as recovery


replay, cycle, core, pair = registered.replay, registered.cycle, registered.core, registered.pair
prior, native = replay.prior, replay.native
DOC, RUN, UNIT = registered.DOC, registered.RUN, registered.UNIT
CAP, HOLD, FORK, FORK_STEP = registered.CAP, registered.HOLD, registered.FORK, registered.FORK_STEP
ENTRY = Path(__file__).resolve()
INPUT_LOCK = DOC / "NATIVE_INPUT_LOCK.json"
VERIFICATION = DOC / "NATIVE_ENTRY_VERIFICATION.json"
LAUNCH_AUTHORIZATION = DOC / "NATIVE_LAUNCH_AUTHORIZATION.json"
HISTORY = prior.frozen.HISTORY
save_arrays = prior.frozen.save_arrays


class ContractViolation(RuntimeError):
    """The native state or command diverged from the registered evidence."""


def require(condition, field):
    if not condition:
        raise ContractViolation(field)


def capture_boundary(session, integration, hidden, packet):
    return dict(integration=integration(session.env).copy(), packet=packet.copy(),
                previous=session.previous.copy(), clock_s=np.asarray(session.env.data.time),
                hidden_before=hidden.numpy().copy(),
                **dict(zip(HISTORY, session.w.get(session.env), strict=True)))


def replay_prefix(session, source, actor, torch, integration, emit, guard):
    trace = source["trace"]
    replay.start_actor(actor)
    hidden = None
    for k in range(FORK):
        guard()
        packet = session.packet().copy()
        require(session.steps == k * HOLD and not session.done(), "prefix_step_or_terminal")
        require(core.same(packet, trace["packets"][k]), "prefix_packet")
        _, hidden = replay.step_actor(actor, torch, packet, hidden)
        if k == FORK - 1:
            boundary = capture_boundary(session, integration, hidden, packet)
            boundary["hidden"] = boundary.pop("hidden_before")
            require(boundary.keys() == source["fork"].keys(), "step_800_snapshot_fields")
            for name, archived in source["fork"].items():
                require(core.same(boundary[name], archived), "step_800_" + name)
        emit(packet, trace["actions"][k].copy())
        require(session.steps == (k+1)*HOLD and not session.done(), "prefix_count_or_terminal")
        if k < FORK - 1:
            require(core.same(session.digests[-1], trace["digests"][k]), f"hold_{k}_digest")
    return hidden


def check_boundary(snapshot, source, arm, expected):
    trace, episode = source["trace"], source["episode"]
    integral = snapshot["integration"]
    require(integral.shape == (203,) and integral.dtype == np.float64 and np.isfinite(integral).all(),
            "integration_shape_or_dtype")
    require(abs(snapshot["clock_s"].item() - FORK_STEP * .002) < 1e-8, "handoff_clock")
    require(core.same(snapshot["previous"], trace["actions"][FORK-1]), "previous_command")
    for name in HISTORY:
        require(core.same(snapshot[name], episode[name][FORK]), "handoff_" + name)
    require(native.archive_hold_digest(episode, FORK-1, integral) == arm["hold_8_sha256"],
            "step_900_integration_digest")
    require(core.same(snapshot["packet"], trace["packets"][FORK])
            and core.sha(snapshot["packet"].tobytes()) == expected["packet_9_sha256"] == arm["packet_9_sha256"],
            "first_packet")
    before = snapshot["hidden_before"]
    require(before.shape == (1, 1, 64) and before.dtype == np.float64
            and core.sha(before.tobytes()) == expected["hidden_before_packet_9_sha256"],
            "hidden_before_packet_9")


def check_first_command(hidden, action, expected):
    require(hidden.shape == (1, 1, 64) and hidden.dtype == np.float64
            and core.sha(hidden.tobytes()) == expected["hidden_after_packet_9_sha256"],
            "hidden_after_packet_9")
    require(core.same(action, np.array(expected["first_drive_steer"], dtype=np.float32))
            and core.sha(action.tobytes()) == expected["first_command_sha256"], "first_command")


def dispatch_handoff(session, source, arm, expected, hidden, integration, advance, emit, save, guard):
    guard()
    require(session.steps == session.env.step_count == FORK_STEP and not session.done(), "handoff_step_or_terminal")
    packet = session.packet().copy()
    state = capture_boundary(session, integration, hidden, packet)
    try:
        require(session.digests[-1].tobytes().hex() == arm["hold_8_sha256"], "hold_8_digest")
        check_boundary(state, source, arm, expected)
        action, next_hidden = advance(packet, hidden)
        state["hidden"] = next_hidden.numpy().copy()
        state["first_command"] = action.copy()
        check_first_command(state["hidden"], action, expected)
    except ContractViolation:
        save("FAILED_HANDOFF.npz", state)
        raise
    save("fork.npz", state)
    guard()
    emit(packet, action)
    return next_hidden


def actor_for(logic, source, expected_policy, backbone):
    torch = logic.L.torch
    saved = torch.load(source["batch"], map_location="cpu", weights_only=True)
    require(logic.L.M.digest(saved) == source["meta"]["state_sha256"], "checkpoint_state")
    actor = logic.L.make_actor().eval().requires_grad_(False)
    logic.L.set_adapters(actor, saved["adapters"])
    require(actor.phash() == saved["policy"] == expected_policy, "continuation_policy")
    require(logic.L.M.L.fixed_hash(actor) == backbone, "frozen_backbone")
    return actor


def collect(auth, root, source, arm, expected, session, worker, actor, torch, folder, guard):
    env = session.env
    integration = worker["owner"].E.N.K.R.integration
    home, domain, field = prior.domain(auth, "main", root)
    base_charge = session.physics
    packets, actions, starts, poses, flags = [], [], [], [], []
    last = failure = None
    with (folder/"PHYSICS_COUNT.u8").open("xb", buffering=0) as ledger:
        def charge():
            nonlocal last
            ledger.write(b"\x01")
            base_charge()
            step = session.steps
            require(0 < step == env.step_count <= CAP and abs(env.data.time - step*.002) < 1e-8,
                    "native_step_count_or_clock")
            pose = env.data.qpos[prior.extended.POSTURE]
            mark = (bool(session.info.get("collision")), bool(session.info.get("reach_goal")),
                    bool(session.trunc), bool(env._collision()))
            poses.append(pose)
            flags.append(mark)
            last = prior.extended.check_row(np.asarray([step, step*.002, *pose, *mark]), home, domain, field, False)
            if prior.extended.inadmissible(last):
                raise prior.extended.AdministrativeStop("First inadmissible physical step")

        def emit(packet, action):
            packets.append(packet.copy())
            actions.append(action.copy())
            starts.append(session.steps)
            session.step(forced=action)

        session.physics = charge
        advance = lambda packet, hidden: replay.step_actor(actor, torch, packet, hidden)
        try:
            require(session.q is None and core.inspect_reset(session) == source["reset"] == auth["scene_and_reset"],
                    "reset_identity_or_execution_owner")
            require(core.same(integration(env), source["episode"]["initial_native_integration"]), "reset_integration")
            require(session.cap == env.max_steps == CAP and env.frame_skip == 1 and env.model.opt.timestep == .002
                    and env.success_radius == .2 and not env._collision(), "native_reset_contract")
            cols = [int(env.model.jnt_qposadr[env.model.joint(f"fr3_joint{i}").id]) for i in range(1, 8)]
            require(cols == prior.extended.POSTURE[7:]
                    and not prior.extended.domain_violations(env.data.qpos, cols, home, domain, False), "reset_domain")
            with torch.inference_mode():
                hidden = replay_prefix(session, source, actor, torch, integration, emit, guard)
                hidden = dispatch_handoff(session, source, arm, expected, hidden, integration, advance, emit,
                                          lambda name, state: save_arrays(folder/name, state), guard)
                while not session.done():
                    guard()
                    packet = session.packet().copy()
                    action, hidden = advance(packet, hidden)
                    emit(packet, action)
            require(replay.outcome(last) in ("arrival", "collision", "timeout"), "terminal_flags")
            episode = session.arrays(actor_fields=False)
            save_arrays(folder/"episode.npz", dict(episode, scene=np.asarray(session.scene), goal=session.goal.copy()))
        except Exception as exc:
            failure = dict(kind=type(exc).__name__, detail=str(exc))
        finally:
            session.physics = base_charge
            tape = {key: np.asarray([row[key] for row in actor.tape]) for key in prior.TAPE}
            save_arrays(folder/"commands.npz", dict(packets=np.asarray(packets, dtype=np.float32).reshape(-1, 120),
                actions=np.asarray(actions, dtype=np.float32).reshape(-1, 2), starts=np.asarray(starts, dtype=np.int64),
                digests=np.asarray(session.digests, dtype=np.uint8).reshape(-1, 32), **tape))
            save_arrays(folder/"physics.npz", dict(poses=np.asarray(poses).reshape(-1, len(prior.extended.POSTURE)).T,
                flags=np.asarray(flags, dtype=np.uint8).reshape(-1, 4)))
            cycle.write(folder/"ACCOUNT.json", dict(physics=session.steps, last_step=last,
                        completed_holds=len(session.rows), failure=failure))
    return failure


def job_for(arm):
    return dict(id=f"arm_{arm['arm']}", arm=arm["arm"], key="south", seed=None, prefix=FORK)


def execute(auth, root, pairs, expected, logic, runtime, guard, backbone):
    session_type, worker = runtime
    for (source, receiver, arm), receipt in zip(pairs, expected, strict=True):
        guard()
        actor = actor_for(logic, receiver, arm["continuation_policy_sha256"], backbone)
        job = job_for(arm)
        folder = RUN/job["id"]
        folder.mkdir()
        cycle.write(folder/"ATTEMPT.json", dict(job, policy=actor.phash(), reset=source["reset"]))
        try:
            session = recovery.open_session("south", root, session_type, worker, guard, False, folder)
        except Exception as exc:
            cycle.write(folder/"OPEN_FAILURE.json", dict(kind=type(exc).__name__, detail=str(exc)))
            break
        try:
            failure = collect(auth, root, source, arm, receipt, session, worker, actor, logic.L.torch, folder, guard)
        finally:
            session.close()
        if failure is not None:
            break


def audit_arm(auth, role, root, source, arm, expected, logic, actor, folder, guard):
    job = job_for(arm)
    if not folder.exists():
        return dict(job, attempted=False, outcome="missing", physics=0)
    if (folder/"OPEN_FAILURE.json").exists():
        return dict(job, attempted=True, outcome="missing", physics=0, failure=cycle.read(folder/"OPEN_FAILURE.json"))
    account = cycle.read(folder/"ACCOUNT.json")
    trace, phys = (pair.load_npz(folder/name) for name in ("commands.npz", "physics.npz"))
    require((folder/"PHYSICS_COUNT.u8").read_bytes() == bytes([1])*account["physics"], "physics_ledger")
    require(0 <= account["physics"] <= CAP and phys["poses"].shape[1] == len(phys["flags"]) == account["physics"],
            "physics_shape")
    require(account["completed_holds"] == len(trace["digests"]), "completed_holds")
    snapshot = folder/"fork.npz"
    if snapshot.exists():
        proof = pair.load_npz(snapshot)
        check_boundary(proof, source, arm, expected)
        check_first_command(proof["hidden"], proof["first_command"], expected)
        states, actions, _ = registered.archived_handoff(actor, logic.L.torch, trace["packets"]
            if len(trace["packets"]) > FORK else np.concatenate((trace["packets"], proof["packet"][None])),
            role == "audit")
        require(core.same(states[FORK-1], proof["hidden_before"]) and core.same(states[FORK], proof["hidden"])
                and core.same(actions[FORK], proof["first_command"]), "independent_handoff")
        if len(trace["actions"]) > FORK:
            require(core.same(trace["actions"][FORK], proof["first_command"]), "recorded_first_command")
    else:
        require(len(trace["actions"]) <= FORK and account["physics"] <= FORK_STEP, "unverified_command")
    failure = account["failure"]
    if failure is not None:
        last = None
        if account["physics"] and len(phys["flags"]):
            home, domain, field = prior.domain(auth, role, root)
            step = account["physics"]
            last = prior.extended.check_row(np.asarray([step,step*.002,*phys["poses"][:,-1],*phys["flags"][-1]]),
                                            home, domain, field, role == "audit")
            require(last == account["last_step"], "partial_terminal_evidence")
        outcome = replay.outcome(last) if failure["kind"] == "AdministrativeStop" else "missing"
        return dict(job, attempted=True, outcome=outcome, physics=account["physics"], failure=failure)
    require(snapshot.exists(), "missing_handoff_snapshot")
    archive = dict(source["episode"], hold_hash=source["trace"]["digests"])
    with patch.object(prior.extended, "check_row", recovery.adapted_row):
        result, _ = prior.verify(auth, role, job, actor, logic.L.torch, folder, guard,
                                 (root, source["reset"], archive, proof, None))
    require(result["outcome"] == replay.outcome(account["last_step"]), "terminal_agreement")
    poses = phys["poses"].T[FORK_STEP:]
    steps = np.arange(FORK_STEP+1, account["physics"]+1)
    result["terminal_progress"] = replay.describe(np.column_stack((steps, steps*.002, poses)), root["goal"], "south")
    return dict(result, attempted=True, handoff_verified=True)


def locked_inputs():
    auth = cycle.read(registered.REGISTRATION)
    lock = cycle.read(INPUT_LOCK)
    receipt = cycle.read(DOC/"PREFLIGHT.json")
    require(auth["state"] == "REGISTERED" and not auth["native_launch_authorized"], "original_registration")
    require(lock["registration_sha256"] == receipt["registration_sha256"] == cycle.file_sha(registered.REGISTRATION)
            and lock["preflight_sha256"] == cycle.file_sha(DOC/"PREFLIGHT.json")
            and receipt["main_receipt_sha256"] == cycle.file_sha(DOC/"PREFLIGHT_MAIN.json"), "preflight_receipt_link")
    require(receipt["state"] == "ZERO_PHYSICS_PREFLIGHT_PASS" and receipt["independent_bitwise_agreement"]
            and receipt["native_physics_steps"] == receipt["native_initializations"] == receipt["optimizer_updates"] == 0,
            "preflight_receipt_status")
    require(lock["runtime_versions"] == runtime_versions(), "native_runtime_versions")
    for name, digest in {**auth["inputs_sha256"], **lock["native_inputs_sha256"]}.items():
        require(not any(word in name for word in cycle.FORBIDDEN)
                and cycle.file_sha(cycle.ROOT/name) == digest, name)
    for arm, row in zip(auth["arms"], receipt["arms"], strict=True):
        require(all(arm[key] == row[key] for key in ("arm", "continuation_policy_sha256", "packet_9_sha256")),
                "preflight_arm_identity")
    require(auth["handoff_decision"] == FORK and auth["fork_step"] == FORK_STEP
            and auth["max_native"] == auth["max_continuations"] == len(auth["arms"]) == 2
            and auth["max_physics"] == receipt["max_physics"] == 2*CAP == 69394
            and auth["max_physics_per_arm"] == CAP and auth["max_optimizer_steps"] == 0, "fixed_budget")
    return auth, lock, receipt


def runtime_versions():
    return dict(python=list(sys.version_info[:3]), numpy=version("numpy"),
                torch=version("torch"), mujoco=version("mujoco"))


def launch_contract():
    auth, lock, receipt = locked_inputs()
    proof = cycle.read(VERIFICATION)
    require(LAUNCH_AUTHORIZATION.is_file(), "native_launch_not_authorized")
    allowed = cycle.read(LAUNCH_AUTHORIZATION)
    require(proof["state"] == "NATIVE_ENTRY_ZERO_PHYSICS_PASS" and proof["input_lock_sha256"] == cycle.file_sha(INPUT_LOCK)
            and proof["native_physics_steps"] == proof["native_initializations"] == proof["optimizer_updates"] == 0,
            "native_entry_verification")
    require(allowed == dict(state="AUTHORIZED", unit=UNIT, verification_sha256=cycle.file_sha(VERIFICATION),
                            registration_sha256=cycle.file_sha(registered.REGISTRATION),
                            max_native=2, max_physics=69394), "explicit_launch_authorization")
    auth["inputs_sha256"].update(lock["native_inputs_sha256"])
    for path in (registered.REGISTRATION, INPUT_LOCK, VERIFICATION, LAUNCH_AUTHORIZATION, DOC/"PREFLIGHT.json"):
        auth["inputs_sha256"][registered.rel(path)] = cycle.file_sha(path)
    return auth, receipt


def solve(auth, receipt, role):
    guard_offline = cycle.worker_guard(RUN, auth, role)
    status = cycle.read(RUN/"PROGRESS.json")
    root, sources, arms = registered.paired_inputs()
    require(arms == auth["arms"], "fixed_arms")
    pairs = list(zip(sources, reversed(sources), arms, strict=True))
    expected = receipt["arms"]
    backbone = receipt["fixed_backbone_sha256"]
    ready = RUN/"NATIVE_DONE.json"
    if role == "main":
        work = RUN/"native"
        work.mkdir()
        deadline = status["roles_deadline_epoch"] - 184
        guard = cycle.runner.front.make_guard(deadline)
        logic, _, session_type, worker = native.setup(work, deadline)
        os.sched_setaffinity(0, {auth["role_cpus"][role]})
        logic.L.torch.optim.Optimizer.__init__ = core.forbid
        try:
            execute(auth, root, pairs, expected, logic, (session_type, worker), guard, backbone)
        finally:
            require(logic.Native.close() == os.getpid(), "native_close")
        pending = RUN/"NATIVE_DONE.pending.json"
        cycle.write(pending, dict(epoch=time.time()))
        pending.rename(ready)
    else:
        _, logic, _, _ = registered.modules()
        os.sched_setaffinity(0, {auth["role_cpus"][role]})
        replay.install_offline_guard(logic)
        logic.L.torch.optim.Optimizer.__init__ = core.forbid
        while not ready.exists():
            guard_offline()
            time.sleep(.2)
    guard = cycle.runner.front.make_guard(min(status["roles_deadline_epoch"] - 4,
                        cycle.read(ready)["epoch"] + 180), audit=True)
    rows = []
    for (source, receiver, arm), row in zip(pairs, expected, strict=True):
        guard()
        actor = actor_for(logic, receiver, arm["continuation_policy_sha256"], backbone)
        rows.append(audit_arm(auth, role, root, source, arm, row, logic, actor, RUN/job_for(arm)["id"], guard))
    physics = sum(row["physics"] for row in rows)
    require(physics <= auth["max_physics"] and sum(row["attempted"] for row in rows) <= auth["max_native"],
            "aggregate_native_budget")
    outcomes = tuple(row["outcome"] for row in rows)
    if all(value in ("arrival", "collision", "timeout") for value in outcomes):
        arrived = tuple(value == "arrival" for value in outcomes)
        interpretation = {(True, False): "both_flip", (False, True): "neither_flips"}.get(arrived, "one_flips")
    else:
        interpretation = "incomplete_pair"
    return dict(state="SOUTH_900_CROSSOVER_AUDITED", arms=rows, interpretation=interpretation,
                native_physics_steps=physics, optimizer_steps=0)


def findings(result, status):
    status["qualification_state"] = result["interpretation"] if result else "incomplete_pair"
    if result is None:
        return "# 南内带第 900 步交叉续行\n\n执行或独审未完成，详见执行记录和各臂原件。\n"
    lines = ["# 南内带第 900 步交叉续行", "", "| 臂 | 原生终局或缺测 | 实际步数 |", "|---|---|---|"]
    lines.extend(f"| {row['arm']} | {row['outcome']} | {row['physics']} |" for row in result["arms"])
    return "\n".join(lines) + f"\n\n合计 {result['native_physics_steps']:,} 步。配对判读为 `{result['interpretation']}`。\n"


def main(mode):
    require(__debug__, "assertions_required_by_native_dependencies")
    auth, receipt = launch_contract()
    if mode == "launch":
        registered.quiet()
        cycle.service.launch(UNIT.removesuffix(".service"), "14-15", auth["total_computation_limit_s"] + 5,
                             (ENTRY, "supervise"), DOC/"LAUNCH.json")
    elif mode == "supervise":
        cutoff = time.time() + 10
        while not (DOC/"LAUNCH.json").exists() and time.time() < cutoff:
            time.sleep(.05)
        launch = cycle.read(DOC/"LAUNCH.json")
        require(launch["unit"] == UNIT and launch["pid"] == os.getpid()
                and str(launch["startticks"]) == cycle.service.startticks(os.getpid()), "launch_identity")
        now = launch["epoch"]
        auth.update(start_epoch=now, scout_wait_stop_epoch=now+auth["admission_limit_s"],
                    stop_epoch=now+auth["total_computation_limit_s"])
        with patch.multiple(cycle.runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY), cycle.pause_on_overlap(cycle.runner, RUN):
            cycle.runner.supervise(auth)
    elif mode in ("main", "audit"):
        cycle.write(RUN/f"{mode}_result.json", solve(auth, receipt, mode))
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
