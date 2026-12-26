"""Fixed, separately authorized Stage diagnostic for the east-extension cylinders."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_alternating_cylinders_zero_step as east
import memory_weighted_north_wall_800_first_steer as lifecycle

cycle, pair, core = lifecycle.cycle, lifecycle.pair, lifecycle.core
shared, north, replay = lifecycle.shared, lifecycle.north, lifecycle.replay
crossover = shared.crossover
require, ContractViolation, digest = shared.require, shared.ContractViolation, shared.digest
HISTORY = crossover.HISTORY
DECISION, HOLD, CAP = 139, 100, 34_697
FORK, RESUME = DECISION * HOLD, (DECISION + 1) * HOLD
ENTRY = Path(__file__).resolve()
DOC = cycle.DOC / "east_extension_13900_signed_steer"
RUN = cycle.RUN / DOC.name
PREP = RUN.with_name(DOC.name + "_preflight")
DRAFT = cycle.DOC / "EAST_EXTENSION_13900_SIGNED_STEER_PREREG_DRAFT.md"
UNIT = "stage-east-extension-13900-signed-steer.service"
REGISTRATION = DOC / "AUTHORIZATION.json"
LAUNCH_AUTHORIZATION = DOC / "NATIVE_LAUNCH_AUTHORIZATION.json"
LOCK, VERIFICATION = PREP / "NATIVE_INPUT_LOCK.json", PREP / "PREFLIGHT.json"
BUDGET = shared.BUDGET | dict(max_replay_per_arm=FORK, max_autonomous_per_arm=CAP - RESUME)
RESOURCES = shared.RESOURCES
POLICY_SHA = "31e2b8176e0a2f98aa1c67a4666b3937902a265a24ed1c7b09173d090c9eef05"
PACKET_SHA = "832ad9be6d23a175fdb8659d114ffa0febaf016f33e32054402e0b8c33a47b93"
HOLD_SHA = "661d3a18106d8568050bccdc60d509b37591bc63a8ca28a57aceaf4e98db72bc"
ACTION_SHAS = (
    "b3722541c8321eba51f3e8b3b81ea857d7360cdec118f18abd00393d836feefe",
    "a915c6ec46a09fefe09b561a13fcba2b8779fd93864705c5fe1a1523268f4a3d",
    "4cd792cc85795661d0b3052199907932be63f94f1e90b29979f08cff5022aed6",
)
SOURCE_DOC = cycle.DOC / "east_extension_alternating_cylinders_endpoints"
SOURCE_RUN = cycle.RUN / SOURCE_DOC.name


def source_inputs():
    require(cycle.file_sha(DRAFT) == "af836dc949bfe880843020f736e923d7518a0aab152e3408080f8f272b1dfcbf",
            "fixed_draft")
    paths = [SOURCE_RUN / "audit" / name for name in
             ("commands.npz", "complete_episode.npz", "physics.f64", "ACCOUNT.json", "ATTEMPT.json")]
    source_index = cycle.verified_index(SOURCE_DOC, paths)
    for path, expected in zip((*paths[:3], source_index[0], core.ADAPTED), (
            "f3e7168adcf04f4a1bc8cae72aa06840b4c6d0345e1538b30291459c0f40a751",
            "6cc1f92a9fb3b756f83c0332c0084cccfae0386957f742f87f9f0eaeec043b22",
            "d72fbc8d32bf1126af0b4ac4c216bbcdfe4a1f2b3bf651c96f206869f4da0b20",
            "8c35ae46d7aca812902e2c6a53ba787c97b7f5c4a7ec49848b404231575cabdb",
            "2ce98eb607d9806ba9aa497e1d98b3b69ed869ccd7196051aad2d34d656fb45c"), strict=True):
        require(cycle.file_sha(path) == expected, f"fixed_archive:{path.name}")
    parent_path = SOURCE_DOC / "AUTHORIZATION.json"
    parent = cycle.read(parent_path)
    root_path = cycle.ROOT / parent["root_file"]
    root = cycle.read(root_path)
    require(root["id"] == "train_east_extension_alternating_cylinders" and root["split"] == "training_only"
            and root["seed"] == 202612077220 and root["cap"] == CAP
            and parent["policies"][1] == POLICY_SHA, "fixed_root_and_policy")
    zero_path = east.RUN / "audit_factory" / "ZERO_STEP.json"
    zero_results = [cycle.ROOT / parent["zero_step"][role] for role in ("main", "audit")]
    zero_index = cycle.verified_index(east.DOC, [zero_path, *zero_results])
    static_index = cycle.verified_index(root_path.parent, [root_path])
    zero = cycle.read(zero_path)
    old, episode = (pair.load_npz(path) for path in paths[:2])
    account, attempt = (cycle.read(path) for path in paths[3:])
    trace = dict(zip(("packets", "actions", "starts", "digests"),
                     (old[k] for k in ("packets", "commands", "start_steps", "completed_hold_hashes")), strict=True))
    counts = episode["native_counts"]
    terminal = account["last_step"]
    require(attempt["reset"] == zero["reset"] and attempt["weight"] == 1 and attempt["cap"] == CAP
            and account["physics"] == counts.sum() == 16_211 and account["completed_holds"] == len(counts)
            and counts[-1] == 11 and (counts[:-1] == HOLD).all()
            and not episode["end_flags"][:-1].any() and episode["end_flags"][-1].tolist() == [1, 0, 0]
            and terminal["raw_collision"] and not terminal["raw_arrival"] and not terminal["raw_timeout"]
            and not terminal["boundary_sides"] and not terminal["domain"] and not terminal["contact_disagrees"],
            "archived_nominal_terminal")
    require(core.same(trace["starts"], np.arange(len(counts), dtype=np.int64) * HOLD)
            and core.same(trace["packets"], episode["states"]) and core.same(trace["actions"], episode["actions"])
            and core.same(trace["digests"], episode["hold_hash"])
            and core.same(np.asarray(zero["integral"]), episode["initial_native_integration"])
            and core.same(np.asarray(zero["observation"], dtype=np.float32), trace["packets"][0])
            and digest(trace["packets"][DECISION]) == PACKET_SHA
            and trace["digests"][DECISION - 1].tobytes().hex() == HOLD_SHA, "archived_prefix")
    nominal = trace["actions"][DECISION]
    commands = []
    for delta in (-.03, .03):
        command = nominal.copy()
        command[1] = np.float32(np.clip(float(nominal[1]) + delta, -1., 1.))
        commands.append(command)
    require(tuple(map(digest, (nominal, *commands))) == ACTION_SHAS, "fixed_signed_actions")
    heights = [cycle.ROOT / parent["height_domain"][role] for role in ("main", "audit")]
    evidence = [*paths, *source_index, *zero_index, *static_index, *zero_results,
                zero_path, parent_path, root_path, *heights, core.ADAPTED, DRAFT]
    return root, dict(reset=zero["reset"], episode=episode, trace=trace), commands, parent, evidence


def job(arm):
    return dict(arm=arm, id=f"arm_{arm}", kind=("negative", "positive")[arm - 1], prefix=DECISION)


def contexts_for(source, commands, proof):
    trace = source["trace"]
    hidden = np.asarray(proof["hidden_after"], dtype=np.float64)
    require(hidden.shape == (1, 1, 64) and np.isfinite(hidden).all()
            and digest(hidden) == proof["hidden_after_sha256"]
            and proof["original_command_sha256"] == ACTION_SHAS[0], "sealed_policy_state")
    snapshot = dict(packet=trace["packets"][DECISION], previous=trace["actions"][DECISION - 1],
                    prefix_digest=HOLD_SHA, hidden_before_sha256=proof["hidden_before_sha256"],
                    hidden=hidden, old_command=trace["actions"][DECISION])
    common = {}
    return [dict(job(i), source=source, snapshot=snapshot, command=command, common=common,
                 command_sha256=ACTION_SHAS[i]) for i, command in enumerate(commands, 1)]


def check_integral(state, step):
    integral = state["integration"]
    require(integral.shape == (203,) and integral.dtype == np.float64 and np.isfinite(integral).all()
            and integral[0] == state["clock_s"].item() and abs(integral[0] - step * .002) < 1e-8,
            f"integral_{step}")


def check_fork(state, source, snapshot):
    check_integral(state, FORK)
    require(core.same(state["packet"], snapshot["packet"]), "fork_packet")
    require(core.same(state["previous"], snapshot["previous"]), "fork_previous")
    require(all(core.same(state[k], source["episode"][k][DECISION]) for k in HISTORY), "fork_history")
    require(north.archive_hold_digest(source["episode"], DECISION - 1, state["integration"])
            == snapshot["prefix_digest"], "fork_integral_digest")
    require(digest(state["hidden_before"]) == snapshot["hidden_before_sha256"], "fork_hidden_before")


def direct_proposal(actor, torch, packet, hidden):
    normalized = actor.normalized(torch.from_numpy(packet[None]))
    encoded, updated = actor.core(actor.encoder(normalized)[None], hidden)
    command = actor.location(encoded[0], normalized)[0].numpy().clip(-1, 1).astype(np.float32)
    return command, updated


def measured_hold_digest(session, state):
    from t665_native import Base

    namespace = Base.F.FieldSession.step.__globals__
    record = {key: np.asarray(value) for key, value in zip(namespace["NAMES"], session.rows[-1], strict=True)}
    record.update(zip(HISTORY, session.hist[-1], strict=True))
    record.update(next_history=tuple(state[k] for k in HISTORY), integration=state["integration"],
                  ownership=0, hidden_before=None, hidden_after=None, actor_proposal=None)
    return namespace["digest"](record)


def run_holds(session, context, actor, torch, integration, emit, save, guard):
    source, snapshot, command = (context[k] for k in ("source", "snapshot", "command"))
    trace = source["trace"]
    replay.start_actor(actor)
    hidden = None
    with torch.inference_mode():
        for index in range(DECISION):
            guard()
            packet = session.packet().copy()
            require(session.steps == session.env.step_count == index * HOLD and not session.done()
                    and core.same(packet, trace["packets"][index]), f"prefix_packet:{index}")
            original, hidden = replay.step_actor(actor, torch, packet, hidden)
            require(core.same(original, trace["actions"][index]), f"prefix_proposal:{index}")
            emit(packet, original)
            require(session.steps == (index + 1) * HOLD and not session.done()
                    and core.same(session.digests[-1], trace["digests"][index]), f"prefix_digest:{index}")

        guard()
        require(session.steps == session.env.step_count == FORK and session.pn == HOLD and not session.done()
                and len(session.rows) == DECISION, "fork_step_count")
        packet = session.packet().copy()
        state = crossover.capture_boundary(session, integration, hidden, packet)
        try:
            check_fork(state, source, snapshot)
            common = context["common"]
            if common:
                require(all(core.same(value, common[key]) for key, value in state.items()), "paired_fork_state")
            original, hidden = replay.step_actor(actor, torch, packet, hidden)
            state.update(hidden=hidden.numpy().copy(), original_command=original.copy(),
                         executed_command=command.copy())
            require(core.same(original, snapshot["old_command"]), "fork_original_proposal")
            require(core.same(state["hidden"], snapshot["hidden"]), "fork_hidden_after")
            require(digest(command) == ACTION_SHAS[context["arm"]] == context["command_sha256"]
                    and core.same(command[:1], original[:1]), "fork_replacement")
        except ContractViolation:
            save("FAILED_13900.npz", state)
            raise
        if not common:
            common.update((k, v.copy()) for k, v in state.items() if k != "executed_command")
        save("fork.npz", state)
        guard()
        emit(packet, command)

        guard()
        require(FORK < session.steps == session.env.step_count <= RESUME
                and abs(session.env.data.time - session.steps * .002) < 1e-8, "resume_step_clock")
        if session.done():
            require(session.pn == session.steps - FORK and core.same(session.previous, command),
                    "intervention_terminal_ledger")
            return
        packet = session.packet().copy()
        state = crossover.capture_boundary(session, integration, hidden, packet)
        try:
            require(session.steps == RESUME and session.pn == HOLD and len(session.rows) == DECISION + 1,
                    "resume_hold_count")
            require(core.same(state["previous"], command), "resume_actual_previous")
            require(packet.shape == (120,) and packet.dtype == np.float32 and np.isfinite(packet).all()
                    and core.same(packet[117:], np.r_[command, np.float32(1.)]), "resume_packet_previous")
            row = session.rows[-1]
            require(row[2] == HOLD and core.same(row[1], command) and core.same(row[3], packet)
                    and not any(row[6]), "resume_completed_hold")
            check_integral(state, RESUME)
            require(measured_hold_digest(session, state) == session.digests[-1].tobytes().hex(),
                    "resume_live_integral_digest")
            require(core.same(state["hidden_before"], snapshot["hidden"]), "resume_hidden_before")
            expected, expected_hidden = direct_proposal(actor, torch, packet, hidden.clone())
            proposed, updated = replay.step_actor(actor, torch, packet, hidden)
            state.update(hidden=updated.numpy().copy(), autonomous_command=proposed.copy(),
                         previous_count=np.asarray(session.pn, dtype=np.int64))
            require(np.isfinite(proposed).all() and core.same(proposed, expected), "resume_proposal")
            require(np.isfinite(state["hidden"]).all() and core.same(state["hidden"], expected_hidden.numpy()),
                    "resume_hidden_after")
        except ContractViolation:
            save("FAILED_14000.npz", state)
            raise
        save("resume.npz", state)
        guard()
        emit(packet, proposed)
        hidden = updated
        while not session.done():
            guard()
            require(session.steps < CAP, "arm_step_cap")
            packet = session.packet().copy()
            proposed, hidden = replay.step_actor(actor, torch, packet, hidden)
            emit(packet, proposed)


def execute(auth, root, contexts, logic, session_type, worker, guard):
    integration = worker["owner"].E.N.K.R.integration
    _, actor, _ = core.load_models(logic, auth)
    reset_job, = core.jobs(dict(roots=[root]))
    reset_job.update(fullfield_start_pose=[*root["start"], root["start_yaw_rad"]],
                     stage_field_xy=[root["field_xy_m"][key] for key in ("lower", "upper")])
    for context in contexts:
        guard()
        row = job(context["arm"])
        folder = RUN / row["id"]
        folder.mkdir()
        cycle.write(folder / "ATTEMPT.json", dict(row, policy=actor.phash(), reset=context["source"]["reset"]))
        try:
            session, *_ = east.open_training_session(session_type, worker, reset_job, root, guard, lambda: None, False)
        except Exception as exc:
            cycle.write(folder / "OPEN_FAILURE.json", dict(kind=type(exc).__name__, detail=str(exc)))
            break
        try:
            with patch.object(shared, "run_holds", run_holds):
                failure = shared.collect(auth, root, context, session, integration, actor, logic.L.torch, folder, guard)
        finally:
            session.close()
        if failure is not None:
            break


def locked_contract(allow_launch=False):
    if allow_launch:
        require(REGISTRATION.is_file() and LAUNCH_AUTHORIZATION.is_file(), "separate_native_authorization_required")
    require(not (PREP / "FAILED_PREFLIGHT.json").exists(), "failed_preflight_receipt")
    lock, proof = cycle.read(LOCK), cycle.read(VERIFICATION)
    require(lock["state"] == "EAST_13900_INPUTS_LOCKED" and lock["runtime_versions"] == crossover.runtime_versions()
            and proof["state"] == "EAST_13900_ZERO_PHYSICS_PASS" and proof["main_cold_byte_identical"]
            and proof["input_lock_sha256"] == cycle.file_sha(LOCK) and proof["budget"] == BUDGET
            and proof["native_initializations"] == proof["native_physics_steps"] == proof["optimizer_updates"] == 0,
            "sealed_zero_physics_preflight")
    for role in ("main", "audit"):
        require(cycle.file_sha(PREP / f"{role}_result.json") == proof["role_result_sha256"], "preflight_role_result")
    shared.verify_pins(lock["inputs_sha256"])
    root, source, commands, parent, _ = source_inputs()
    contexts = contexts_for(source, commands, proof["policy"])
    arms = [dict(job(c["arm"]), command_sha256=c["command_sha256"], executed_command=c["command"].tolist())
            for c in contexts]
    config = dict(state="REGISTERED", unit=UNIT, root_id=root["id"], seed=root["seed"], goal=root["goal"],
                  authorization_scope="registration_only", scene_and_reset=source["reset"], arms=arms,
                  policies=parent["policies"], height_domain=parent["height_domain"],
                  fork_step=FORK, fork_decision=DECISION, autonomous_after_step=RESUME,
                  draft_sha256=cycle.file_sha(DRAFT), input_lock_sha256=cycle.file_sha(LOCK),
                  verification_sha256=cycle.file_sha(VERIFICATION), pinned_paths=len(lock["inputs_sha256"]),
                  **BUDGET, **RESOURCES, inputs_sha256=lock["inputs_sha256"])
    if allow_launch:
        registered = cycle.read(REGISTRATION)
        require(all(registered.get(k) == value for k, value in config.items())
                and registered["native_launch_authorized"] is False, "registered_east_contract")
        require(cycle.read(LAUNCH_AUTHORIZATION) == dict(state="AUTHORIZED", unit=UNIT,
                registration_sha256=cycle.file_sha(REGISTRATION), verification_sha256=cycle.file_sha(VERIFICATION),
                max_native=2, max_physics=69_394), "separate_launch_authorization")
        config["inputs_sha256"] = config["inputs_sha256"] | {
            pair.relative(path): cycle.file_sha(path) for path in (REGISTRATION, LAUNCH_AUTHORIZATION, LOCK, VERIFICATION)}
    return config, root, contexts


def findings(result, status):
    lines = ["# 东界外错位双柱第 13,900 步正负转向复验", ""]
    status["qualification_state"] = result["interpretation"] if result else "incomplete_pair"
    if result is None:
        return "\n".join(lines + ["执行或独审未完成，已保留原件与步账。", ""])
    status.update(native_physics_steps=result["native_physics_steps"],
                  native_attempts=sum(row["attempted"] for row in result["arms"]),
                  native_physics_steps_by_arm=[row["physics"] for row in result["arms"]])
    lines.extend(["标称归档 T786 在 16,211 步原生碰撞。", "", "| 扰动臂 | 原生终局 | 步数 |",
                  "| --- | --- | ---: |"])
    lines.extend(f"| {row['kind']} | {row['outcome']} | {row['physics']} |" for row in result["arms"])
    lines.extend(["", f"合计 {result['native_physics_steps']:,} 步。判读为 {result['interpretation']}。", ""])
    return "\n".join(lines)


def main(mode):
    import memory_weighted_north_wall_800_first_steer_audit as lifecycle_audit
    from memory_weighted_east_extension_13900_signed_steer_audit import audit_pair

    with patch.multiple(lifecycle, DOC=DOC, RUN=RUN, ENTRY=ENTRY, UNIT=UNIT,
                        REGISTRATION=REGISTRATION, LAUNCH_AUTHORIZATION=LAUNCH_AUTHORIZATION,
                        locked_contract=locked_contract, execute=execute, findings=findings), patch.object(
                            lifecycle_audit, "audit_pair", audit_pair):
        lifecycle.main(mode)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    main(mode)
