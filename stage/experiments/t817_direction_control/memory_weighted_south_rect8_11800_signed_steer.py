"""Two fixed Stage continuations from the archived T786 south rectangle arrival."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_wall_800_first_steer as lifecycle
import memory_weighted_south_extension_rect8_eastbound_endpoints as endpoint
from memory_weighted_east_extension_13900_signed_steer import (
    check_integral, direct_proposal, measured_hold_digest,
)

cycle, pair, core = lifecycle.cycle, lifecycle.pair, lifecycle.core
shared, north, replay, crossover = lifecycle.shared, lifecycle.north, lifecycle.replay, lifecycle.crossover
require, ContractViolation, digest = shared.require, shared.ContractViolation, shared.digest
HISTORY = crossover.HISTORY
DECISION, HOLD, CAP = 118, 100, 34_697
FORK, RESUME = DECISION * HOLD, (DECISION + 1) * HOLD
ENTRY = Path(__file__).resolve()
DOC = cycle.DOC / "south_rect8_11800_signed_steer"
RUN = cycle.RUN / DOC.name
PREP = RUN.with_name(DOC.name + "_preflight")
DRAFT = cycle.DOC / "EAST_EXTENSION_OVERNIGHT_REVIEW_20261211.md"
UNIT = "stage-south-rect8-11800-signed-steer.service"
REGISTRATION = DOC / "AUTHORIZATION.json"
LAUNCH_AUTHORIZATION = DOC / "NATIVE_LAUNCH_AUTHORIZATION.json"
LOCK, VERIFICATION = PREP / "NATIVE_INPUT_LOCK.json", PREP / "PREFLIGHT.json"
BUDGET = shared.BUDGET | dict(max_replay_per_arm=FORK, max_autonomous_per_arm=CAP - RESUME)
RESOURCES = shared.RESOURCES
NOMINAL_HEX = "0efc693f22f1883e"
SIGNED_HEX = {"negative": "0efc693ff229733e", "positive": "0efc693f4b4d983e"}
OFFSETS = {"negative": -.03, "positive": .03}
PREFIX_DIGEST = "7abf039a7959d2819a479439b1c6ac6e7b16f6c175495e778084a72be38d1f52"
NOMINAL_STEPS = 15_509
SOURCE_POLICY = "31e2b8176e0a2f98aa1c67a4666b3937902a265a24ed1c7b09173d090c9eef05"


def signed_command(proposal, sign):
    result = proposal.copy()
    result[1] = np.float32(np.clip(float(proposal[1]) + OFFSETS[sign], -1., 1.))
    return result


def source_inputs():
    parent_path = endpoint.DOC / "AUTHORIZATION.json"
    attempt_dir = endpoint.RUN / "audit"
    files = [attempt_dir / name for name in (
        "commands.npz", "complete_episode.npz", "physics.f64", "ACCOUNT.json", "ATTEMPT.json",
    )]
    index = cycle.verified_index(endpoint.DOC, [parent_path, *files])
    require(cycle.file_sha(index[0]) == "18785d5271dc2f5f23cbd0d2d5c7cf6521b57ce5edb8e74e70a940e70fb7462f"
            and cycle.file_sha(DRAFT) == "1e94c23e6930c952f198f7005db73e39f9574604675f80323cd5cd40dc56fc3f",
            "fixed_source_and_draft")
    parent = cycle.read(parent_path)
    root_path = cycle.ROOT / parent["root_file"]
    root = cycle.read(root_path)
    require(cycle.file_sha(root_path) == "8b49e81260b21a160ab4c34f73c76472812f01430732c8193c5430fa4d16ed6f"
            and root["id"] == "train_south_extension_rect8_eastbound" and root["split"] == "training_only"
            and root["seed"] == 202612077219 and root["cap"] == CAP and parent["policies"][1] == SOURCE_POLICY,
            "fixed_training_root_and_policy")
    static_index = cycle.verified_index(root_path.parent, [root_path])
    zero_auth = endpoint.zero.DOC / "AUTHORIZATION.json"
    zero_file = endpoint.zero.RUN / "audit_factory" / "ZERO_STEP.json"
    audited_zero = [cycle.ROOT / parent["zero_step"][role] for role in ("main", "audit")]
    zero_index = cycle.verified_index(endpoint.zero.DOC, [zero_auth, zero_file, *audited_zero])
    departure_doc = cycle.DOC / "obstacle_departure_windows"
    departure_files = [cycle.RUN / departure_doc.name / f"{role}_result.json" for role in ("main", "audit")]
    departure_index = cycle.verified_index(departure_doc, departure_files)
    require(all(cycle.file_sha(path) == "42465687d35f57d9d8e82ba17542bc4b6a0cd8740852bcfeeec28469f65e8451"
                for path in departure_files), "fixed_departure_results")
    group, = [row for row in cycle.read(departure_files[0])["groups"] if row["root"] == root["id"]]
    arrival, = [arm for arm in group["arms"] if arm["arm"] == 1]
    require(group["obstacle"] == root["obstacle"] and arrival["original_outcome"] == "arrival"
            and arrival["departure"]["decision"] == DECISION and arrival["rays_missing"] == 0, "fixed_departure")

    archive, episode = (pair.load_npz(path) for path in files[:2])
    account, attempt = (cycle.read(path) for path in files[3:])
    trace = dict(packets=archive["packets"], actions=archive["commands"], starts=archive["start_steps"],
                 digests=archive["completed_hold_hashes"])
    reset = attempt["reset"]
    zero = cycle.read(zero_file)
    counts = episode["native_counts"]
    require(attempt["weight"] == 1 and attempt["cap"] == CAP and zero["reset"] == reset
            and account["physics"] == NOMINAL_STEPS == counts.sum()
            and account["completed_holds"] == account["attempted_holds"] == len(counts)
            and (counts[:-1] == HOLD).all() and counts[-1] == NOMINAL_STEPS % HOLD,
            "nominal_steps")
    terminal = account["last_step"]
    telemetry = np.fromfile(files[2], dtype="<f8").reshape(-1, endpoint.ROW_SIZE)
    require(len(telemetry) == NOMINAL_STEPS and not telemetry[:-1, 16:].any()
            and telemetry[-1, 16:].tolist() == [0, 1, 0, 0]
            and terminal == dict(step=NOMINAL_STEPS, domain=[], boundary_sides=[], contact_disagrees=False,
                                 raw_collision=False, raw_arrival=True, raw_timeout=False)
            and not episode["end_flags"][:-1].any() and episode["end_flags"][-1].tolist() == [0, 1, 0]
            and np.linalg.norm(telemetry[-1, 2:4] - root["goal"]) <= .2, "nominal_safe_arrival")
    require(core.same(trace["starts"], np.arange(len(counts), dtype=np.int64) * HOLD)
            and core.same(trace["packets"], episode["states"]) and core.same(trace["actions"], episode["actions"])
            and core.same(trace["digests"], episode["hold_hash"])
            and core.same(trace["packets"][1:, 117:119], trace["actions"][:-1])
            and core.same(np.asarray(zero["observation"], dtype=np.float32), trace["packets"][0])
            and core.same(np.asarray(zero["integral"]), episode["initial_native_integration"])
            and digest(episode["initial_native_integration"]) == reset["integration_sha256"]
            and digest(trace["packets"][0]) == reset["initial120_sha256"]
            and episode["scene"].item() == reset["scene_sha256"] and episode["goal"].tolist() == root["goal"],
            "nominal_identity_and_history")
    require(digest(trace["digests"][:DECISION]) == "62b7be921b9ccf2bfabf289c18a6043be2d1df341eee3e7b0f5ac2cae6f8b53b"
            and trace["digests"][DECISION - 1].tobytes().hex() == PREFIX_DIGEST
            and digest(trace["packets"][DECISION]) == "c44d9edc5eea4e66e719e411af8c8f640f2d4a9b78ca52dfa28a171afa75087f"
            and trace["actions"][DECISION].tobytes().hex() == NOMINAL_HEX
            and all(signed_command(trace["actions"][DECISION], sign).tobytes().hex() == value
                    for sign, value in SIGNED_HEX.items()), "locked_fork_commands")
    heights = [cycle.ROOT / name for name in parent["height_domain"].values()]
    closure_files = []
    for doc in (endpoint.DOC, root_path.parent, endpoint.zero.DOC, departure_doc):
        require(cycle.verified_close(doc, backup=False)["state"] == "INDEPENDENT_AUDIT_PASS",
                f"source_independent_audit:{doc.name}")
        closure_files.extend(path for name in ("EXECUTION.json", "LAUNCH.json", "TRANSPORT_LAUNCH.json")
                             if (path := doc / name).is_file())
    evidence = [ENTRY, DRAFT, parent_path, root_path, zero_auth, zero_file, core.ADAPTED, *files,
                *index, *static_index, *zero_index, *audited_zero, *departure_index, *departure_files, *heights, *closure_files]
    return root, dict(reset=reset, trace=trace, episode=episode), parent, evidence


def job(arm):
    return dict(arm=arm, id=f"arm_{arm}", kind=tuple(OFFSETS)[arm - 1], prefix=DECISION)


def contexts_for(source, policy):
    common = {}
    return [dict(job(arm), source=source, policy=policy, common=common)
            for arm in range(1, 3)]


def check_fork(session, context, state):
    source, policy = context["source"], context["policy"]
    trace = source["trace"]
    check_integral(state, FORK)
    require(core.same(state["packet"], trace["packets"][DECISION]), "fork_packet")
    require(core.same(state["previous"], trace["actions"][DECISION - 1]), "fork_previous")
    require(all(core.same(state[key], source["episode"][key][DECISION]) for key in HISTORY), "fork_history")
    measured = north.archive_hold_digest(source["episode"], DECISION - 1, state["integration"])
    require(measured == session.digests[-1].tobytes().hex() == PREFIX_DIGEST,
            "fork_integral_digest")
    require(digest(state["hidden_before"]) == policy["hidden_before_sha256"], "fork_hidden_before")


def handback_state(session, context, actor, torch, integration, hidden, command):
    require(session.steps == session.env.step_count == RESUME and session.pn == HOLD
            and len(session.rows) == len(session.digests) == DECISION + 1, "resume_hold_count")
    packet = session.packet().copy()
    state = crossover.capture_boundary(session, integration, hidden, packet)
    check_integral(state, RESUME)
    require(core.same(state["packet"], packet), "resume_captured_packet")
    require(core.same(state["previous"], command), "resume_actual_previous")
    require(packet.shape == (120,) and packet.dtype == np.float32 and np.isfinite(packet).all()
            and core.same(packet[117:], np.r_[command, np.float32(1.)]), "resume_packet_previous")
    row = session.rows[-1]
    require(row[2] == HOLD and core.same(row[1], command) and core.same(row[3], packet)
            and not any(row[6]), "resume_completed_hold")
    require(measured_hold_digest(session, state) == session.digests[-1].tobytes().hex(), "resume_live_integral_digest")
    require(digest(state["hidden_before"]) == context["policy"]["hidden_after_sha256"], "resume_hidden_before")
    expected, expected_hidden = direct_proposal(actor, torch, packet, hidden.clone())
    proposal, updated = replay.step_actor(actor, torch, packet, hidden)
    require(np.isfinite(proposal).all() and core.same(proposal, expected), "resume_proposal")
    require(np.isfinite(updated.numpy()).all() and core.same(updated.numpy(), expected_hidden.numpy()), "resume_hidden_after")
    state.update(hidden=updated.numpy().copy(), autonomous_command=proposal.copy(),
                 previous_count=np.asarray(session.pn, dtype=np.int64), previous_digest=session.digests[-1].copy())
    return packet, proposal, updated, state


def run_holds(session, context, actor, torch, integration, emit, save, guard):
    trace = context["source"]["trace"]
    replay.start_actor(actor)
    hidden = None
    with torch.inference_mode():
        for index in range(DECISION):
            guard()
            packet = session.packet().copy()
            require(session.steps == session.env.step_count == index * HOLD and not session.done()
                    and core.same(packet, trace["packets"][index]), f"prefix_packet:{index}")
            proposal, hidden = replay.step_actor(actor, torch, packet, hidden)
            require(core.same(proposal, trace["actions"][index]), f"prefix_command:{index}")
            emit(packet, proposal)
            require(session.steps == (index + 1) * HOLD and not session.done()
                    and core.same(session.digests[-1], trace["digests"][index]), f"prefix_digest:{index}")

        guard()
        state = {}
        try:
            require(session.steps == session.env.step_count == FORK and session.pn == HOLD and not session.done()
                    and len(session.rows) == len(session.digests) == DECISION, "fork_step_count")
            packet = session.packet().copy()
            state = crossover.capture_boundary(session, integration, hidden, packet)
            check_fork(session, context, state)
            proposal, hidden = replay.step_actor(actor, torch, packet, hidden)
            state.update(hidden=hidden.numpy().copy(), original_command=proposal.copy())
            require(proposal.tobytes().hex() == NOMINAL_HEX and core.same(proposal, trace["actions"][DECISION]),
                    "fork_original_proposal")
            require(digest(state["hidden"]) == context["policy"]["hidden_after_sha256"], "fork_hidden_after")
            common = context["common"]
            require(not common or all(core.same(value, common[key]) for key, value in state.items()), "paired_fork_state")
            command = signed_command(proposal, context["kind"])
            require(command.tobytes().hex() == SIGNED_HEX[context["kind"]]
                    and core.same(command[:1], proposal[:1]), "fork_replacement")
            if not common:
                common.update((key, value.copy()) for key, value in state.items())
            state["executed_command"] = command.copy()
        except ContractViolation:
            save("FAILED_11800.npz", state)
            raise
        save("fork.npz", state)
        guard()
        emit(packet, command)

        guard()
        try:
            require(FORK < session.steps == session.env.step_count <= RESUME
                    and abs(session.env.data.time - session.steps * .002) < 1e-8, "resume_step_clock")
            if session.done():
                require(session.pn == session.steps - FORK and core.same(session.previous, command)
                        and any(session.rows[-1][6]), "intervention_terminal_ledger")
                return
            packet, proposal, hidden, state = handback_state(session, context, actor, torch, integration, hidden, command)
        except ContractViolation:
            save("FAILED_11900.npz", crossover.capture_boundary(session, integration, hidden, session.packet()))
            raise
        save("resume.npz", state)
        guard()
        emit(packet, proposal)
        while not session.done():
            guard()
            require(session.steps < CAP, "arm_step_cap")
            packet = session.packet().copy()
            proposal, hidden = replay.step_actor(actor, torch, packet, hidden)
            emit(packet, proposal)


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
            session, *_ = endpoint.zero.open_training_session(
                session_type, worker, reset_job, root, guard, lambda: None, False)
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
    require(__debug__, "assertions_required")
    if allow_launch:
        require(REGISTRATION.is_file() and LAUNCH_AUTHORIZATION.is_file(), "separate_native_authorization_required")
    lock, proof = cycle.read(LOCK), cycle.read(VERIFICATION)
    require(not (PREP / "FAILED_PREFLIGHT.json").exists()
            and lock["state"] == "INPUTS_LOCKED" and lock["runtime_versions"] == crossover.runtime_versions()
            and proof["state"] == "ZERO_PHYSICS_PASS" and proof["main_cold_byte_identical"]
            and proof["budget"] == BUDGET and proof["input_lock_sha256"] == cycle.file_sha(LOCK)
            and proof["native_initializations"] == proof["native_physics_steps"] == proof["optimizer_updates"] == 0,
            "sealed_rect8_preflight")
    for role in ("main", "audit"):
        require(cycle.file_sha(PREP / f"{role}_result.json") == proof["role_result_sha256"], "sealed_role_result")
    shared.verify_pins(lock["inputs_sha256"])
    root, source, parent, _ = source_inputs()
    contexts = contexts_for(source, proof["policy"])
    config = dict(state="REGISTERED", unit=UNIT, root_id=root["id"], seed=root["seed"], goal=root["goal"],
                  authorization_scope="registration_only", scene_and_reset=source["reset"],
                  arms=[dict(job(c["arm"]), command_hex=SIGNED_HEX[c["kind"]]) for c in contexts],
                  policies=parent["policies"], height_domain=parent["height_domain"],
                  fork_step=FORK, fork_decision=DECISION, autonomous_after_step=RESUME,
                  draft_sha256=cycle.file_sha(DRAFT), input_lock_sha256=cycle.file_sha(LOCK),
                  verification_sha256=cycle.file_sha(VERIFICATION), pinned_paths=len(lock["inputs_sha256"]),
                  **BUDGET, **RESOURCES, inputs_sha256=lock["inputs_sha256"])
    if allow_launch:
        registered = cycle.read(REGISTRATION)
        require(all(registered.get(key) == value for key, value in config.items())
                and registered.get("native_launch_authorized") is False, "registered_rect8_contract")
        require(cycle.read(LAUNCH_AUTHORIZATION) == dict(
            state="AUTHORIZED", unit=UNIT, registration_sha256=cycle.file_sha(REGISTRATION),
            verification_sha256=cycle.file_sha(VERIFICATION), max_native=2, max_physics=69_394),
            "separate_launch_authorization")
        config["inputs_sha256"] = config["inputs_sha256"] | {
            pair.relative(path): cycle.file_sha(path) for path in (REGISTRATION, LAUNCH_AUTHORIZATION, LOCK, VERIFICATION)}
    return config, root, contexts


def findings(result, status):
    title = "# 南界矩形第 11,800 步正负转向复验\n\n"
    if result is None:
        status["qualification_state"] = "incomplete_pair"
        return title + "执行或独审未完成，原始步账和缺测保留。\n"
    status.update(qualification_state=result["interpretation"], native_physics_steps=result["native_physics_steps"],
                  native_attempts=sum(row["attempted"] for row in result["arms"]),
                  native_physics_steps_by_arm=[row["physics"] for row in result["arms"]])
    rows = "\n".join(f"| {row['kind']} | {row['outcome']} | {row['physics']} |" for row in result["arms"])
    return title + ("标称 T786 在第 15,509 步安全到达。\n\n"
                    "| 扰动臂 | 终局 | 实际步数 |\n| --- | --- | ---: |\n"
                    f"{rows}\n\n判读为 `{result['interpretation']}`。\n")


def main(mode):
    import memory_weighted_north_wall_800_first_steer_audit as lifecycle_audit
    from memory_weighted_south_rect8_11800_signed_steer_audit import audit_pair

    with patch.multiple(lifecycle, DOC=DOC, RUN=RUN, ENTRY=ENTRY, UNIT=UNIT,
                        locked_contract=locked_contract, execute=execute, findings=findings), patch.object(
                            lifecycle_audit, "audit_pair", audit_pair):
        lifecycle.main(mode)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    main(mode)
