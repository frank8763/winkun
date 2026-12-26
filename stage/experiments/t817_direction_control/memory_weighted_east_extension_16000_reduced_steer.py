"""One reduced steering hold from the archived eight-hold prefix."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_12100_eight_hold as eight


cycle, pair, core = eight.cycle, eight.pair, eight.core
shared, north, replay, crossover = eight.shared, eight.north, eight.replay, eight.crossover
short, lifecycle = eight.short, eight.lifecycle
require, digest = eight.require, eight.digest
HOLD, CAP = eight.HOLD, eight.CAP
DECISION, HAND_BACK = 160, 161
FORK, RESUME = DECISION * HOLD, HAND_BACK * HOLD
HISTORY = eight.HISTORY
ENTRY = Path(__file__).resolve()
DOC = cycle.DOC / "east_extension_16000_reduced_steer"
RUN = cycle.RUN / DOC.name
PREP = RUN.with_name(DOC.name + "_preflight")
DRAFT = cycle.DOC / "EAST_EXTENSION_16000_REDUCED_STEER_PREREG_DRAFT.md"
DRAFT_SHA = "ee74acbdc2598fc0b17c154307bba80a199c0267255e6414b89b910ab1ad5228"
UNIT = "stage-east-extension-16000-reduced-steer.service"
REGISTRATION, LAUNCH_AUTHORIZATION = DOC / "AUTHORIZATION.json", DOC / "NATIVE_LAUNCH_AUTHORIZATION.json"
LOCK, VERIFICATION = PREP / "NATIVE_INPUT_LOCK.json", PREP / "PREFLIGHT.json"
BUDGET = eight.BUDGET | dict(max_replay_per_arm=FORK, max_intervention_per_arm=HOLD,
                            max_autonomous_per_arm=CAP - RESUME)
RESOURCES = eight.RESOURCES
INDEX_SHA = "1485e8923a1bf2a4dba74713a1a0b6c9b2569a312503b0a97cd2f3730ee56283"
PACKET_SHA = "7ffeaaa4475f3f9893a7c50e5124bb22cbad7786519997b7cb80b7a589e1f997"
HOLD_SHA = "65eba7d375ca25112a385f925a49b6b7b5da2c1a89c5b88d81cf7aebc94633d8"
QPOS_SHA = "54c1338424beff55acb0ccdcca1c2b2e9d572d2dc3e5806f56f437672f0f8542"
PREVIOUS_SHA = "426edb67396366c1662579fce1ea20c28200bca5ecd12cb02124db15bba53956"
ORIGINAL_SHA = "e16339aa187e8bb4a0326c14e6a7d60c1585d9a6b6c04652273329d1b470297e"
COMMAND_SHA = "4f5b7b0fa63c23f564dc258f3f68362604045b28612314e5c04ca8663afe134f"


def job(arm):
    require(arm == 1, "unique_reduced_steer_arm")
    return dict(arm=1, id="arm_1", kind="reduced_steer_at_16000", prefix=DECISION)


def reduced(proposal):
    command = proposal.copy()
    command[1] = np.float32(np.clip(float(proposal[1]) - .03, -1., 1.))
    return command


def source_inputs():
    root, _, _, paths = eight.source_inputs()
    parent = cycle.read(eight.REGISTRATION)
    arm = eight.RUN / "arm_1"
    result = eight.RUN / "archive_audit" / "main_result.json"
    files = [arm / name for name in ("commands.npz", "episode.npz", "physics.npz", "wheel_qpos.f64",
                                    "WHEEL_MODEL.json", "fork.npz", "first_hold.npz", "resume.npz",
                                    "ACCOUNT.json", "CONTACT.json", "PHYSICS_COUNT.u8")]
    files += [arm / f"hold_{index}.npz" for index in range(122, 129)]
    original_paths = [*files, result, result.with_name("audit_result.json"), eight.REGISTRATION, eight.DOC / "EXECUTION.json"]
    index, receipt = cycle.verified_index(eight.DOC, original_paths)
    require(cycle.file_sha(index) == INDEX_SHA and cycle.file_sha(DRAFT) == DRAFT_SHA, "fixed_archive_and_draft")
    require(result.read_bytes() == result.with_name("audit_result.json").read_bytes(), "archived_cold_agreement")
    baseline, = cycle.read(result)["arms"]
    require(baseline["physics"] == 16_154 and baseline["outcome"] == "collision", "fixed_baseline_terminal")
    trace, episode, physics = (pair.load_npz(path) for path in files[:3])
    poses = physics["poses"].T
    wheel = np.fromfile(files[3], dtype="<f8").reshape(-1, 6)
    qpos = np.column_stack((poses[:, :7], wheel, poses[:, 7:])).astype("<f8", copy=False)
    source = dict(trace=trace, episode=episode, physics=physics, qpos=qpos, reset=parent["scene_and_reset"],
                  baseline=baseline, wheel_model=cycle.read(files[4]))
    require(root["id"] == parent["root_id"] and root["seed"] == parent["seed"] and root["goal"] == parent["goal"],
            "fixed_root_identity")
    require(digest(trace["packets"][DECISION]) == PACKET_SHA
            and trace["digests"][DECISION - 1].tobytes().hex() == HOLD_SHA
            and digest(qpos[FORK - 1]) == QPOS_SHA
            and digest(trace["actions"][DECISION - 1]) == PREVIOUS_SHA
            and digest(trace["actions"][DECISION]) == ORIGINAL_SHA
            and digest(reduced(trace["actions"][DECISION])) == COMMAND_SHA, "fixed_16000_boundary")
    source["boundaries"] = {i: pair.load_npz(arm / name) for i, name in (
        (121, "fork.npz"), *((i, f"hold_{i}.npz") for i in range(122, 129)), (129, "resume.npz"))}
    return root, source, parent, [DRAFT, index, receipt, *original_paths, *paths]


def replay_prefix(session, source, actor, torch, integration, emit, guard):
    trace = source["trace"]
    hidden = None
    for index in range(DECISION):
        guard()
        packet = session.packet().copy()
        require(session.steps == session.env.step_count == index * HOLD and not session.done()
                and core.same(packet, trace["packets"][index]), f"prefix_packet:{index}")
        proposal, updated = replay.step_actor(actor, torch, packet, hidden)
        boundary = source["boundaries"].get(index)
        command = proposal
        if boundary is not None:
            state = crossover.capture_boundary(session, integration, hidden, packet)
            eight.check_completed(session, state, index, trace["actions"][index - 1])
            eight.compare_boundary(state, boundary, eight.LIVE, f"prefix_boundary:{index}")
            require(core.same(proposal, boundary["original_command"]) and core.same(updated.numpy(), boundary["hidden"]),
                    f"prefix_policy:{index}")
            if index < eight.RESUME_DECISION:
                command = eight.adjusted(proposal)
        require(core.same(command, trace["actions"][index]), f"prefix_command:{index}")
        emit(packet, command)
        require(session.steps == (index + 1) * HOLD and not session.done()
                and core.same(session.digests[-1], trace["digests"][index]), f"prefix_digest:{index}")
        hidden = updated
    return hidden


def dispatch_boundary(session, context, actor, torch, integration, hidden, carried, index, emit, save, guard):
    source, trace = context["source"], context["source"]["trace"]
    fork = index == DECISION
    name = "fork" if fork else "resume"
    packet = session.packet().copy()
    state = crossover.capture_boundary(session, integration, hidden, packet)
    expected_previous = trace["actions"][DECISION - 1] if fork else context["command"]
    try:
        eight.check_completed(session, state, index, expected_previous)
        require(core.same(state["packet"], packet), "captured_packet_exact")
        require(core.same(state["hidden_before"], carried) and core.same(hidden.numpy(), carried),
                "carried_hidden_exact")
        if fork:
            episode = source["episode"]
            require(core.same(packet, trace["packets"][DECISION])
                    and all(core.same(state[key], episode[key][DECISION]) for key in HISTORY), "fork_archived_packet_history")
            require(core.same(state["integration"][1:21], source["qpos"][FORK - 1]), "fork_archived_qpos")
            require(north.archive_hold_digest(episode, DECISION - 1, state["integration"])
                    == trace["digests"][DECISION - 1].tobytes().hex(), "fork_archived_integral")
            require(digest(carried) == context["policy"]["hidden_before_sha256"], "fork_locked_hidden_before")
        expected, expected_hidden = short.direct_proposal(actor, torch, packet, hidden.clone())
        proposal, updated = replay.step_actor(actor, torch, packet, hidden)
        require(core.same(proposal, expected) and np.isfinite(proposal).all()
                and np.abs(proposal).max() <= 1., "proposal_exact")
        require(core.same(updated.numpy(), expected_hidden.numpy()) and np.isfinite(updated.numpy()).all(),
                "hidden_exact")
        if fork:
            require(core.same(proposal, trace["actions"][DECISION]), "fork_locked_proposal")
            require(digest(updated.numpy()) == context["policy"]["hidden_after_sha256"], "fork_locked_hidden_after")
            command = reduced(proposal)
            require(core.same(command, context["command"]) and core.same(command[:1], proposal[:1]),
                    "fork_locked_reduction")
        else:
            command = proposal
            state["autonomous_command"] = command.copy()
        state.update(hidden=updated.numpy().copy(), original_command=proposal.copy(), executed_command=command.copy(),
                     decision=np.asarray(index, dtype=np.int64), previous_count=np.asarray(session.pn, dtype=np.int64),
                     previous_digest=session.digests[-1].copy())
    except shared.ContractViolation:
        save(f"FAILED_{index * HOLD}.npz", state)
        raise
    save(name + ".npz", state)
    guard()
    carried_after = state["hidden"].copy()
    emit(packet, command)
    return updated, carried_after


def run_holds(session, context, actor, torch, integration, emit, save, guard):
    replay.start_actor(actor)
    with torch.inference_mode():
        hidden = replay_prefix(session, context["source"], actor, torch, integration, emit, guard)
        guard()
        hidden, carried = dispatch_boundary(session, context, actor, torch, integration, hidden, hidden.numpy().copy(),
                                            DECISION, emit, save, guard)
        if session.done():
            return
        guard()
        hidden, _ = dispatch_boundary(session, context, actor, torch, integration, hidden, carried,
                                      HAND_BACK, emit, save, guard)
        while not session.done():
            guard()
            require(session.steps < CAP, "arm_step_cap")
            packet = session.packet().copy()
            command, hidden = replay.step_actor(actor, torch, packet, hidden)
            emit(packet, command)


def execute(auth, root, contexts, logic, session_type, worker, guard):
    require(len(contexts) == 1, "single_native_attempt")
    with patch.multiple(short, RUN=RUN, run_holds=run_holds), patch.object(short.previous, "job", job):
        short.execute(auth, root, contexts, logic, session_type, worker, guard)


def locked_contract(allow_launch=False):
    if allow_launch:
        require(REGISTRATION.is_file() and LAUNCH_AUTHORIZATION.is_file(), "separate_native_authorization_required")
    lock, proof = cycle.read(LOCK), cycle.read(VERIFICATION)
    require(not (PREP / "FAILED_PREFLIGHT.json").exists()
            and lock["state"] == "INPUTS_LOCKED" and lock["runtime_versions"] == crossover.runtime_versions()
            and proof["state"] == "ZERO_PHYSICS_PASS" and proof["budget"] == BUDGET
            and proof["input_lock_sha256"] == cycle.file_sha(LOCK) and proof["main_cold_byte_identical"]
            and proof["native_physics_steps"] == proof["native_initializations"] == proof["optimizer_updates"] == 0,
            "sealed_16000_zero_physics")
    for role in ("main", "audit"):
        require(cycle.file_sha(PREP / f"{role}_result.json") == proof["role_result_sha256"], "sealed_role_result")
    shared.verify_pins(lock["inputs_sha256"])
    affinity = os.sched_getaffinity(0)
    try:
        root, source, parent, _ = source_inputs()
    finally:
        os.sched_setaffinity(0, affinity)
    command = reduced(source["trace"]["actions"][DECISION])
    config = dict(unit=UNIT, state="REGISTERED", authorization_scope="registration_only",
                  root_id=root["id"], seed=root["seed"], goal=root["goal"], scene_and_reset=source["reset"],
                  arms=[dict(job(1), command_sha256=COMMAND_SHA)], policies=parent["policies"],
                  height_domain=parent["height_domain"], fork_step=FORK, autonomous_after_step=RESUME,
                  draft_sha256=DRAFT_SHA, verification_sha256=cycle.file_sha(VERIFICATION),
                  input_lock_sha256=cycle.file_sha(LOCK), pinned_paths=len(lock["inputs_sha256"]),
                  **BUDGET, **RESOURCES, inputs_sha256=lock["inputs_sha256"])
    if allow_launch:
        record = cycle.read(REGISTRATION)
        require(all(record.get(k) == v for k, v in config.items())
                and record.get("native_launch_authorized") is False, "registered_single_arm_contract")
        require(cycle.read(LAUNCH_AUTHORIZATION) == dict(state="AUTHORIZED", unit=UNIT,
                registration_sha256=cycle.file_sha(REGISTRATION), verification_sha256=cycle.file_sha(VERIFICATION),
                max_native=1, max_physics=CAP), "separate_launch_authorization")
        config["inputs_sha256"] = config["inputs_sha256"] | {
            pair.relative(p): cycle.file_sha(p) for p in (REGISTRATION, LAUNCH_AUTHORIZATION, LOCK, VERIFICATION)}
    return config, root, [dict(job(1), source=source, command=command, policy=proof["policy"])]


def findings(result, status):
    body = eight.findings(result, status).splitlines(keepends=True)
    return "# 东界双柱第 16,000 步减舵复验\n" + "".join(body[1:])


def main(mode):
    import memory_weighted_north_wall_800_first_steer_audit as lifecycle_audit
    from memory_weighted_east_extension_16000_reduced_steer_audit import audit_pair

    with patch.multiple(lifecycle, DOC=DOC, RUN=RUN, ENTRY=ENTRY, UNIT=UNIT, REGISTRATION=REGISTRATION,
                        LAUNCH_AUTHORIZATION=LAUNCH_AUTHORIZATION, locked_contract=locked_contract,
                        execute=execute, findings=findings), patch.object(lifecycle_audit, "audit_pair", audit_pair):
        lifecycle.main(mode)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    main(mode)
