"""Eight steering corrections on a frozen T786, with exact first-hold replay."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_12100_signed_steer as short
import memory_weighted_east_extension_12100_audit_recovery as short_recovery

cycle, pair, core = short.cycle, short.pair, short.core
shared, north, replay, east = short.shared, short.north, short.replay, short.east
crossover, lifecycle = short.crossover, short.lifecycle
require, ContractViolation, digest = short.require, short.ContractViolation, short.digest
model_receipt = short.model_receipt
HISTORY = short.HISTORY
DECISION, HOLD, CAP = short.DECISION, short.HOLD, short.CAP
FORK, FIRST_END = short.FORK, short.RESUME
HOLDS = 8
RESUME_DECISION = DECISION + HOLDS
RESUME = RESUME_DECISION * HOLD
ENTRY = Path(__file__).resolve()
DOC = cycle.DOC / "east_extension_12100_eight_hold"
RUN = cycle.RUN / DOC.name
PREP = RUN.with_name(DOC.name + "_preflight")
DRAFT = cycle.DOC / "EAST_EXTENSION_12100_EIGHT_HOLD_PREREG_DRAFT.md"
UNIT = "stage-east-extension-12100-eight-hold.service"
REGISTRATION = DOC / "AUTHORIZATION.json"
LAUNCH_AUTHORIZATION = DOC / "NATIVE_LAUNCH_AUTHORIZATION.json"
LOCK, VERIFICATION = PREP / "NATIVE_INPUT_LOCK.json", PREP / "PREFLIGHT.json"
BUDGET = dict(max_native=1, max_continuations=1, max_physics=CAP, max_physics_per_arm=CAP,
              max_replay_per_arm=FORK, max_intervention_per_arm=HOLDS * HOLD,
              max_autonomous_per_arm=CAP - RESUME, tail_hold_steps=97, max_optimizer_steps=0)
RESOURCES = short.RESOURCES
FIRST_DIGEST = "b48fc245737f251674dfeb65eba11fed436cae77bb73cb924fe0e974f5f19fee"
QPOS_DIGEST = "295aa974e20e918752817e127cf2a4e7d1170f9a06e7f1489a61b58510a081cc"
FIRST_COMMAND_SHA = short.ACTION_SHAS[2]
BASELINE = short.RUN / "arm_2"


def job(arm):
    require(arm == 1, "single_arm_identity")
    return dict(arm=1, id="arm_1", kind="positive_eight_holds", prefix=DECISION)


def source_inputs():
    root, source, _, parent, paths = short.source_inputs()
    native_code = str(cycle.ROOT / "stage/experiments/t665_remaining_verification")
    if native_code not in sys.path:
        sys.path.insert(0, native_code)
    require(cycle.file_sha(DRAFT) == "7bc7de5bedb7ac11d6c53b4b9986118a093dd0c00f12dd8c494d024059ef1bad",
            "fixed_eight_hold_draft")
    reads = [BASELINE / name for name in ("fork.npz", "resume.npz", "commands.npz", "episode.npz",
                                          "physics.npz", "wheel_qpos.f64", "WHEEL_MODEL.json")]
    audit = short_recovery.WORK / "main_result.json"
    masks = short_recovery.AUTH
    require(cycle.read(masks)["cylinder_conaffinity"] == {"real_circle_obs_9": 3, "real_circle_obs_10": 3},
            "archived_cylinder_masks")
    verified = cycle.verified_index(short.DOC, [*reads, audit, masks])
    require(cycle.file_sha(verified[0]) == "670b70d869f141838a1e65bc88cb9b39e460e4ca7db2cda8d26c94c497fbb649",
            "fixed_positive_baseline_index")
    fork, resume, commands, episode, physics = (pair.load_npz(path) for path in reads[:5])
    for name, length in (("packets", DECISION + 1), ("actions", DECISION),
                         ("starts", DECISION + 1), ("digests", DECISION)):
        require(core.same(commands[name][:length], source["trace"][name][:length]), f"archived_prefix:{name}")
    require(core.same(fork["packet"], commands["packets"][DECISION])
            and core.same(fork["previous"], commands["actions"][DECISION - 1])
            and core.same(fork["original_command"], source["trace"]["actions"][DECISION])
            and core.same(fork["executed_command"], commands["actions"][DECISION])
            and digest(fork["executed_command"]) == FIRST_COMMAND_SHA
            and core.same(resume["packet"], commands["packets"][DECISION + 1])
            and core.same(resume["previous"], fork["executed_command"])
            and core.same(resume["autonomous_command"], commands["actions"][DECISION + 1])
            and core.same(resume["hidden_before"], fork["hidden"])
            and resume["previous_count"].item() == HOLD, "archived_first_hold_edges")
    for index, receipt in ((DECISION-1, fork), (DECISION, resume)):
        require(north.archive_hold_digest(episode, index, receipt["integration"])
                == commands["digests"][index].tobytes().hex(), f"archived_hold_digest:{index}")
    require(commands["digests"][DECISION].tobytes().hex() == FIRST_DIGEST, "locked_first_hold_digest")
    poses = physics["poses"].T
    wheels = np.fromfile(reads[5], dtype="<f8").reshape(-1, 6)
    qpos = np.column_stack((poses[:, :7], wheels, poses[:, 7:])).astype("<f8", copy=False)
    first_qpos = qpos[FORK:FIRST_END]
    first_flags = physics["flags"][FORK:FIRST_END]
    require(first_qpos.shape == (100, 20) and digest(first_qpos) == QPOS_DIGEST
            and first_flags.shape == (100, 4) and not first_flags.any()
            and core.same(fork["integration"][1:21], qpos[FORK - 1])
            and core.same(resume["integration"][1:21], qpos[FIRST_END - 1]), "archived_first_hold_physics")
    paths.extend((DRAFT, *reads, audit, masks, *verified))
    source.update(positive_fork=fork, positive_resume=resume, first_episode=episode,
                  first_qpos=first_qpos, first_flags=first_flags)
    return root, source, parent, paths


def adjusted(proposal):
    require(proposal.shape == (2,) and proposal.dtype == np.float32 and np.isfinite(proposal).all()
            and np.abs(proposal).max() <= 1., "valid_frozen_proposal")
    action = proposal.copy()
    action[1] = np.float32(np.clip(float(proposal[1]) + .03, -1., 1.))
    return action


def compare_boundary(state, reference, keys, reason):
    require(all(core.same(state[key], reference[key]) for key in keys), reason)


LIVE = ("integration", "packet", "previous", "clock_s", "hidden_before", *HISTORY)


def check_completed(session, state, decision, previous_command):
    step = decision * HOLD
    require(session.steps == session.env.step_count == step and session.pn == HOLD
            and len(session.rows) == len(session.digests) == decision and not session.done(),
            "completed_hold_count")
    short.check_integral(state, step)
    require(core.same(state["previous"], previous_command)
            and core.same(state["packet"][117:], np.r_[previous_command, np.float32(1.)]),
            "completed_hold_actual_command")
    row = session.rows[-1]
    require(row[2] == HOLD and not any(row[6]) and core.same(row[1], previous_command)
            and core.same(row[3], state["packet"]), "completed_hold_packet")
    require(short.previous.measured_hold_digest(session, state) == session.digests[-1].tobytes().hex(),
            "completed_hold_integral_digest")


def run_holds(session, context, actor, torch, integration, emit, save, guard):
    source, trace = context["source"], context["source"]["trace"]
    replay.start_actor(actor)
    hidden = None
    first_qpos, first_flags = [], []
    original_charge = session.physics

    def capture_charge():
        if FORK < session.steps <= FIRST_END:
            env = session.env
            first_qpos.append(np.asarray(env.data.qpos[:20], dtype="<f8").copy())
            first_flags.append((bool(session.info.get("collision")), bool(session.info.get("reach_goal")),
                                bool(session.trunc), bool(env._collision())))
        original_charge()

    with torch.inference_mode(), patch.object(session, "physics", capture_charge):
        for index in range(DECISION):
            guard()
            packet = session.packet().copy()
            require(session.steps == session.env.step_count == index*HOLD and not session.done()
                    and core.same(packet, trace["packets"][index]), f"prefix_packet:{index}")
            proposal, hidden = replay.step_actor(actor, torch, packet, hidden)
            require(core.same(proposal, trace["actions"][index]), f"prefix_proposal:{index}")
            emit(packet, proposal)
            require(session.steps == (index+1)*HOLD and not session.done()
                    and core.same(session.digests[-1], trace["digests"][index]), f"prefix_digest:{index}")

        last = trace["actions"][DECISION-1]
        carried = hidden.numpy().copy()
        for index in range(DECISION, RESUME_DECISION + 1):
            guard()
            # The first hold in the archive completed alive. Later native terminals
            # remain measured outcomes and stop before any further policy call.
            if session.done():
                if index == DECISION+1:
                    save("FAILED_FIRST_HOLD.npz", dict(qpos=np.asarray(first_qpos), flags=np.asarray(first_flags),
                                                        step=np.asarray(session.steps)))
                    raise ContractViolation("first_hold_early_terminal")
                return
            packet = session.packet().copy()
            state = crossover.capture_boundary(session, integration, hidden, packet)
            name = "fork" if index == DECISION else "resume" if index == RESUME_DECISION else f"hold_{index}"
            try:
                check_completed(session, state, index, last)
                if index == DECISION:
                    compare_boundary(state, source["positive_fork"], LIVE, "fork_archive_state")
                if index == DECISION+1:
                    compare_boundary(state, source["positive_resume"], LIVE, "first_hold_archive_state")
                    require(core.same(np.asarray(first_qpos, dtype="<f8"), source["first_qpos"])
                            and core.same(np.asarray(first_flags, dtype=np.uint8), source["first_flags"])
                            and session.digests[-1].tobytes().hex() == FIRST_DIGEST, "first_hold_physics_exact")
                    save("first_hold.npz", dict(qpos=np.asarray(first_qpos), flags=np.asarray(first_flags, dtype=np.uint8)))
                require(core.same(state["hidden_before"], carried) and core.same(hidden.numpy(), carried),
                        "carried_hidden_exact")
                expected, expected_hidden = short.direct_proposal(actor, torch, packet, hidden.clone())
                proposal, updated = replay.step_actor(actor, torch, packet, hidden)
                state.update(hidden=updated.numpy().copy(), original_command=proposal.copy(),
                             previous_count=np.asarray(session.pn, dtype=np.int64), decision=np.asarray(index, dtype=np.int64),
                             previous_digest=session.digests[-1].copy())
                require(core.same(proposal, expected) and np.isfinite(proposal).all()
                        and np.abs(proposal).max() <= 1., "proposal_exact")
                require(core.same(state["hidden"], expected_hidden.numpy())
                        and np.isfinite(state["hidden"]).all(), "hidden_exact")
                if index == DECISION:
                    compare_boundary(state, source["positive_fork"], ("original_command", "hidden"), "fork_archive_policy")
                if index == DECISION+1:
                    require(core.same(proposal, source["positive_resume"]["autonomous_command"])
                            and core.same(state["hidden"], source["positive_resume"]["hidden"]),
                            "first_hold_archive_policy")
                command = proposal if index == RESUME_DECISION else adjusted(proposal)
                if index == DECISION:
                    require(digest(command) == FIRST_COMMAND_SHA
                            and core.same(command, source["positive_fork"]["executed_command"]), "first_command_exact")
                require(core.same(command[:1], proposal[:1])
                        and (index == RESUME_DECISION or command[1].tobytes()
                             == np.float32(min(1., max(-1., float(proposal[1])+.03))).tobytes()),
                        "steering_correction_exact")
                state["executed_command"] = command.copy()
                if index == RESUME_DECISION:
                    state["autonomous_command"] = command.copy()
            except ContractViolation:
                save(f"FAILED_{index * HOLD}.npz", state)
                raise
            save(f"{name}.npz", state)
            guard()
            emit(packet, command)
            hidden, last, carried = updated, command, state["hidden"]

        while not session.done():
            guard()
            require(session.steps < CAP, "arm_step_cap")
            packet = session.packet().copy()
            proposed, hidden = replay.step_actor(actor, torch, packet, hidden)
            emit(packet, proposed)


def execute(auth, root, contexts, logic, session_type, worker, guard):
    require(len(contexts) == 1, "single_native_attempt")
    with patch.multiple(short, RUN=RUN, run_holds=run_holds), patch.object(short.previous, "job", job):
        short.execute(auth, root, contexts, logic, session_type, worker, guard)


def locked_contract(allow_launch=False):
    if allow_launch:
        require(REGISTRATION.is_file() and LAUNCH_AUTHORIZATION.is_file(), "separate_native_authorization_required")
    require(not (PREP/"FAILED_PREFLIGHT.json").exists(), "failed_preflight_receipt")
    lock, proof = cycle.read(LOCK), cycle.read(VERIFICATION)
    require(lock["state"] == "INPUTS_LOCKED" and lock["runtime_versions"] == crossover.runtime_versions()
            and proof["state"] == "ZERO_PHYSICS_PASS" and proof["main_cold_byte_identical"]
            and proof["input_lock_sha256"] == cycle.file_sha(LOCK) and proof["budget"] == BUDGET
            and proof["native_initializations"] == proof["native_physics_steps"] == proof["optimizer_updates"] == 0,
            "sealed_eight_hold_preflight")
    for role in ("main", "audit"):
        require(cycle.file_sha(PREP/f"{role}_result.json") == proof["role_result_sha256"], "sealed_role_result")
    shared.verify_pins(lock["inputs_sha256"])
    root, source, parent, _ = source_inputs()
    row = dict(job(1), first_command_sha256=FIRST_COMMAND_SHA, bias_pos=0.03, biased_holds=HOLDS)
    config = dict(state="REGISTERED", unit=UNIT, root_id=root["id"], seed=root["seed"], goal=root["goal"],
                  authorization_scope="registration_only", scene_and_reset=source["reset"], arms=[row],
                  policies=parent["policies"], height_domain=parent["height_domain"],
                  fork_step=FORK, fork_decision=DECISION, first_hold_end=FIRST_END, autonomous_after_step=RESUME,
                  draft_sha256=cycle.file_sha(DRAFT), input_lock_sha256=cycle.file_sha(LOCK),
                  verification_sha256=cycle.file_sha(VERIFICATION), pinned_paths=len(lock["inputs_sha256"]),
                  **BUDGET, **RESOURCES, inputs_sha256=lock["inputs_sha256"])
    if allow_launch:
        record = cycle.read(REGISTRATION)
        require(all(record.get(k) == v for k, v in config.items())
                and record["native_launch_authorized"] is False, "registered_single_arm_contract")
        require(cycle.read(LAUNCH_AUTHORIZATION) == dict(state="AUTHORIZED", unit=UNIT,
                registration_sha256=cycle.file_sha(REGISTRATION), verification_sha256=cycle.file_sha(VERIFICATION),
                max_native=1, max_physics=CAP), "separate_launch_authorization")
        config["inputs_sha256"] = config["inputs_sha256"] | {
            pair.relative(p): cycle.file_sha(p) for p in (REGISTRATION, LAUNCH_AUTHORIZATION, LOCK, VERIFICATION)}
    return config, root, [dict(row, source=source)]


def findings(result, status):
    lines = ["# 东界外错位双柱八持有验证", ""]
    status["qualification_state"] = result["interpretation"] if result else "incomplete"
    if result is None:
        return "\n".join(lines + ["执行或独审未完成，保留原件与步账。", ""])
    arm, = result["arms"]
    status.update(native_physics_steps=arm["physics"], native_attempts=int(arm["attempted"]),
                  native_physics_steps_by_arm=[arm["physics"]])
    lines.extend([f"原生终局为 `{arm['outcome']}`，合计 {arm['physics']:,} 步。",
                  f"判读为 `{result['interpretation']}`。", ""])
    return "\n".join(lines)


def main(mode):
    import memory_weighted_north_wall_800_first_steer_audit as lifecycle_audit
    from memory_weighted_east_extension_12100_eight_hold_audit import audit_pair

    with patch.multiple(lifecycle, DOC=DOC, RUN=RUN, ENTRY=ENTRY, UNIT=UNIT,
                        REGISTRATION=REGISTRATION, LAUNCH_AUTHORIZATION=LAUNCH_AUTHORIZATION,
                        locked_contract=locked_contract, execute=execute, findings=findings), patch.object(
                            lifecycle_audit, "audit_pair", audit_pair):
        lifecycle.main(mode)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    main(mode)
