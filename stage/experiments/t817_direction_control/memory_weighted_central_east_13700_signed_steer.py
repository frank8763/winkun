"""Fixed signed-steer continuations on the archived central three-box training root."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_central_east_perpendicular_boxes_endpoints as central
import memory_weighted_south_rect8_15300_signed_steer as late

cycle, pair, core = late.cycle, late.pair, late.core
shared, north, replay, crossover = late.shared, late.north, late.replay, late.crossover
endpoint, lifecycle = central.endpoints, late.lifecycle
require, ContractViolation, digest = late.require, late.ContractViolation, late.digest
HISTORY, POSE_IN_INTEGRAL = late.HISTORY, late.POSE_IN_INTEGRAL
signed_command, check_integral, direct_proposal = late.signed_command, late.check_integral, late.direct_proposal

DECISION, HOLD, CAP = 137, 100, 34_697
FORK, RESUME = DECISION * HOLD, (DECISION + 1) * HOLD
ENTRY = Path(__file__).resolve()
DOC = cycle.DOC / "central_east_13700_signed_steer"
RUN = cycle.RUN / DOC.name
PREP = RUN.with_name(DOC.name + "_preflight")
DRAFT = cycle.DOC / "CENTRAL_EAST_THREE_BOXES_13700_SIGNED_STEER_PREREG_DRAFT.md"
UNIT = "stage-central-east-13700-signed-steer.service"
REGISTRATION, LAUNCH_AUTHORIZATION = (DOC / name for name in ("AUTHORIZATION.json", "NATIVE_LAUNCH_AUTHORIZATION.json"))
LOCK, VERIFICATION = (PREP / name for name in ("NATIVE_INPUT_LOCK.json", "PREFLIGHT.json"))
BUDGET = late.BUDGET | dict(max_replay_per_arm=FORK, max_autonomous_per_arm=CAP - RESUME)
RESOURCES = late.RESOURCES
NOMINAL_HEX = "0000803f26c5303f"
SIGNED_HEX = {"negative": "0000803f1217293f", "positive": "0000803f3a73383f"}
OFFSETS = late.OFFSETS
PREFIX_DIGEST = "94899492dfcb7bf5558533d5081f6a14ca2b4ab45e28d465d7630f2a8009aed3"
NOMINAL_STEPS = 13_922
SOURCE_POLICY = late.SOURCE_POLICY
ROOT_ID = "train_central_east_perpendicular_three_boxes"
STATIC_DOC = cycle.DOC / "central_east_perpendicular_boxes_static"
ZERO_DOCS = (central.reset.DOC, cycle.DOC / "central_east_perpendicular_boxes_zero_step_recovery")


def source_inputs():
    archive = central.RUN / "audit"
    commands, complete, physics, account_path, attempt_path, construction_path = (
        archive / name for name in ("commands.npz", "complete_episode.npz", "physics.f64", "ACCOUNT.json",
                                    "ATTEMPT.json", "CONSTRUCTION.json"))
    parent_path, root_path = central.DOC / "AUTHORIZATION.json", STATIC_DOC / "ROOT.json"
    source_paths = [parent_path, commands, complete, physics, account_path, attempt_path, construction_path]
    source_index = cycle.verified_index(central.DOC, source_paths)
    for path, expected in (
        (DRAFT, "14d051ce802c5e88161c6d1d6d156f8838b84a493b6ba39100d747922ac22c17"),
        (root_path, "710f151f426738dab5cae821d0b8109d5adffd86e0ab902701849f21664c9391"),
        (parent_path, "477228b7f45042e910b5f657ea84bc628ea05e3e75f973b6fa56bfdacfb8959e"),
        (source_index[0], "4d5b95feca217d23d1b63eb72fced38997879349793744bd2a409add98aca6f3"),
        (core.ADAPTED, "2ce98eb607d9806ba9aa497e1d98b3b69ed869ccd7196051aad2d34d656fb45c"),
    ):
        require(cycle.file_sha(path) == expected, f"fixed_archive:{path.name}")
    parent, root = cycle.read(parent_path), cycle.read(root_path)
    require(root["id"] == ROOT_ID and root["split"] == "training_only" and root["seed"] == 202612099907
            and root["start"] == [-5.2, 0.] and root["start_yaw_rad"] == 0. and root["goal"] == [-1.5, 0.]
            and root["field_xy_m"] == dict(lower=[-9., -10.], upper=[7., 7.])
            and root["cap"] == CAP and root["hold_physics_steps"] == HOLD and root["physics_step_s"] == .002
            and cycle.ROOT / parent["root_file"] == root_path
            and parent["policies"][1] == SOURCE_POLICY, "fixed_training_root_and_policy")
    static_index = cycle.verified_index(STATIC_DOC, [root_path])
    zeroes, reset_arrays, zero_paths = [], [], []
    for role, doc in zip(("main", "audit"), ZERO_DOCS, strict=True):
        result_path = cycle.ROOT / parent["zero_step"][role]
        factory = cycle.RUN / doc.name / f"{role}_factory"
        zero_path, build_path = (factory / name for name in ("ZERO_STEP.json", "CONSTRUCTION.json"))
        selected = [doc / "AUTHORIZATION.json", result_path, zero_path, build_path]
        zero_paths.extend([*selected, *cycle.verified_index(doc, selected)])
        require(build_path.read_bytes() == construction_path.read_bytes(), f"archived_construction:{role}")
        zeroes.append(cycle.read(result_path))
        reset_arrays.append(cycle.read(zero_path))
    require(zeroes[0] == zeroes[1] and reset_arrays[0] == reset_arrays[1]
            and zeroes[0]["qualified"] and zeroes[0]["root"] == ROOT_ID, "recovered_and_retained_reset")

    raw, episode = pair.load_npz(commands), pair.load_npz(complete)
    trace = dict(packets=raw["packets"], actions=raw["commands"], starts=raw["start_steps"],
                 digests=raw["completed_hold_hashes"])
    account, attempt = cycle.read(account_path), cycle.read(attempt_path)
    reset = attempt["reset"]
    counts = episode["native_counts"]
    rows = np.fromfile(physics, dtype="<f8").reshape(-1, endpoint.ROW_SIZE)
    terminal = dict(step=NOMINAL_STEPS, domain=[], boundary_sides=[], contact_disagrees=False,
                    raw_collision=False, raw_arrival=True, raw_timeout=False)
    require(attempt["weight"] == 1 and attempt["cap"] == CAP and reset == zeroes[0]["reset"] == reset_arrays[0]["reset"]
            and account["physics"] == counts.sum() == len(rows) == NOMINAL_STEPS
            and account["attempted_holds"] == account["completed_holds"] == len(counts)
            and account["last_step"] == terminal and (counts[:-1] == HOLD).all()
            and counts[-1] == NOMINAL_STEPS % HOLD and not rows[:-1, 16:].any()
            and rows[-1, 16:].tolist() == [0, 1, 0, 0] and not episode["end_flags"][:-1].any()
            and episode["end_flags"][-1].tolist() == [0, 1, 0], "nominal_safe_arrival_ledger")
    require(np.array_equal(rows[:, 0], np.arange(1, NOMINAL_STEPS + 1))
            and np.allclose(rows[:, 1], rows[:, 0] * .002, rtol=0., atol=1e-8)
            and core.same(trace["starts"], np.arange(len(counts), dtype=np.int64) * HOLD)
            and core.same(trace["packets"], episode["states"]) and core.same(trace["actions"], episode["actions"])
            and core.same(trace["digests"], episode["hold_hash"])
            and core.same(trace["packets"][1:, 117:119], trace["actions"][:-1])
            and (trace["packets"][1:, 119] == np.float32(1.)).all()
            and core.same(np.asarray(reset_arrays[0]["observation"], dtype=np.float32), trace["packets"][0])
            and core.same(np.asarray(reset_arrays[0]["integral"]), episode["initial_native_integration"])
            and core.same(episode["fork_integration"], episode["initial_native_integration"])
            and digest(episode["initial_native_integration"]) == reset["integration_sha256"]
            and digest(trace["packets"][0]) == reset["initial120_sha256"]
            and episode["scene"].item() == reset["scene_sha256"] and episode["goal"].tolist() == root["goal"],
            "nominal_packets_and_reset")
    distance = np.linalg.norm(rows[:, 2:4] - root["goal"], axis=1)
    inward = np.flatnonzero((distance[:-1] > .25) & (distance[1:] <= .25))
    require(len(inward) > 0 and FORK - HOLD < inward[0] + 2 <= FORK
            and distance[-1] <= .2 and NOMINAL_STEPS - RESUME == 122, "fixed_fork_and_arrival")
    fork_pose = rows[FORK - 1, 2:16].copy()
    for values, expected in (
        (trace["actions"][:DECISION], "a4e970b88fe4b60d14af82940860379e3aec873730f04be94fe353e416159825"),
        (trace["digests"][:DECISION], "ca35ac9ffdb164b759ec4b9675d7fbbf805db6edb63f0941df50081ebfd9d6eb"),
        (trace["packets"][:DECISION + 1], "9005f41a4c9575473e80a9c3847ed2f772c8d7993e99c55769c7608f6f302f1b"),
        (trace["packets"][DECISION], "1303b00e1df36bc199058659ba5ef5a5bd49baec89f4945fbb966f9c7ce07515"),
        (trace["packets"][DECISION + 1], "e4540e8aca6ea422134c601a2d722a3703f873fec64ed23350674e22dfb43e58"),
        (fork_pose, "e5757d89c2f5674c5c79885fe20e6792aa348df32d0a0072cf101a491a60748d"),
    ):
        require(digest(values) == expected, f"locked_prefix:{expected}")
    nominal = trace["actions"][DECISION]
    require(trace["actions"][DECISION - 1].tobytes().hex() == "0000803fc3cc263f"
            and trace["digests"][DECISION - 1].tobytes().hex() == PREFIX_DIGEST
            and nominal.tobytes().hex() == NOMINAL_HEX
            and all(signed_command(nominal, sign).tobytes().hex() == expected for sign, expected in SIGNED_HEX.items()),
            "locked_command_bytes")
    closure = []
    for doc, expected_state in (
        (central.DOC, "INDEPENDENT_AUDIT_PASS"), (STATIC_DOC, "INDEPENDENT_AUDIT_PASS"),
        (ZERO_DOCS[0], "INDEPENDENT_AUDIT_PASS"), (ZERO_DOCS[1], "INCOMPLETE"),
    ):
        require(cycle.verified_close(doc, backup=False)["state"] == expected_state, f"source_closed:{doc.name}")
        closure.extend(doc / name for name in ("EXECUTION.json", "LAUNCH.json", "TRANSPORT_LAUNCH.json"))
    source = dict(reset=reset, trace=trace, episode=episode, fork_pose=fork_pose,
                  zero=zeroes[0], construction_sha256=cycle.file_sha(construction_path))
    return root, source, parent, [ENTRY, DRAFT, root_path, core.ADAPTED, *source_paths, *source_index,
                                  *static_index, *zero_paths, *closure]


def job(arm):
    return dict(arm=arm, id=f"arm_{arm}", kind=tuple(OFFSETS)[arm - 1], prefix=DECISION)


def contexts_for(source, policy):
    common = {}
    return [dict(job(arm), source=source, policy=policy, common=common) for arm in (1, 2)]


def run_holds(session, context, actor, torch, integration, emit, save, guard):
    failure_names = {"FAILED_15300.npz": "FAILED_13700.npz", "FAILED_15400.npz": "FAILED_13800.npz"}
    with patch.multiple(late, DECISION=DECISION, FORK=FORK, RESUME=RESUME, NOMINAL_HEX=NOMINAL_HEX,
                        SIGNED_HEX=SIGNED_HEX, PREFIX_DIGEST=PREFIX_DIGEST, signed_command=signed_command):
        late.run_holds(session, context, actor, torch, integration, emit,
                       lambda name, data: save(failure_names.get(name, name), data), guard)


def open_arm(session_type, worker, reset_job, root, source, folder, guard):
    import mujoco

    require(mujoco.get_mjcb_control() is None, "native_controller_ownership")
    reset = central.reset
    with patch.multiple(reset.baseline, LOWER=reset.LOWER, UPPER=reset.UPPER):
        session, before, _, moved = reset.open_training_session(
            session_type, worker, reset_job, root, guard, lambda: None, False, evidence_folder=folder)
    try:
        expected = source["zero"]
        require(before == expected["before"] and moved == expected["moved"]
                and reset.matching_leaves(session.env, root["obstacles"]) == expected["collision_tree_leaves"]
                and cycle.file_sha(folder / "CONSTRUCTION.json") == source["construction_sha256"]
                and core.inspect_reset(session) == source["reset"] and not session.env._collision(),
                "central_qualified_reset")
        return session
    except BaseException:
        session.close()
        raise


def execute(auth, root, contexts, logic, session_type, worker, guard):
    integration = worker["owner"].E.N.K.R.integration
    _, actor, _ = core.load_models(logic, auth)
    reset_job, = core.jobs(dict(roots=[root]))
    reset_job.update(fullfield_start_pose=[*root["start"], root["start_yaw_rad"]],
                     stage_field_xy=[root["field_xy_m"][side] for side in ("lower", "upper")])
    for context in contexts:
        guard()
        source = context["source"]
        arm = job(context["arm"])
        folder = RUN / arm["id"]
        folder.mkdir()
        cycle.write(folder / "ATTEMPT.json", dict(arm, policy=actor.phash(), reset=source["reset"]))
        try:
            session = open_arm(session_type, worker, reset_job, root, source, folder, guard)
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
    with patch.multiple(late, DOC=DOC, UNIT=UNIT, DRAFT=DRAFT, REGISTRATION=REGISTRATION,
                        LAUNCH_AUTHORIZATION=LAUNCH_AUTHORIZATION, PREP=PREP, LOCK=LOCK, VERIFICATION=VERIFICATION,
                        FORK=FORK, RESUME=RESUME, DECISION=DECISION, SIGNED_HEX=SIGNED_HEX, BUDGET=BUDGET,
                        source_inputs=source_inputs, contexts_for=contexts_for, job=job):
        return late.locked_contract(allow_launch)


def findings(result, status):
    return late.findings(result, status).replace("南界矩形第 15,300 步", "中央东向三矩形第 13,700 步", 1)


def main(mode):
    import memory_weighted_north_wall_800_first_steer_audit as lifecycle_audit
    from memory_weighted_central_east_13700_signed_steer_audit import audit_pair

    with patch.multiple(lifecycle, DOC=DOC, RUN=RUN, ENTRY=ENTRY, UNIT=UNIT,
                        locked_contract=locked_contract, execute=execute, findings=findings), patch.object(
                            lifecycle_audit, "audit_pair", audit_pair):
        lifecycle.main(mode)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    main(mode)
