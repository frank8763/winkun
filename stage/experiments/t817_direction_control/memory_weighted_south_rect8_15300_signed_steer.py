"""Fixed late T786 continuations using the closed south-rectangle endpoint archive."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_south_rect8_11800_signed_steer as earlier

cycle, pair, core = earlier.cycle, earlier.pair, earlier.core
shared, north, replay, crossover = earlier.shared, earlier.north, earlier.replay, earlier.crossover
endpoint, lifecycle = earlier.endpoint, earlier.lifecycle
require, ContractViolation, digest = earlier.require, earlier.ContractViolation, earlier.digest
HISTORY = earlier.HISTORY
DECISION, HOLD, CAP = 153, 100, 34_697
FORK, RESUME = DECISION * HOLD, (DECISION + 1) * HOLD
ENTRY = Path(__file__).resolve()
DOC = cycle.DOC / "south_rect8_15300_signed_steer"
RUN = cycle.RUN / DOC.name
PREP = RUN.with_name(DOC.name + "_preflight")
DRAFT = cycle.DOC / "SOUTH_RECT8_15300_SIGNED_STEER_PREREG_DRAFT.md"
UNIT = "stage-south-rect8-15300-signed-steer.service"
REGISTRATION = DOC / "AUTHORIZATION.json"
LAUNCH_AUTHORIZATION = DOC / "NATIVE_LAUNCH_AUTHORIZATION.json"
LOCK, VERIFICATION = PREP / "NATIVE_INPUT_LOCK.json", PREP / "PREFLIGHT.json"
BUDGET = earlier.BUDGET | dict(max_replay_per_arm=FORK, max_autonomous_per_arm=CAP - RESUME)
RESOURCES = earlier.RESOURCES
NOMINAL_HEX = "b20d763fe17f673f"
SIGNED_HEX = {"negative": "b20d763fcdd15f3f", "positive": "b20d763ff52d6f3f"}
OFFSETS = earlier.OFFSETS
PREFIX_DIGEST = "a13cbcb8407728609dabc80b1ad891ef73ddd5bcd0801a89640ad5e78220ec12"
NOMINAL_STEPS = earlier.NOMINAL_STEPS
SOURCE_POLICY = earlier.SOURCE_POLICY
POSE_IN_INTEGRAL = 1 + np.asarray(endpoint.POSTURE)
signed_command, check_integral, direct_proposal = earlier.signed_command, earlier.check_integral, earlier.direct_proposal
production_holds, production_fork = earlier.run_holds, earlier.check_fork


def source_inputs():
    # The earlier reader verifies the unchanged nominal archive and original reset.
    root, source, parent, evidence = earlier.source_inputs()
    require(cycle.file_sha(DRAFT) == "054578824b064782724cbd53034cc1bddf298771ba2ecaade1658efe8918add9",
            "fixed_late_draft")
    previous_index = cycle.verified_index(earlier.DOC, [earlier.DOC / "RESULTS.md", earlier.DOC / "EXECUTION.json"])
    require(cycle.file_sha(previous_index[0]) == "f8606b1323ddeed5a317a0adda3541a4fef7fddf7bd56766969a66844082aad1"
            and cycle.verified_close(earlier.DOC, backup=False)["qualification_state"] == "both_arrived",
            "closed_earlier_comparison")
    trace = source["trace"]
    require(digest(trace["digests"][:DECISION]) == "4a19ffaa5c31352a7f729502a3c915e2c7efe7bc6ae3a79feebb671d5ee8f2c3"
            and digest(trace["actions"][:DECISION]) == "d3679fc923082096728091a8e489df990c491c21380d6ec7e906025da69950fc"
            and digest(trace["packets"][:DECISION+1]) == "e2d44b790ea4607e75103005cd0b978b8ecd693595cab867d14b38bfa961bba0"
            and digest(trace["packets"][DECISION]) == "ef2341a59e54dc198e91aded5051e3cf2635b2afc37d6c7442488c5a6176d6ce"
            and digest(trace["packets"][DECISION+1]) == "fc2333967daf65d0cda1b56849ccd9d789d31146a3942ab58e072e2c123b2062"
            and trace["actions"][DECISION-1].tobytes().hex() == "e820763f07ab663f"
            and trace["digests"][DECISION-1].tobytes().hex() == PREFIX_DIGEST, "locked_late_prefix")
    nominal = trace["actions"][DECISION]
    require(nominal.tobytes().hex() == NOMINAL_HEX
            and all(signed_command(nominal, sign).tobytes().hex() == value for sign, value in SIGNED_HEX.items()),
            "locked_late_commands")
    telemetry_path = endpoint.RUN / "audit" / "physics.f64"
    telemetry = np.fromfile(telemetry_path, dtype="<f8").reshape(-1, endpoint.ROW_SIZE)
    require(len(telemetry) == NOMINAL_STEPS and np.array_equal(telemetry[:, 0], np.arange(1, NOMINAL_STEPS+1))
            and np.allclose(telemetry[:, 1], telemetry[:, 0] * .002, rtol=0., atol=1e-8),
            "locked_nominal_step_clock")
    distance = np.linalg.norm(telemetry[:, 2:4] - root["goal"], axis=1)
    i, = np.flatnonzero((distance[:-1] > .25) & (distance[1:] <= .25))
    crossing = i + 1 + (distance[i] - .25) / (distance[i] - distance[i+1])
    require(FORK - HOLD < crossing < FORK and NOMINAL_STEPS - RESUME == 109, "fixed_late_decision")
    source["fork_pose"] = telemetry[FORK-1, 2:16].copy()
    provenance = [earlier.DOC / name for name in ("RESULTS.md", "EXECUTION.json", "LAUNCH.json", "TRANSPORT_LAUNCH.json")]
    return root, source, parent, [*evidence, *previous_index, *provenance, DRAFT, ENTRY]


def job(arm):
    return dict(arm=arm, id=f"arm_{arm}", kind=tuple(OFFSETS)[arm-1], prefix=DECISION)


def contexts_for(source, policy):
    common = {}
    return [dict(job(arm), source=source, policy=policy, common=common) for arm in (1, 2)]


def check_fork(session, context, state):
    production_fork(session, context, state)
    require(core.same(state["integration"][POSE_IN_INTEGRAL], context["source"]["fork_pose"]),
            "fork_archived_pose")


def run_holds(session, context, actor, torch, integration, emit, save, guard):
    failure_names = {"FAILED_11800.npz": "FAILED_15300.npz", "FAILED_11900.npz": "FAILED_15400.npz"}
    with patch.multiple(earlier, DECISION=DECISION, FORK=FORK, RESUME=RESUME, NOMINAL_HEX=NOMINAL_HEX,
                        SIGNED_HEX=SIGNED_HEX, PREFIX_DIGEST=PREFIX_DIGEST, check_fork=check_fork,
                        signed_command=signed_command):
        production_holds(session, context, actor, torch, integration, emit,
                         lambda name, arrays: save(failure_names.get(name, name), arrays), guard)


def execute(auth, root, contexts, logic, session_type, worker, guard):
    with patch.multiple(earlier, RUN=RUN, job=job, run_holds=run_holds):
        earlier.execute(auth, root, contexts, logic, session_type, worker, guard)


def locked_contract(allow_launch=False):
    require(__debug__, "assertions_required")
    if allow_launch:
        require(REGISTRATION.is_file() and LAUNCH_AUTHORIZATION.is_file(), "separate_native_authorization_required")
    lock, proof = cycle.read(LOCK), cycle.read(VERIFICATION)
    require(not (PREP / "FAILED_PREFLIGHT.json").exists()
            and lock["state"] == "INPUTS_LOCKED" and lock["runtime_versions"] == crossover.runtime_versions()
            and proof["state"] == "ZERO_PHYSICS_PASS" and proof["main_cold_byte_identical"]
            and proof["fork_step"] == FORK and proof["handback_step"] == RESUME
            and proof["budget"] == BUDGET and proof["input_lock_sha256"] == cycle.file_sha(LOCK)
            and len(lock["inputs_sha256"]) == proof["pinned_paths"]
            and proof["native_initializations"] == proof["native_physics_steps"] == proof["optimizer_updates"] == 0,
            "sealed_rect8_late_preflight")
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
                and registered.get("native_launch_authorized") is False, "registered_rect8_late_contract")
        require(cycle.read(LAUNCH_AUTHORIZATION) == dict(
            state="AUTHORIZED", unit=UNIT, registration_sha256=cycle.file_sha(REGISTRATION),
            verification_sha256=cycle.file_sha(VERIFICATION), max_native=2, max_physics=69_394),
            "separate_launch_authorization")
        config["inputs_sha256"] = config["inputs_sha256"] | {
            pair.relative(path): cycle.file_sha(path) for path in (REGISTRATION, LAUNCH_AUTHORIZATION, LOCK, VERIFICATION)}
    return config, root, contexts


def findings(result, status):
    return earlier.findings(result, status).replace("11,800", "15,300", 1)


def main(mode):
    import memory_weighted_north_wall_800_first_steer_audit as lifecycle_audit
    from memory_weighted_south_rect8_15300_signed_steer_audit import audit_pair

    with patch.multiple(lifecycle, DOC=DOC, RUN=RUN, ENTRY=ENTRY, UNIT=UNIT,
                        locked_contract=locked_contract, execute=execute, findings=findings), patch.object(
                            lifecycle_audit, "audit_pair", audit_pair):
        lifecycle.main(mode)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    main(mode)
