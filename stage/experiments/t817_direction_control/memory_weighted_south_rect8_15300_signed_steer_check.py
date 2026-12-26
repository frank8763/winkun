"""Zero-physics verification of the production dispatch and cold reconstruction."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np

import memory_weighted_north_wall_800_first_steer_audit as lifecycle_audit
import memory_weighted_south_inner_900_first_steer_check as fixture
import memory_weighted_south_rect8_15300_signed_steer as entry
import memory_weighted_south_rect8_15300_signed_steer_audit as cold

core, cycle, require = entry.core, entry.cycle, entry.require
D, H, FORK, RESUME = entry.DECISION, entry.HOLD, entry.FORK, entry.RESUME
ZERO = dict(native_initializations=0, native_physics_steps=0, optimizer_updates=0)
FORK_FAILURES = {
    "fork_count": "fork_step_count",
    "fork_integral_clock": "integral_15300",
    "fork_integral": "fork_integral_digest",
    "unsimulated_archive_digest": "fork_integral_digest",
    "fork_packet": "fork_packet",
    "fork_previous": "fork_previous",
    "fork_history": "fork_history",
    "fork_telemetry_pose": "fork_archived_pose",
    "fork_hidden_before": "fork_hidden_before",
    "fork_proposal": "fork_original_proposal",
    "fork_hidden_after": "fork_hidden_after",
    "paired_fork": "paired_fork_state",
    "wrong_sign": "fork_replacement",
}
RESUME_FAILURES = {
    "resume_clock": "resume_step_clock",
    "resume_step": "resume_step_clock",
    "resume_count": "resume_hold_count",
    "resume_integral_clock": "integral_15400",
    "resume_previous": "resume_actual_previous",
    "resume_packet_previous": "resume_packet_previous",
    "resume_packet_body": "resume_completed_hold",
    "resume_captured_packet": "resume_captured_packet",
    "resume_completed_digest": "resume_live_integral_digest",
    "resume_integral": "resume_live_integral_digest",
    "resume_history": "resume_live_integral_digest",
    "resume_hidden_before": "resume_hidden_before",
    "resume_proposal": "resume_proposal",
    "resume_hidden_after": "resume_hidden_after",
}


class ClockFixture(fixture.Fixture):
    """Use the actual hold loop after the prefix with a clock-only stepper."""

    def __init__(self, context, case):
        super().__init__(context, case)
        if case == "terminal_at_handback":
            self.end = RESUME

    def integration(self, _env):
        value = self.context["snapshot"]["integration"].copy()
        value[0] = self.env.data.time
        return value

    def packet(self):
        packet = super().packet().copy()
        if (self.steps, self.defect) in ((FORK, "fork_packet"), (RESUME, "resume_packet_body")):
            return fixture.flipped(packet)
        if (self.steps, self.defect) == (RESUME, "resume_packet_previous"):
            packet[117:119] = self.source["trace"]["actions"][D]
        return packet

    def emit(self, packet, action):
        start = self.steps
        super().emit(packet, action)
        if (start, self.defect) in ((FORK - H, "fork_count"), (FORK, "resume_count")):
            self.pn -= 1
        if (start, self.defect) == (FORK, "resume_previous"):
            self.previous = self.source["trace"]["actions"][D].copy()
        if (start, self.defect) == (FORK, "resume_step"):
            self.env.step_count -= 1
        if (start, self.defect) == (FORK, "resume_clock"):
            self.env.data.time -= .002
        if (start, self.defect) == (FORK, "resume_completed_digest"):
            self.digests[-1] = fixture.flipped(self.digests[-1])


def replay_policy(actor, torch, source, role, guard):
    trace = source["trace"]
    entry.replay.start_actor(actor)
    hidden = None
    with torch.inference_mode():
        for index, packet in enumerate(trace["packets"]):
            guard()
            before = hidden
            if role == "main":
                command, hidden = entry.replay.step_actor(actor, torch, packet, hidden)
            else:
                command, hidden = entry.direct_proposal(actor, torch, packet, hidden)
            require(core.same(command, trace["actions"][index]), f"archived_t786_command:{index}")
            if index == D:
                proof = dict(hidden_before_sha256=entry.digest(before.numpy()),
                             hidden_after_sha256=entry.digest(hidden.numpy()),
                             nominal_command_hex=command.tobytes().hex())
    return dict(proof, verified_archived_proposals=len(trace["actions"]))


def run_case(context, actor, torch, case, guard):
    session = ClockFixture(context, case)
    expected_digest = entry.PREFIX_DIGEST if case == "unsimulated_archive_digest" else context["simulated_digest"]
    if case == "paired_fork":
        context = dict(context, common={"integration": fixture.flipped(context["snapshot"]["integration"])})
    if case == "fork_telemetry_pose":
        source = dict(context["source"], fork_pose=fixture.flipped(context["source"]["fork_pose"]))
        context = dict(context, source=source)
    steps = []
    original_step, capture, replacement = (
        entry.replay.step_actor, entry.crossover.capture_boundary, entry.signed_command)

    def advance(model, tensor, packet, hidden):
        steps.append(session.steps)
        action, result = original_step(model, tensor, packet, hidden)
        if (session.steps, case) in ((FORK, "fork_proposal"), (RESUME, "resume_proposal")):
            action = fixture.flipped(action)
        if (session.steps, case) in ((FORK - H, "fork_hidden_before"), (FORK, "fork_hidden_after"),
                                     (RESUME, "resume_hidden_after")):
            result = tensor.from_numpy(fixture.flipped(result.numpy()))
        return action, result

    def snapshot(*args):
        state = capture(*args)
        if (session.steps, case) in ((FORK, "fork_integral_clock"), (RESUME, "resume_integral_clock")):
            state["integration"][0] += .002
        changes = {
            (FORK, "fork_integral"): ("integration", 1),
            (FORK, "fork_previous"): ("previous", 0),
            (FORK, "fork_history"): ("history_poses", 0),
            (RESUME, "resume_integral"): ("integration", 1),
            (RESUME, "resume_captured_packet"): ("packet", 0),
            (RESUME, "resume_history"): ("history_times", 0),
            (RESUME, "resume_hidden_before"): ("hidden_before", 0),
        }
        if (session.steps, case) in changes:
            key, index = changes[session.steps, case]
            state[key] = state[key].copy()
            flat = state[key].reshape(-1)
            flat[index:index + 1] = fixture.flipped(flat[index:index + 1])
        return state

    def command(proposal, sign):
        return replacement(proposal, sign if case != "wrong_sign" else
                           ("positive" if sign == "negative" else "negative"))

    with patch.object(entry.replay, "step_actor", advance), patch.object(entry.crossover, "capture_boundary", snapshot), \
            patch.object(entry, "signed_command", command), patch.object(entry, "PREFIX_DIGEST", expected_digest):
        try:
            entry.run_holds(session, context, actor, torch, session.integration, session.emit, session.save, guard)
        except entry.ContractViolation as exc:
            error = (FORK_FAILURES | RESUME_FAILURES).get(case)
            require(str(exc) == error, f"{case}: expected {error}, got {exc}")
            interventions = int(case in RESUME_FAILURES)
            failure_file = "FAILED_15400.npz" if interventions else "FAILED_15300.npz"
            require(len(session.emitted) == D + interventions and failure_file in session.saves
                    and "resume.npz" not in session.saves, f"{case}: dispatch_after_failed_gate")
            require(session.charged == session.clock_calls == list(range(FORK + 1, FORK + 1 + interventions * H)),
                    f"{case}: failed_gate_ledger")
            return dict(case=case, stop=str(exc), simulated_intervention_dispatches=interventions,
                        autonomous_dispatches=0)

    require(case in ("handback", "early_terminal", "terminal_at_handback"), f"{case}: expected_stop")
    require(session.charged == session.clock_calls == list(range(FORK + 1, session.end + 1)),
            f"{case}: simulated_ledger")
    trace = session.trace()
    fork, resume = session.saves["fork.npz"], session.saves.get("resume.npz")
    require(steps.count(FORK) == 1 and steps.count(RESUME) == int(case == "handback")
            and (resume is not None) == (case == "handback"), f"{case}: handback_count")
    with patch.object(entry, "PREFIX_DIGEST", expected_digest):
        cold.audit_commands(trace, context, actor, torch, fork, resume, guard)
    account = dict(physics=session.steps, completed_holds=len(session.rows))
    breakdown = cold.audit_ledger(account, trace, fork, resume, session.steps)
    record = dict(case=case, simulated_step_ledger=breakdown, autonomous_dispatches=int(resume is not None))
    if resume is not None:
        rejected = []
        for key in ("hidden_before", "hidden", "autonomous_command", "previous", "previous_digest"):
            changed = dict(resume, **{key: fixture.flipped(resume[key])})
            try:
                with patch.object(entry, "PREFIX_DIGEST", expected_digest):
                    cold.audit_commands(trace, context, actor, torch, fork, changed, guard)
            except entry.ContractViolation:
                rejected.append(key)
        require(len(rejected) == 5, "cold_handback_tamper_detection")
        record.update(actual_previous_hex=resume["previous"].tobytes().hex(),
                      resumed_command_hex=resume["autonomous_command"].tobytes().hex(),
                      resumed_hidden_sha256=entry.digest(resume["hidden"]), cold_rejected_fields=rejected)
    return record


def input_pins(paths, parent, runtime, logic):
    pins = dict(parent["inputs_sha256"])
    for group in (cycle.read(entry.endpoint.zero.DOC / "AUTHORIZATION.json")["inputs_sha256"],
                  runtime["runtime_hashes"]):
        for name, sha in group.items():
            require(pins.setdefault(name, sha) == sha, f"inherited_pin:{name}")
    protocol = Path(logic.L.C.BASE).resolve()
    paths.extend((Path(__file__).resolve(), Path(cold.__file__).resolve(), protocol,
                  Path(logic.L.C.read(protocol)["initial"]["path"]).resolve(), entry.pair.volume.ENTRY,
                  Path(lifecycle_audit.__file__).resolve()))
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name:
            path = Path(name).resolve()
            if path.suffix == ".py" and path.is_relative_to(cycle.ROOT) and path.is_file():
                paths.append(path)
    for path in paths:
        name = entry.pair.relative(path)
        require(not any(word in name for word in cycle.FORBIDDEN), "permitted_inputs_only")
        sha = cycle.file_sha(path)
        require(pins.setdefault(name, sha) == sha, f"dependency_pin:{name}")
    entry.shared.verify_pins(pins)
    return dict(sorted(pins.items()))


def check_role(role, deadline):
    cpu = {entry.RESOURCES["role_cpus"][role]}
    require(os.sched_getaffinity(0) == cpu, "zero_role_affinity")
    root, source, parent, paths = entry.source_inputs()
    _, logic, _, factory = entry.crossover.registered.modules()
    os.sched_setaffinity(0, cpu)
    entry.replay.install_offline_guard(logic)
    entry.endpoint.zero.open_training_session = core.setup_native = core.open_session = core.forbid
    torch = logic.L.torch
    torch.optim.Optimizer.__init__ = core.forbid
    require(torch.get_num_threads() == 1 and not torch.cuda.is_initialized(), "offline_cpu_and_threads")
    runtime = factory.install(logic)
    require(runtime["factory_code_unchanged"] and not runtime["sealed_data_read"], "native_factory_hashes")
    guard = cycle.runner.front.make_guard(deadline, audit=True)
    _, actor, _ = core.load_models(logic, parent)
    policy = replay_policy(actor, torch, source, role, guard)

    integral = source["episode"]["initial_native_integration"].copy()
    integral[0] = FORK * .002
    integral[entry.POSE_IN_INTEGRAL] = source["fork_pose"]
    simulated_digest = entry.north.archive_hold_digest(source["episode"], D - 1, integral)
    require(simulated_digest != entry.PREFIX_DIGEST, "simulated_integral_must_not_pass_archived_digest")
    trace = dict(source["trace"], digests=source["trace"]["digests"].copy())
    trace["digests"][D - 1] = np.frombuffer(bytes.fromhex(simulated_digest), dtype=np.uint8)
    simulated_source = dict(source, trace=trace, fork={"clock_s": np.asarray((FORK-H)*.002)})
    arms = []
    with patch.multiple(fixture, DECISION=D, HOLD=H, FORK=FORK, RESUME=RESUME):
        for context in entry.contexts_for(simulated_source, policy):
            context.update(snapshot=dict(integration=integral, clock_s=np.asarray(FORK*.002)),
                           simulated_digest=simulated_digest)
            cases = [run_case(context, actor, torch, case, guard) for case in
                     ("handback", "early_terminal", "terminal_at_handback", *FORK_FAILURES, *RESUME_FAILURES)]
            arms.append(dict(kind=context["kind"], command_hex=entry.SIGNED_HEX[context["kind"]], cases=cases))
    entry.replay.check_final_hold()
    require(entry.CAP == FORK + H + entry.BUDGET["max_autonomous_per_arm"]
            and entry.BUDGET["max_physics"] == 2 * entry.CAP == 69_394 and (entry.CAP - RESUME) % H == 97,
            "fixed_budget")
    pins = input_pins(paths, parent, runtime, logic)
    guard()
    cycle.write(entry.PREP / f"{role}_result.json", dict(
        root_id=root["id"], **ZERO, policy=policy, arms=arms, budget=entry.BUDGET, final_97_hold_mock_pass=True,
        fork_step=FORK, handback_step=RESUME, recorded_fork_pose_sha256=entry.digest(source["fork_pose"]),
        runtime_versions=entry.crossover.runtime_versions(), inputs_sha256=pins,
        fixture_scope="Replay archived packets offline; recorded fork pose embedded in a synthetic 203-item integral, clock-only hold and handback. "
                      "Live integrations and live perturbed packet await separately authorized native execution."))


def verify():
    resources = entry.RESOURCES
    cycle.quiet()
    require(not any(path.exists() for path in (entry.PREP, entry.DOC, entry.RUN)), "unique_preflight")
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().removeprefix("0::").lstrip("/")
    require(int((group / "memory.max").read_text()) == resources["memory_max_bytes"]
            and int((group / "memory.swap.max").read_text()) == resources["swap_max_bytes"]
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "preflight_service_resources")
    used = int(subprocess.check_output(["du", "-sb", str(core.supervisor.RUNS)]).split()[0])
    require(used + resources["run_bytes_max"] + resources["disk_reserve_bytes"] < resources["global_guard_bytes"]
            and shutil.disk_usage(cycle.ROOT).free > resources["min_free_bytes"], "preflight_disk_budget")
    start = time.time()
    seconds = core.supervisor.wait_for_clear_cores(start + resources["admission_limit_s"])
    entry.PREP.mkdir()
    try:
        for role, cpu in resources["role_cpus"].items():
            deadline = min(start + resources["total_computation_limit_s"], time.time() + resources["role_limit_s"])
            subprocess.run(["taskset", "-c", str(cpu), sys.executable, str(Path(__file__).resolve()),
                            role, str(deadline)], check=True, timeout=max(1., deadline-time.time()))
        first, second = (entry.PREP / f"{role}_result.json" for role in ("main", "audit"))
        require(first.read_bytes() == second.read_bytes(), "cold_preflight_byte_match")
        result = cycle.read(first)
        pins = result.pop("inputs_sha256")
        try:
            entry.locked_contract(allow_launch=True)
        except entry.ContractViolation as exc:
            require(str(exc) == "separate_native_authorization_required", "unregistered_launch_fails_closed")
        else:
            raise AssertionError("Launch accepted without registration and authorization")
        cycle.write(entry.LOCK, dict(state="INPUTS_LOCKED", inputs_sha256=pins,
                                    runtime_versions=result["runtime_versions"]))
        cycle.write(entry.VERIFICATION, dict(state="ZERO_PHYSICS_PASS", **result,
                    main_cold_byte_identical=True, role_result_sha256=cycle.file_sha(first),
                    input_lock_sha256=cycle.file_sha(entry.LOCK), pinned_paths=len(pins),
                    smt_isolation_seconds=seconds, native_launch_without_authorization_blocked=True,
                    verifier_process=dict(pid=os.getpid(), startticks=cycle.service.startticks(os.getpid()),
                                          invocation_id=os.environ["INVOCATION_ID"])))
        entry.locked_contract()
        cycle.quiet()
        require(not entry.DOC.exists() and not entry.RUN.exists(), "only_preflight_outputs")
    except BaseException:
        cycle.write(entry.PREP / "FAILED_PREFLIGHT.json",
                    dict(state="FAILED_ZERO_PHYSICS", **ZERO, failure=traceback.format_exc()))
        raise
    print(f"ZERO_PHYSICS_PASS {len(pins)} pins, {(len(FORK_FAILURES)+len(RESUME_FAILURES))*2} stopped dispatches")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        verify()
    else:
        role, cutoff = sys.argv[1:]
        check_role(role, float(cutoff))
