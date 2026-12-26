"""Run main and cold zero-physics checks inside the existing Stage resource envelope."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_13900_signed_steer as entry
import memory_weighted_east_extension_13900_signed_steer_audit as cold
import memory_weighted_south_inner_900_first_steer_check as fixture

core, cycle = entry.core, entry.cycle
D, FORK, RESUME, HOLD = entry.DECISION, entry.FORK, entry.RESUME, entry.HOLD
flip = fixture.flipped
FORK_ERRORS = {
    "fork_count": "fork_step_count",
    "fork_clock": "integral_13900",
    "fork_integral": "fork_integral_digest",
    "real_integral_required": "fork_integral_digest",
    "fork_packet": "fork_packet",
    "fork_previous": "fork_previous",
    "fork_history": "fork_history",
    "fork_hidden_before": "fork_hidden_before",
    "fork_proposal": "fork_original_proposal",
    "fork_hidden_after": "fork_hidden_after",
    "fork_replacement": "fork_replacement",
    "paired_fork_state": "paired_fork_state",
}
RESUME_ERRORS = {
    "resume_step": "resume_step_clock",
    "resume_clock": "resume_step_clock",
    "resume_count": "resume_hold_count",
    "resume_previous": "resume_actual_previous",
    "resume_packet_previous": "resume_packet_previous",
    "resume_packet_body": "resume_completed_hold",
    "resume_integral_clock": "integral_14000",
    "resume_integral_digest": "resume_live_integral_digest",
    "resume_history": "resume_live_integral_digest",
    "resume_hidden_before": "resume_hidden_before",
    "resume_proposal": "resume_proposal",
    "resume_hidden_after": "resume_hidden_after",
}


class SimulatedHold(fixture.Fixture):
    """Reuse FieldSession.step with an intercepted native stepper and a synthetic integral."""

    def integration(self, _env):
        integral = self.context["snapshot"]["integration"].copy()
        integral[0] = self.env.data.time
        if (self.steps, self.defect) == (FORK, "fork_clock"):
            integral[0] += .002
        if (self.steps, self.defect) == (FORK, "fork_integral"):
            integral[1:2] = flip(integral[1:2])
        if self.steps == RESUME and len(self.rows) == D + 1:
            if self.defect == "resume_integral_clock":
                integral[0] += .002
            if self.defect == "resume_integral_digest":
                integral[1:2] = flip(integral[1:2])
        return integral

    def packet(self):
        packet = super().packet()
        if (self.steps, self.defect) in ((FORK, "fork_packet"), (RESUME, "resume_packet_body")):
            return flip(packet)
        if (self.steps, self.defect) == (RESUME, "resume_packet_previous"):
            packet[117:119] = self.source["trace"]["actions"][D]
        return packet

    def history(self):
        history = super().history()
        if (self.steps, self.defect) == (FORK, "fork_history") or (
                self.steps == RESUME and self.defect == "resume_history" and len(self.rows) == D + 1):
            return (flip(history[0]), *history[1:])
        return history

    def emit(self, packet, action):
        start = self.steps
        super().emit(packet, action)
        if start == FORK - HOLD:
            if self.defect == "fork_count":
                self.pn -= 1
        if start == FORK:
            if self.defect == "resume_step":
                self.env.step_count -= 1
            if self.defect == "resume_clock":
                self.env.data.time -= .002
            if self.defect == "resume_count":
                self.pn -= 1
            if self.defect == "resume_previous":
                self.previous = flip(self.previous)


def seal_policy(actor, torch, context, guard):
    trace = context["trace"]
    entry.replay.start_actor(actor)
    main = independent = None
    with torch.inference_mode():
        for index, packet in enumerate(trace["packets"][:D + 1]):
            guard()
            before = main
            command, main = entry.replay.step_actor(actor, torch, packet, main)
            expected, independent = entry.direct_proposal(actor, torch, packet, independent)
            assert core.same(command, trace["actions"][index]) and core.same(command, expected), index
            assert core.same(main.numpy(), independent.numpy()), index
    return dict(hidden_before_sha256=entry.digest(before.numpy()), hidden_after_sha256=entry.digest(main.numpy()),
                hidden_after=main.numpy().tolist(), original_command_sha256=entry.digest(command),
                full_prefix_proposals_and_hidden_matched=D + 1)


def run_case(context, actor, torch, case, guard):
    session = SimulatedHold(context, case)
    original_advance = entry.replay.step_actor
    if case == "fork_replacement":
        context = dict(context, command=flip(context["command"]))
    if case == "real_integral_required":
        context = dict(context, snapshot=dict(context["snapshot"], prefix_digest=entry.HOLD_SHA))
    if case == "paired_fork_state":
        reference = dict(context["common"])
        reference["integration"] = flip(reference["integration"])
        context = dict(context, common=reference)

    calls = []
    def advance(model, tensor, packet, hidden):
        calls.append(session.steps)
        action, updated = original_advance(model, tensor, packet, hidden)
        if (session.steps, case) in ((FORK, "fork_proposal"), (RESUME, "resume_proposal")):
            action = flip(action)
        if (session.steps, case) in ((FORK - HOLD, "fork_hidden_before"), (FORK, "fork_hidden_after"),
                                     (RESUME, "resume_hidden_after")):
            updated = tensor.from_numpy(flip(updated.numpy()))
        return action, updated

    original_capture = entry.crossover.capture_boundary

    def capture(*args):
        state = original_capture(*args)
        if session.steps == FORK and case == "fork_previous":
            state["previous"] = flip(state["previous"])
        if session.steps == RESUME and case == "resume_hidden_before":
            state["hidden_before"] = flip(state["hidden_before"])
        return state

    with patch.object(entry.replay, "step_actor", advance), patch.object(entry.crossover, "capture_boundary", capture):
        try:
            entry.run_holds(session, context, actor, torch, session.integration, session.emit, session.save, guard)
        except entry.ContractViolation as exc:
            errors = FORK_ERRORS | RESUME_ERRORS
            assert str(exc) == errors[case], (case, str(exc), errors.get(case))
            dispatched = int(case in RESUME_ERRORS)
            assert len(session.emitted) == D + dispatched and "resume.npz" not in session.saves
            assert session.charged == session.clock_calls == list(range(FORK + 1, FORK + 1 + dispatched * HOLD))
            return dict(case=case, stop=str(exc), simulated_interventions=dispatched, autonomous_dispatches=0)

    assert case in ("handback", "early_terminal"), case
    assert session.steps == session.end and session.charged == session.clock_calls == list(range(FORK + 1, session.end + 1))
    assert calls.count(FORK) == 1 and calls.count(RESUME) == int(case == "handback")
    trace = session.trace()
    fork, resume = session.saves["fork.npz"], session.saves.get("resume.npz")
    cold.audit_commands(trace, context, actor, torch, fork, resume, guard)
    account = dict(physics=session.steps, completed_holds=len(session.rows))
    counts = cold.audit_ledger(account, trace, fork, resume, session.steps)
    if resume is not None:
        assert core.same(resume["packet"][117:119], context["command"])
        # Check the cold path detects a byte change even when it is finite.
        for field in ("hidden_before", "hidden", "autonomous_command", "previous"):
            altered = dict(resume, **{field: flip(resume[field])})
            try:
                cold.audit_commands(trace, context, actor, torch, fork, altered, guard)
            except entry.ContractViolation:
                pass
            else:
                raise AssertionError(f"Cold audit accepted changed {field}")
    return dict(case=case, simulated_step_ledger=counts, independent_command_reconstruction=True,
                autonomous_dispatches=int(resume is not None),
                handback_command_sha256=entry.digest(resume["autonomous_command"]) if resume is not None else None,
                handback_hidden_sha256=entry.digest(resume["hidden"]) if resume is not None else None)


def check_role(role, deadline):
    assert os.sched_getaffinity(0) == {entry.RESOURCES["role_cpus"][role]}
    root, source, commands, parent, paths = entry.source_inputs()
    _, logic, _, factory = entry.crossover.registered.modules()
    os.sched_setaffinity(0, {entry.RESOURCES["role_cpus"][role]})
    entry.replay.install_offline_guard(logic)
    entry.east.open_training_session = entry.core.setup_native = entry.core.open_session = core.forbid
    torch = logic.L.torch
    torch.optim.Optimizer.__init__ = core.forbid
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    runtime = factory.install(logic)
    assert runtime["factory_code_unchanged"] and not runtime["sealed_data_read"]
    guard = cycle.runner.front.make_guard(deadline, audit=True)
    _, actor, _ = core.load_models(logic, parent)
    policy = seal_policy(actor, torch, source, guard)
    contexts = entry.contexts_for(source, commands, policy)
    synthetic_integral = source["episode"]["initial_native_integration"].copy()
    synthetic_integral[0] = FORK * .002
    synthetic_digest = entry.north.archive_hold_digest(source["episode"], D - 1, synthetic_integral)
    assert synthetic_digest != entry.HOLD_SHA

    cases = []
    with patch.multiple(fixture, DECISION=D, HOLD=HOLD, FORK=FORK, RESUME=RESUME):
        for context in contexts:
            snapshot = dict(context["snapshot"], integration=synthetic_integral,
                            clock_s=np.asarray(FORK * .002), prefix_digest=synthetic_digest)
            simulated = dict(context, snapshot=snapshot, source=dict(source, fork=dict(clock_s=np.asarray((FORK-HOLD)*.002))))
            results = [run_case(simulated, actor, torch, "handback", guard)]
            results.extend(run_case(dict(simulated, common=dict(simulated["common"])), actor, torch, case, guard)
                           for case in ("early_terminal", *FORK_ERRORS, *RESUME_ERRORS))
            cases.append(dict(arm=context["kind"], command_sha256=context["command_sha256"],
                              command_hex=context["command"].tobytes().hex(), cases=results))
    entry.replay.check_final_hold()
    assert 2 * entry.CAP == 69_394 and (entry.CAP - RESUME) % HOLD == 97

    # The archived endpoint lock includes assets and imports reached only by the
    # real reset, which the zero-physics checker deliberately does not open.
    zero_auth = entry.east.DOC / "AUTHORIZATION.json"
    paths.append(zero_auth)
    pins = dict(parent["inputs_sha256"])
    for inherited in (cycle.read(zero_auth)["inputs_sha256"], runtime["runtime_hashes"]):
        for name, sha in inherited.items():
            assert pins.setdefault(name, sha) == sha, name
    policy_protocol = Path(logic.L.C.BASE).resolve()
    anchor_path = Path(logic.L.C.read(policy_protocol)["initial"]["path"]).resolve()
    paths.extend((entry.ENTRY, Path(cold.__file__).resolve(), Path(__file__).resolve(), policy_protocol, anchor_path))
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name:
            path = Path(name).resolve()
            if path.suffix == ".py" and path.is_relative_to(cycle.ROOT) and path.is_file():
                paths.append(path)
    for path in paths:
        name = entry.pair.relative(path)
        assert not any(word in name for word in cycle.FORBIDDEN)
        sha = cycle.file_sha(path)
        assert pins.setdefault(name, sha) == sha
    entry.shared.verify_pins(pins)
    core.supervisor.check_resources()
    cycle.write(entry.PREP / f"{role}_result.json", dict(
        root_id=root["id"], **dict(native_initializations=0, native_physics_steps=0, optimizer_updates=0),
        budget=entry.BUDGET, final_97_hold_mock_pass=True, policy=policy, arms=cases,
        runtime_versions=entry.crossover.runtime_versions(), inputs_sha256=dict(sorted(pins.items())),
        integral_fixture="Synthetic; measured fork replay and perturbed handback remain runtime checks."))


def verify():
    resources = entry.RESOURCES
    cycle.quiet()
    assert not any(path.exists() for path in (entry.PREP, entry.DOC, entry.RUN))
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().removeprefix("0::").lstrip("/")
    assert int((group / "memory.max").read_text()) == resources["memory_max_bytes"]
    assert int((group / "memory.swap.max").read_text()) == resources["swap_max_bytes"]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    used = int(subprocess.check_output(["du", "-sb", str(core.supervisor.RUNS)]).split()[0])
    assert used + resources["run_bytes_max"] + resources["disk_reserve_bytes"] < resources["global_guard_bytes"]
    assert shutil.disk_usage(cycle.ROOT).free > resources["min_free_bytes"]
    start = time.time()
    seconds = core.supervisor.wait_for_clear_cores(start + resources["admission_limit_s"])
    entry.PREP.mkdir()
    try:
        for role, cpu in resources["role_cpus"].items():
            deadline = min(start + resources["total_computation_limit_s"], time.time() + resources["role_limit_s"])
            subprocess.run(["taskset", "-c", str(cpu), sys.executable, str(Path(__file__).resolve()),
                            role, str(deadline)], check=True, timeout=max(1., deadline-time.time()))
        first, second = (entry.PREP / f"{role}_result.json" for role in ("main", "audit"))
        assert first.read_bytes() == second.read_bytes(), "independent_zero_physics_disagreement"
        result = cycle.read(first)
        pins = result.pop("inputs_sha256")
        cycle.write(entry.LOCK, dict(state="EAST_13900_INPUTS_LOCKED", inputs_sha256=pins,
                                    runtime_versions=result["runtime_versions"]))
        cycle.write(entry.VERIFICATION, dict(state="EAST_13900_ZERO_PHYSICS_PASS", **result,
                    main_cold_byte_identical=True, role_result_sha256=cycle.file_sha(first),
                    input_lock_sha256=cycle.file_sha(entry.LOCK), pinned_paths=len(pins), smt_isolation_seconds=seconds))
        entry.locked_contract()
        for registration in (entry.REGISTRATION, entry.DRAFT):
            with patch.object(entry, "REGISTRATION", registration):
                try:
                    entry.locked_contract(allow_launch=True)
                except entry.ContractViolation as exc:
                    assert str(exc) == "separate_native_authorization_required"
                else:
                    raise AssertionError("Native contract accepted missing authorization")
        cycle.quiet()
        assert all(not path.exists() for path in (entry.DOC, entry.RUN))
    except BaseException:
        cycle.write(entry.PREP / "FAILED_PREFLIGHT.json", dict(
            state="FAILED_ZERO_PHYSICS", native_initializations=0, native_physics_steps=0,
            failure=traceback.format_exc()))
        raise
    print(f"ZERO_PHYSICS_PASS {len(pins)} pins, {(len(FORK_ERRORS)+len(RESUME_ERRORS))*2} blocked dispatch cases")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        verify()
    else:
        role, cutoff = sys.argv[1:]
        check_role(role, float(cutoff))
