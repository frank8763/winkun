"""Seal the fixed prefix and exercise the real issue gates using a fake clock."""

import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_16000_reduced_steer as entry
import memory_weighted_east_extension_16000_reduced_steer_audit as cold


cycle, core, require = entry.cycle, entry.core, entry.require
D, H, R = entry.DECISION, entry.HOLD, entry.HAND_BACK
FORK, RESUME = entry.FORK, entry.RESUME
ZERO = dict(native_initializations=0, native_physics_steps=0, optimizer_updates=0)
CODE = Path(__file__).resolve()
FAULTS = {
    "fork_packet": "completed_hold_packet",
    "fork_previous": "completed_hold_actual_command",
    "fork_step_count": "completed_hold_count",
    "fork_hold_count": "completed_hold_count",
    "fork_clock": "integral_16000",
    "fork_integral": "completed_hold_integral_digest",
    "fork_integral_archive": "fork_archived_integral",
    "fork_qpos": "fork_archived_qpos",
    "fork_history": "completed_hold_integral_digest",
    "fork_hidden_before": "fork_locked_hidden_before",
    "fork_hidden_after": "hidden_exact",
    "fork_proposal": "proposal_exact",
    "fork_policy_lock": "fork_locked_proposal",
    "fork_hidden_after_lock": "fork_locked_hidden_after",
    "fork_reduction": "fork_locked_reduction",
    "resume_previous": "completed_hold_actual_command",
    "resume_old_packet_previous": "completed_hold_actual_command",
    "resume_packet": "completed_hold_packet",
    "resume_step_count": "completed_hold_count",
    "resume_hold_count": "completed_hold_count",
    "resume_clock": "integral_16100",
    "resume_integral": "completed_hold_integral_digest",
    "resume_digest": "completed_hold_integral_digest",
    "resume_history": "completed_hold_integral_digest",
    "resume_hidden_before": "carried_hidden_exact",
    "resume_hidden_after": "hidden_exact",
    "resume_proposal": "proposal_exact",
}


def changed(array):
    copy = array.copy()
    copy.reshape(-1).view(np.uint8)[0] ^= 1
    return copy


def seal_archive(source, actor, torch, role, guard):
    trace, episode = source["trace"], source["episode"]
    require(core.same(trace["starts"][:D+1], np.arange(D+1, dtype=np.int64)*H)
            and (episode["native_counts"][:D] == H).all() and not episode["end_flags"][:D].any()
            and not source["physics"]["flags"][:FORK].any() and not trace["stochastic"][:D+1].any()
            and core.same(trace["packets"][:D+1], episode["states"][:D+1])
            and core.same(trace["packets"][1:D+1], episode["next_states"][:D])
            and core.same(trace["actions"][:D], episode["actions"][:D])
            and core.same(trace["packets"][1:D+1, 117:119], trace["actions"][:D])
            and (trace["packets"][1:D+1,119] == np.float32(1.)).all(), "archived_prefix_rows")
    advance = entry.replay.step_actor if role == "main" else entry.short.direct_proposal
    entry.replay.start_actor(actor)
    hidden = None
    with torch.inference_mode():
        for index, packet in enumerate(trace["packets"][:D+1]):
            guard()
            before = hidden
            proposal, hidden = advance(actor, torch, packet, hidden)
            boundary = source["boundaries"].get(index)
            if boundary is not None:
                require(core.same(before.numpy(), boundary["hidden_before"])
                        and core.same(hidden.numpy(), boundary["hidden"])
                        and core.same(proposal, boundary["original_command"]), f"archived_policy_boundary:{index}")
                require(entry.north.archive_hold_digest(episode, index-1, boundary["integration"])
                        == trace["digests"][index-1].tobytes().hex(), f"archived_integral_boundary:{index}")
            if role == "main":
                command = entry.eight.adjusted(proposal) if 121 <= index < 129 else proposal
            else:
                command = cold.command_for(proposal, index) if index < D else proposal
            require(core.same(command, trace["actions"][index]), f"archived_policy_command:{index}")
    replacement = entry.reduced(proposal) if role == "main" else cold.command_for(proposal, D)
    require(entry.digest(replacement) == entry.COMMAND_SHA and core.same(proposal[:1], replacement[:1]),
            "archived_replacement_bytes")
    return dict(hidden_before_sha256=entry.digest(before.numpy()), hidden_after_sha256=entry.digest(hidden.numpy()),
                original_sha256=entry.digest(proposal), original_bytes=proposal.tobytes().hex(),
                command_sha256=entry.digest(replacement), command_bytes=replacement.tobytes().hex(),
                first_packet_sha256=entry.PACKET_SHA, archived_hold_159_sha256=entry.HOLD_SHA,
                archive_has_full_fork_integral=False)


class MockSession:
    """Use archived prefix rows and synthetic end integrals with no simulator calls."""

    def __init__(self, source, case):
        self.source, self.case = source, case
        self.steps = self.pn = 0
        self.env = SimpleNamespace(step_count=0, data=SimpleNamespace(time=0.))
        self.previous = np.zeros(2, np.float32)
        self.rows, self.hist, self.digests = [], [], []
        self.w = SimpleNamespace(get=lambda _env: self.history())
        self.packets, self.actions, self.starts, self.saves = [], [], [], {}
        self.synthetic_steps = 0
        self.terminal = False
        self.tail = 37 if case == "early_terminal" else None

    def history(self):
        return tuple(self.source["episode"][key][self.steps//H].copy() for key in entry.HISTORY)

    def integral_at(self, index):
        boundary = self.source["boundaries"].get(index)
        if boundary is not None:
            return boundary["integration"].copy()
        integral = self.source["boundaries"][129]["integration"].copy()
        integral[0] = index * H * .002
        integral[1:21] = self.source["qpos"][index*H-1]
        if index == R:
            integral[4] += .0001
        return integral

    def integration(self, _env):
        return self.integral_at(self.steps//H)

    def done(self):
        return self.terminal

    def packet(self):
        packet = self.source["trace"]["packets"][self.steps//H].copy()
        if self.steps >= RESUME:
            packet[0] += np.float32(.001)
            packet[117:] = np.r_[self.previous, np.float32(self.pn / H)]
        return packet

    def save(self, name, state):
        self.saves[name] = state

    def emit(self, packet, command):
        index = self.steps//H
        self.packets.append(packet.copy())
        self.actions.append(command.copy())
        self.starts.append(self.steps)
        ep, trace = self.source["episode"], self.source["trace"]
        history = self.history()
        length = H if index < R else 7
        if index == D and self.tail is not None:
            length = self.tail
        self.steps += length
        self.env.step_count = self.steps
        self.env.data.time = self.integral_at(self.steps//H)[0] if length == H else self.steps*.002
        self.previous, self.pn = command.copy(), length
        self.terminal = length < H or (index == D and self.case == "terminal_at_16100")
        if index < D:
            require(core.same(command, trace["actions"][index]) and core.same(packet, trace["packets"][index]),
                    f"fixture_prefix:{index}")
            self.rows.append((packet, command, length, ep["next_states"][index], ep["poses"][index],
                              ep["next_poses"][index], ep["end_flags"][index].astype(bool), ep["rewards"][index]))
            self.hist.append(history)
            self.digests.append(trace["digests"][index])
            return
        self.synthetic_steps += length
        next_packet = self.packet()
        self.rows.append((packet, command, length, next_packet, ep["poses"][index], ep["next_poses"][index],
                          np.asarray([self.terminal, False, False]), ep["rewards"][index]))
        self.hist.append(history)
        if length == H:
            tested = {**dict(zip(entry.HISTORY, self.history(), strict=True)), "integration": self.integration(None)}
            digest = entry.short.previous.measured_hold_digest(self, tested)
            self.digests.append(np.frombuffer(bytes.fromhex(digest), dtype=np.uint8))

    def trace(self):
        return dict(packets=np.asarray(self.packets), actions=np.asarray(self.actions),
                    starts=np.asarray(self.starts, dtype=np.int64), digests=np.asarray(self.digests))


def run_case(source, policy, actor, torch, case, guard):
    session = MockSession(source, case)
    # The archive binds the real integral by digest. Give this fixture a distinct,
    # internally consistent synthetic integral and digest at the same boundary.
    trace = dict(source["trace"], digests=source["trace"]["digests"].copy())
    fork_integral = session.integral_at(D)
    mock_digest = entry.north.archive_hold_digest(source["episode"], D-1, fork_integral)
    trace["digests"][D-1] = np.frombuffer(bytes.fromhex(mock_digest), dtype=np.uint8)
    mock_source = dict(source, trace=trace)
    session.source = mock_source
    command = cold.command_for(trace["actions"][D], D)
    context = dict(source=mock_source, command=command, policy=policy)
    real_capture = entry.crossover.capture_boundary
    real_prefix = entry.replay_prefix
    real_step = entry.replay.step_actor
    real_direct = entry.short.direct_proposal
    real_reduced = entry.reduced
    fork = case.startswith("fork_")
    step = FORK if fork else RESUME

    def capture(*args):
        state = real_capture(*args)
        if session.steps != step:
            return state
        kind = case.removeprefix("fork_").removeprefix("resume_")
        if kind == "previous":
            state["previous"] = changed(state["previous"])
        elif kind in ("packet", "old_packet_previous"):
            state["packet"] = changed(state["packet"])
            if kind == "old_packet_previous":
                state["packet"][117:119] = trace["actions"][D]
        elif kind == "step_count":
            session.env.step_count -= 1
        elif kind == "hold_count":
            session.pn -= 1
        elif kind == "clock":
            state["clock_s"] += .002
        elif kind in ("integral", "integral_archive", "qpos"):
            k = 1 if kind == "qpos" else 90
            state["integration"][k:k+1] = changed(state["integration"][k:k+1])
            if kind in ("qpos", "integral_archive"):
                shadow = entry.short.previous.measured_hold_digest(session, state)
                session.digests[-1] = np.frombuffer(bytes.fromhex(shadow), dtype=np.uint8)
        elif kind == "history":
            state[entry.HISTORY[0]] = changed(state[entry.HISTORY[0]])
        elif kind == "digest":
            session.digests[-1] = changed(session.digests[-1])
        elif kind == "hidden_before" and not fork:
            state["hidden_before"] = changed(state["hidden_before"])
        return state

    def prefix(*args):
        hidden = real_prefix(*args)
        return torch.from_numpy(changed(hidden.numpy())) if case == "fork_hidden_before" else hidden

    def advance(model, tensor, packet, hidden):
        action, updated = real_step(model, tensor, packet, hidden)
        if session.steps == step:
            if case.endswith("_hidden_after") or case == "fork_hidden_after_lock":
                updated = torch.from_numpy(changed(updated.numpy()))
            elif case.endswith("_proposal") or case == "fork_policy_lock":
                action = changed(action)
        return action, updated

    def direct(model, tensor, packet, hidden):
        action, updated = real_direct(model, tensor, packet, hidden)
        if session.steps == FORK and case == "fork_policy_lock":
            action = changed(action)
        if session.steps == FORK and case == "fork_hidden_after_lock":
            updated = torch.from_numpy(changed(updated.numpy()))
        return action, updated

    def reduced(proposal):
        command = real_reduced(proposal)
        return changed(command) if case == "fork_reduction" else command

    with patch.object(entry.crossover, "capture_boundary", capture), patch.object(entry,
            "replay_prefix", prefix), patch.object(entry.replay, "step_actor", advance), patch.object(
            entry.short, "direct_proposal", direct), patch.object(entry, "reduced", reduced):
        try:
            entry.run_holds(session, context, actor, torch, session.integration, session.emit, session.save, guard)
        except entry.shared.ContractViolation as exc:
            expected = FAULTS[case]
            require(str(exc) == expected, f"fault_reason:{case}:{exc}")
            require(len(session.actions) == (D if fork else R)
                    and f"FAILED_{step}.npz" in session.saves and "resume.npz" not in session.saves,
                    f"fault_disabled_issue:{case}")
            return dict(case=case, stop=expected, reduced_dispatches=int(not fork), autonomous_dispatches=0)

    early = case in ("early_terminal", "terminal_at_16100")
    require(case == "success" or early, f"fault_did_not_stop:{case}")
    require(len(session.actions) == R + (not early) and core.same(session.actions[D], command)
            and session.synthetic_steps == (37 if case == "early_terminal" else 100 if early else 107),
            "mock_dispatch_count")
    fork_state, resume = session.saves["fork.npz"], session.saves.get("resume.npz")
    actual_trace = session.trace()
    cold.audit_commands(actual_trace, context, actor, torch, fork_state, resume, guard)
    account = dict(physics=session.steps, completed_holds=len(session.digests))
    with patch.multiple(cold.prior, FORK=FORK, RESUME=RESUME):
        breakdown = cold.prior.audit_ledger(account, actual_trace, fork_state, resume, session.steps)
    require(breakdown == dict(replay=FORK, intervention=min(H, session.synthetic_steps),
                              autonomous=max(0, session.synthetic_steps-H)), "shared_cold_step_ledger")
    if resume is not None:
        require(core.same(resume["packet"][117:119], command)
                and not core.same(resume["packet"], trace["packets"][R]), "mock_own_history")
        for key, corrupt in (("hidden_before", changed(resume["hidden_before"])),
                             ("original_command", changed(resume["original_command"])),
                             ("previous", trace["actions"][D])):
            try:
                cold.audit_commands(session.trace(), context, actor, torch, fork_state, dict(resume, **{key: corrupt}), guard)
            except entry.shared.ContractViolation:
                continue
            raise AssertionError(f"cold_accepted_corrupt_handback:{key}")
    return dict(case=case, reduced_dispatches=1, autonomous_dispatches=int(not early),
                simulated_postfork_steps=session.synthetic_steps, cold_checks_passed=True)


def check_role(role, deadline):
    cpu = {entry.RESOURCES["role_cpus"][role]}
    require(os.sched_getaffinity(0) == cpu, "zero_role_affinity")
    root, source, parent, paths = entry.source_inputs()
    _, logic, _, factory = entry.crossover.registered.modules()
    os.sched_setaffinity(0, cpu)
    entry.replay.install_offline_guard(logic)
    entry.eight.east.open_training_session = core.setup_native = core.open_session = core.forbid
    torch = logic.L.torch
    torch.optim.Optimizer.__init__ = core.forbid
    require(torch.get_num_threads() == 1 and not torch.cuda.is_initialized(), "offline_cpu_and_threads")
    runtime = factory.install(logic)
    require(runtime["factory_code_unchanged"] and not runtime["sealed_data_read"], "native_factory_hashes")
    guard = cycle.runner.front.make_guard(deadline, audit=True)
    _, actor, _ = core.load_models(logic, parent)
    policy = seal_archive(source, actor, torch, role, guard)
    cases = [run_case(source, policy, actor, torch, case, guard) for case in
             ("success", "early_terminal", "terminal_at_16100", *FAULTS)]
    model, data, ids, target = cold.geometry_for_source(root, source)
    for station in ("0.3", "0.33"):
        reference = source["baseline"]["post9"]["stations"][station]["after"]
        cold.geometry.place(model, data, source["qpos"][reference["step"]-1])
        measured = cold.checked_distances(model, data, (23, 27), target)
        require(all(measured[key] == reference["gap_to_post9_m"][key] for key in ("23", "27")),
                f"cold_baseline_geometry:{station}")
    for injected, expected in ((6., "query_cap"), (0., "distance_witness_mismatch")):
        issues = {}
        with patch.object(cold.geometry.mujoco, "mj_geomDistance", return_value=injected):
            require(cold.checked_distances(model, data, (23,), target, issues)["23"] is None
                    and issues == {"23": expected}, "cold_invalid_geometry_sample")
    require(data.time == 0. and len(ids) == 26, "offline_geometry_only")
    entry.replay.check_final_hold()
    require(entry.CAP == FORK + H + entry.BUDGET["max_autonomous_per_arm"]
            and (entry.CAP-RESUME) % H == 97, "fixed_budget")
    pins = dict(parent["inputs_sha256"])
    for name, sha in runtime["runtime_hashes"].items():
        require(pins.setdefault(name, sha) == sha, f"runtime_pin:{name}")
    protocol = Path(logic.L.C.BASE).resolve()
    paths.extend((entry.ENTRY, CODE, Path(cold.__file__), protocol,
                  Path(logic.L.C.read(protocol)["initial"]["path"]).resolve()))
    for module in tuple(sys.modules.values()):
        p = getattr(module, "__file__", None)
        if p:
            path = Path(p).resolve()
            if path.suffix == ".py" and path.is_relative_to(cycle.ROOT) and path.is_file():
                paths.append(path)
    for path in paths:
        name = entry.pair.relative(path)
        require(not any(word in name for word in cycle.FORBIDDEN), "sealed_source_exclusion")
        sha = cycle.file_sha(path)
        require(pins.setdefault(name, sha) == sha, f"dependency_pin:{name}")
    entry.shared.verify_pins(pins)
    guard()
    cycle.write(entry.PREP / f"{role}_result.json", dict(root_id=root["id"], budget=entry.BUDGET, **ZERO,
        policy=policy, cases=cases, final_97_hold_mock_pass=True, baseline_geometry_verified=True,
        runtime_versions=entry.crossover.runtime_versions(), inputs_sha256=dict(sorted(pins.items())),
        fixture_scope="Archive policy replay, synthetic integral at 16000, synthetic modified hold and handback."))


def verify():
    resources = entry.RESOURCES
    require(not any(path.exists() for path in (entry.PREP, entry.DOC, entry.RUN)), "unique_offline_preflight")
    for name in ("LAUNCH.json", "AUDIT_RECOVERY_LAUNCH.json", "AUDIT_RECONCILIATION_LAUNCH.json",
                 "ARCHIVE_AUDIT_LAUNCH.json", "TRANSPORT_LAUNCH.json"):
        cycle.exited(cycle.read(entry.eight.DOC / name))
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().removeprefix("0::/")
    require(int((group / "memory.max").read_text()) == resources["memory_max_bytes"]
            and int((group / "memory.swap.max").read_text()) == resources["swap_max_bytes"]
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.sched_getaffinity(0) == {14},
            "preflight_resource_scope")
    active = subprocess.check_output(["systemctl", "--user", "list-units", "stage-*.service",
                                      "--state=" + cycle.STATES, "--no-legend", "--plain"], text=True)
    require(all(row.split()[0] == group.name for row in active.splitlines() if row.strip()), "stage_exclusive_preflight")
    with (entry.RUN.parent / "dinner_model.lock").open("a+b") as lockfile:
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        used = int(subprocess.check_output(["du", "-sb", str(core.supervisor.RUNS)]).split()[0])
        require(used+resources["run_bytes_max"]+resources["disk_reserve_bytes"] < resources["global_guard_bytes"]
                and shutil.disk_usage(cycle.ROOT).free > resources["min_free_bytes"], "preflight_disk_admission")
        start = time.time()
        seconds = core.supervisor.wait_for_clear_cores(start+resources["admission_limit_s"])
        entry.PREP.mkdir()
        try:
            for role, cpu in resources["role_cpus"].items():
                deadline = min(start+resources["total_computation_limit_s"], time.time()+resources["role_limit_s"])
                subprocess.run(["taskset", "-c", str(cpu), sys.executable, str(CODE), role, str(deadline)],
                               check=True, timeout=max(1.,deadline-time.time()))
            a, b = (entry.PREP / f"{role}_result.json" for role in ("main", "audit"))
            require(a.read_bytes() == b.read_bytes(), "independent_zero_step_agreement")
            result = cycle.read(a)
            pins = result.pop("inputs_sha256")
            cycle.write(entry.LOCK, dict(state="INPUTS_LOCKED", inputs_sha256=pins,
                                         runtime_versions=result["runtime_versions"]))
            cycle.write(entry.VERIFICATION, dict(state="ZERO_PHYSICS_PASS", **result, main_cold_byte_identical=True,
                role_result_sha256=cycle.file_sha(a), input_lock_sha256=cycle.file_sha(entry.LOCK),
                pinned_paths=len(pins), smt_isolation_seconds=seconds))
            entry.locked_contract()
            try:
                entry.locked_contract(allow_launch=True)
            except entry.shared.ContractViolation as exc:
                require(str(exc) == "separate_native_authorization_required", "native_refusal_reason")
            else:
                raise AssertionError("native path passed without authorization")
            require(not entry.DOC.exists() and not entry.RUN.exists(), "preflight_only")
        except BaseException:
            cycle.write(entry.PREP / "FAILED_PREFLIGHT.json", dict(state="FAILED_ZERO_PHYSICS", **ZERO,
                         failure=traceback.format_exc()))
            raise
    print(f"ZERO_PHYSICS_PASS {len(pins)} pins, {len(FAULTS)} injected stops plus two terminal stops")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        verify()
    else:
        role, deadline = sys.argv[1:]
        check_role(role, float(deadline))
