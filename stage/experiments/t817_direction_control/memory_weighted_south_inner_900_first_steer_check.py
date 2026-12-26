"""Exercise the production hold entry and cold checks without a native session."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import memory_weighted_south_inner_900_first_steer as entry
import memory_weighted_south_inner_900_first_steer_audit as cold


core, cycle, replay, crossover = entry.core, entry.cycle, entry.replay, entry.crossover
registered = crossover.registered
DECISION, HOLD, FORK, RESUME = entry.DECISION, entry.HOLD, entry.FORK_STEP, entry.RESUME_STEP


def flipped(value):
    changed = value.copy()
    changed.reshape(-1).view(np.uint8)[0] ^= 1
    return changed


class Fixture:
    """Real archived 900-step boundary with an intercepted physical stepper."""

    def __init__(self, context, defect):
        self.context, self.source, self.defect = context, context["source"], defect
        self.end = FORK + 37 if defect == "early_terminal" else RESUME + 7
        self.env = SimpleNamespace(step_count=0, data=SimpleNamespace(time=0.), _pose=lambda: [0., 0., 0.],
                                   _goal_state=lambda: (None, 1., None), goal_xy=np.zeros(2))
        self.steps, self.cap, self.pn, self.scene = 0, entry.CAP, 0, "fixture"
        self.term = self.trunc = False
        self.previous = np.zeros(2, np.float32)
        self.q, self.goal, self.obs = None, self.env.goal_xy, None
        self.rows, self.hist, self.hb, self.ha, self.proposal, self.owner, self.digests = ([] for _ in range(7))
        self.w = SimpleNamespace(get=lambda _: self.history())
        self.native = SimpleNamespace(step_checked=self.step_clock)
        self.physics, self.guard = lambda: self.charged.append(self.steps), lambda **_: None
        self.emitted, self.charged, self.clock_calls = [], [], []
        self.saves = {}

    def history(self):
        return tuple(self.source["episode"][name][self.steps//HOLD] for name in crossover.HISTORY)

    def make_packet(self, steps, previous, count):
        packet = self.source["trace"]["packets"][steps//HOLD].copy()
        packet[117:119] = previous
        packet[119] = np.float32(count/HOLD)
        return packet

    def packet(self):
        if self.steps < FORK:
            return self.source["trace"]["packets"][self.steps//HOLD]
        packet = self.make_packet(self.steps, self.previous, self.pn)
        if (self.steps, self.defect) == (FORK, "packet_900"):
            packet = flipped(packet)
        if self.steps == RESUME and self.defect == "packet_previous_1000":
            packet[117:119] = self.source["trace"]["actions"][DECISION]
        if self.steps == RESUME and self.defect == "packet_body_1000":
            packet = flipped(packet)
        return packet

    def integration(self, _env):
        if self.steps == FORK-HOLD:
            return self.source["fork"]["integration"]
        if self.steps == FORK:
            if self.defect == "integration_900":
                return flipped(self.context["snapshot"]["integration"])
            return self.context["snapshot"]["integration"]
        value = self.context["snapshot"]["integration"].copy()
        value[0] = self.env.data.time
        if self.steps == RESUME and self.defect == "integration_1000":
            value[0] += .002
        return value

    def done(self):
        return self.term or self.trunc

    def step_clock(self, env, _action):
        step = self.steps + 1
        self.clock_calls.append(step)
        env.step_count = step
        env.data.time = step*.002
        return None, 0., step == self.end, False, {"collision": step == self.end}

    def emit(self, packet, action):
        k = self.steps//HOLD
        self.emitted.append((k, packet.copy(), action.copy()))
        if k < DECISION:
            trace = self.source["trace"]
            assert core.same(packet, trace["packets"][k]) and core.same(action, trace["actions"][k])
            self.rows.append(None)
            self.previous, self.pn = action.copy(), HOLD
            self.steps += HOLD
            self.env.step_count = self.steps
            self.env.data.time = (self.source["fork"]["clock_s"].item() if self.steps == FORK-HOLD
                                  else self.context["snapshot"]["clock_s"].item() if self.steps == FORK
                                  else self.steps*.002)
            self.digests.append(trace["digests"][k].copy())
            return
        from t665_native import Base

        step = Base.F.FieldSession.step
        fake = SimpleNamespace(
            H=SimpleNamespace(rebuild=lambda *args: packet),
            T=SimpleNamespace(L=SimpleNamespace(packet=lambda _env, _obs, n, _cap, a, hold:
                                                self.make_packet(n, a, hold))),
            R=SimpleNamespace(GAMMA=.99, integration=self.integration),
            C=SimpleNamespace(model_hash=lambda _: self.scene))
        with patch.dict(step.__globals__, {"K": fake}):
            step(self, forced=action)
        if k == DECISION:
            if self.defect == "actual_previous_1000":
                self.previous = self.source["trace"]["actions"][k].copy()
            elif self.defect == "hold_count_1000":
                self.pn -= 1
            elif self.defect == "step_count_1000":
                self.env.step_count -= 1
            elif self.defect == "clock_1000":
                self.env.data.time -= .002

    def save(self, name, state):
        self.saves[name] = state

    def trace(self):
        return dict(packets=np.stack([packet for _, packet, _ in self.emitted]),
                    actions=np.stack([action for _, _, action in self.emitted]),
                    starts=np.asarray([k*HOLD for k, _, _ in self.emitted], dtype=np.int64),
                    digests=np.stack(self.digests))


NEGATIVE = {
    "integration_900": ("step_900_integration_digest", 0),
    "snapshot_900": ("step_900_full_integration", 0),
    "packet_900": ("first_packet", 0),
    "hidden_before_900": ("hidden_before_packet_9", 0),
    "hidden_after_900": ("hidden_after_packet_9", 0),
    "proposal_900": ("first_command", 0),
    "replacement_900": ("step_900_replacement", 0),
    "step_count_1000": ("step_1000_count_or_clock", 1),
    "clock_1000": ("step_1000_count_or_clock", 1),
    "hold_count_1000": ("step_1000_hold_count", 1),
    "actual_previous_1000": ("step_1000_actual_previous", 1),
    "packet_previous_1000": ("step_1000_packet_previous", 1),
    "packet_body_1000": ("step_1000_completed_hold", 1),
    "integration_1000": ("step_1000_integration", 1),
    "hidden_1000": ("step_1000_hidden", 1),
    "proposal_1000": ("step_1000_proposal", 1),
}


def run_case(context, actor, torch, case, guard):
    effective = context.copy()
    if case == "replacement_900":
        effective["replacement"] = context["replacement"].copy()
        effective["replacement"][1:] = flipped(effective["replacement"][1:])
    elif case == "snapshot_900":
        effective["snapshot"] = dict(context["snapshot"], integration=flipped(context["snapshot"]["integration"]))
    session = Fixture(context, case)
    original_replay, original_advance = crossover.replay_prefix, replay.step_actor
    original_resume = entry.dispatch_resume

    def replay_prefix(*args):
        hidden = original_replay(*args)
        return torch.from_numpy(flipped(hidden.numpy())) if case == "hidden_before_900" else hidden

    def advance(model, tensor, packet, hidden):
        action, updated = original_advance(model, tensor, packet, hidden)
        if session.steps == FORK:
            if case == "hidden_after_900":
                updated = torch.from_numpy(flipped(updated.numpy()))
            elif case == "proposal_900":
                action = flipped(action)
        elif session.steps == RESUME and case == "proposal_1000":
            action[1] = np.nan
        return action, updated

    def resume(session, context, hidden, *args):
        if case == "hidden_1000":
            hidden = torch.from_numpy(flipped(hidden.numpy()))
        return original_resume(session, context, hidden, *args)

    with patch.object(crossover, "replay_prefix", replay_prefix), patch.object(replay, "step_actor", advance), patch.object(
            entry, "dispatch_resume", resume):
        try:
            entry.run_holds(session, effective, actor, torch, session.integration, session.emit, session.save, guard)
        except entry.ContractViolation as exc:
            reason, interventions = NEGATIVE[case]
            assert str(exc) == reason, (case, str(exc), reason)
            assert len(session.emitted) == DECISION+interventions and "resume.npz" not in session.saves
            assert session.charged == session.clock_calls == list(range(FORK+1, FORK+1+interventions*HOLD))
            return dict(case=case, stopped_at=reason, replacements=interventions, autonomous_dispatches=0)
    assert case in ("complete_handback", "early_terminal"), case
    boundary, resumed = session.saves["fork.npz"], session.saves.get("resume.npz")
    trace = session.trace()
    assert session.steps == session.end and session.charged == session.clock_calls == list(range(FORK+1, session.end+1))
    expected = context["expected"]
    assert entry.digest(trace["actions"][DECISION]) == expected["replacement_command_sha256"]
    if case == "early_terminal":
        assert resumed is None and len(trace["actions"]) == DECISION+1 and session.pn == 37
    else:
        assert resumed is not None and len(trace["actions"]) == DECISION+2 and session.pn == 7
        assert entry.digest(resumed["packet"]) == expected["simulated_packet_sha256"]
        assert entry.digest(resumed["hidden"]) == expected["simulated_decision_10_hidden_sha256"]
        assert core.same(resumed["autonomous_command"], np.asarray(expected["simulated_decision_10_drive_steer"], np.float32))
    cold.audit_commands(trace, context, actor, torch, boundary, resumed, guard)
    totals = cold.check_account(dict(physics=session.steps, completed_holds=len(session.rows)),
                                trace, boundary, resumed, session.steps)
    assert totals == (dict(replay=900, intervention=37, autonomous=0) if case == "early_terminal"
                      else dict(replay=900, intervention=100, autonomous=7))
    if resumed is not None:
        for field, reason in (("replaced_command", "trace_intervention"), ("autonomous", "trace_resume"),
                              ("cold_hidden", "cold_1000_state_and_proposal"), ("cold_autonomous", "autonomous_actor:11")):
            altered = dict(trace, actions=trace["actions"].copy(), packets=trace["packets"].copy())
            proof = dict(resumed)
            if field == "replaced_command":
                altered["actions"][DECISION] = context["source"]["trace"]["actions"][DECISION]
                altered["packets"][DECISION+1, 117:119] = altered["actions"][DECISION]
            elif field == "autonomous":
                altered["actions"][DECISION+1, 1:] = flipped(altered["actions"][DECISION+1, 1:])
            elif field == "cold_hidden":
                proof["hidden_before"] = flipped(proof["hidden_before"])
            else:
                altered["starts"] = np.r_[trace["starts"], 1100]
                altered["actions"] = np.vstack((trace["actions"], np.asarray([1., .5], dtype=np.float32)))
                extra = trace["packets"][-1].copy()
                extra[117:119] = trace["actions"][-1]
                altered["packets"] = np.vstack((trace["packets"], extra))
            try:
                cold.audit_commands(altered, context, actor, torch, boundary, proof, guard)
            except entry.ContractViolation as exc:
                assert str(exc) == reason, (field, str(exc))
            else:
                raise AssertionError(f"cold audit admitted {field}")
    return dict(case=case, replacements=1, autonomous_dispatches=int(resumed is not None), simulated_ledger=totals,
                independent_command_recalculation=True, cold_negative_checks=4 if resumed is not None else 0)


def verify():
    assert __debug__ and os.sched_getaffinity(0) == {14}
    cycle.quiet()
    assert not entry.RUN.exists() and not entry.REGISTRATION.exists() and not entry.LAUNCH_AUTHORIZATION.exists()
    assert not entry.PREP.exists()
    for doc in (registered.PARENT, registered.DOC):
        assert cycle.verified_close(doc, backup=False)["main_and_cold_byte_identical"]
    resources = entry.RESOURCES
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().removeprefix("0::").lstrip("/")
    assert int((group/"memory.max").read_text()) == resources["memory_max_bytes"]
    assert int((group/"memory.swap.max").read_text()) == resources["swap_max_bytes"]
    used = int(subprocess.check_output(["du", "-sb", str(core.supervisor.RUNS)]).split()[0])
    free = shutil.disk_usage(cycle.ROOT).free
    assert used + resources["run_bytes_max"] + resources["disk_reserve_bytes"] < resources["global_guard_bytes"]
    assert free >= resources["min_free_bytes"]
    isolated = core.supervisor.wait_for_clear_cores(time.time() + resources["admission_limit_s"])
    guard = core.supervisor.check_resources
    inherited_auth, inherited_lock, _ = crossover.locked_inputs()
    root, contexts, backbone = entry.fixed_inputs()
    _, logic, _, factory = registered.modules()
    replay.install_offline_guard(logic)
    crossover.native.setup = core.forbid
    crossover.recovery.open_session = core.forbid
    torch = logic.L.torch
    torch.optim.Optimizer.__init__ = core.forbid
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    runtime = factory.install(logic)
    assert runtime["factory_code_unchanged"] and not runtime["sealed_data_read"]
    results = []
    for context in contexts:
        actor = crossover.actor_for(logic, context["source"], context["expected"]["policy_sha256"], backbone)
        cases = [run_case(context, actor, torch, case, guard) for case in
                 ("complete_handback", "early_terminal", *NEGATIVE)]
        results.append(dict(arm=context["arm"]["arm"], cases=cases))
    replay.check_final_hold()
    assert 2 * (FORK + HOLD + entry.CAP-RESUME) == 69_394 and (entry.CAP-RESUME) % HOLD == 97
    guard()

    pins = dict(inherited_auth["inputs_sha256"])
    for name, sha in inherited_lock["native_inputs_sha256"].items():
        assert pins.setdefault(name, sha) == sha
    inherited_count = len(pins)
    paths = [entry.ENTRY, Path(cold.__file__).resolve(), Path(__file__).resolve(), entry.DRAFT, entry.OFFLINE,
             crossover.INPUT_LOCK, crossover.VERIFICATION, registered.REGISTRATION]
    for doc in (registered.PARENT, registered.DOC):
        paths.extend(doc/name for name in ("EXECUTION.json", "RESTORE_INDEX.json", "BACKUP_READBACK_RECEIPT.json"))
    for row in contexts:
        paths.extend(cycle.ROOT/row["expected"][name] for name in ("state_source", "steer_source"))
    for name, sha in runtime["runtime_hashes"].items():
        assert pins.setdefault(name, sha) == sha
    for module in tuple(sys.modules.values()):
        path = Path(str(getattr(module, "__file__", ""))).resolve()
        if path.is_relative_to(cycle.ROOT) and path.suffix == ".py" and path.is_file():
            paths.append(path)
    for path in paths:
        name = registered.rel(path)
        assert not any(word in name for word in cycle.FORBIDDEN)
        sha = cycle.file_sha(path)
        assert pins.setdefault(name, sha) == sha, name
    entry.verify_pins(pins)
    cycle.quiet()
    assert not entry.RUN.exists() and not entry.REGISTRATION.exists() and not entry.LAUNCH_AUTHORIZATION.exists()
    try:
        entry.launch_contract()
    except entry.ContractViolation as exc:
        assert str(exc) == "first_steer_not_registered"
    else:
        raise AssertionError("Unregistered entry was admitted")
    with patch.object(entry, "REGISTRATION", entry.DRAFT):
        try:
            entry.launch_contract()
        except entry.ContractViolation as exc:
            assert str(exc) == "first_steer_launch_not_authorized"
        else:
            raise AssertionError("Entry was admitted without separate launch authorization")
    entry.PREP.mkdir()
    cycle.write(entry.INPUT_LOCK, dict(state="FIRST_STEER_NATIVE_INPUTS_LOCKED",
        inherited_pin_count=inherited_count, runtime_versions=crossover.runtime_versions(),
        inputs_sha256=dict(sorted(pins.items()))))
    cycle.write(entry.VERIFICATION, dict(state="FIRST_STEER_NATIVE_ENTRY_ZERO_PHYSICS_PASS",
        input_lock_sha256=cycle.file_sha(entry.INPUT_LOCK), pinned_paths=len(pins),
        root_id=root["id"], budget=entry.BUDGET, native_initializations=0, native_physics_steps=0,
        optimizer_updates=0, final_97_hold_mock_pass=True, launch_blocked_without_registration=True,
        launch_blocked_without_separate_authorization=True,
        resume_observation_fixture="archived 117 fields; actual mock previous command and hold count",
        resources=dict(cpu=14, threads=torch.get_num_threads(), memory_bytes=resources["memory_max_bytes"],
                       swap_bytes=resources["swap_max_bytes"], smt_isolation_seconds=isolated,
                       before_runs_bytes=used, filesystem_free_bytes=free), arms=results))
    print(json.dumps(dict(state="PASS", pinned_paths=len(pins), blocked_dispatch_cases=2*len(NEGATIVE),
                          early_terminal_cases=2, handback_cases=2)))


if __name__ == "__main__":
    assert len(sys.argv) == 1
    verify()
