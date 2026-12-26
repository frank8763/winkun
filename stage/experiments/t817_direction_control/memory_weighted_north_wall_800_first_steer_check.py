"""Verify both north-wall dispatch gates with archived state and an intercepted stepper."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_north_wall_800_first_steer as entry
import memory_weighted_north_wall_800_first_steer_audit as cold
import memory_weighted_south_inner_900_first_steer_check as fixture


core, cycle, north = entry.core, entry.cycle, entry.north
D, FORK, RESUME, HOLD = entry.DECISION, entry.FORK, entry.RESUME, entry.HOLD
BASE_NEGATIVES = {
    "fork_integral": ("fork_800_integral", 0),
    "fork_packet": ("fork_800_packet_or_previous", 0),
    "fork_history": ("fork_800_history", 0),
    "fork_policy": ("fork_800_policy", 0),
    "fork_hidden": ("fork_800_policy", 0),
    "fork_command": ("fork_800_execution_command", 0),
    "resume_clock": ("resume_900_clock", 1),
    "resume_count": ("resume_900_count", 1),
    "resume_previous": ("resume_900_actual_previous", 1),
    "resume_packet": ("resume_900_packet", 1),
    "resume_hold": ("resume_900_completed_hold", 1),
    "resume_hidden": ("resume_900_hidden", 1),
    "resume_integral": ("resume_900_integral", 1),
    "resume_proposal": ("resume_900_proposal", 1),
}


class NorthFixture(fixture.Fixture):
    def __init__(self, context, case):
        shim = {"fork": {"clock_s": np.asarray(1.4)}} | context["source"]
        super().__init__(dict(context, source=shim), case)

    def history(self):
        histories = super().history()
        if self.steps == FORK and self.defect == "fork_history":
            return (fixture.flipped(histories[0]), *histories[1:])
        return histories

    def packet(self):
        packet = super().packet()
        if self.steps == FORK and self.defect == "fork_packet":
            return fixture.flipped(packet)
        if self.steps == RESUME and self.defect == "resume_packet":
            packet[118] = np.float32(.5)
        return packet

    def integration(self, env):
        if self.steps == FORK:
            value = self.context["snapshot"]["integration"]
            return fixture.flipped(value) if self.defect == "fork_integral" else value
        value = super().integration(env)
        if self.steps == RESUME and self.defect == "resume_integral":
            value[0] += .002
        return value

    def emit(self, packet, action):
        decision = self.steps//HOLD
        super().emit(packet, action)
        if decision == D and self.steps == RESUME:
            # No real 900-step integration is available in a dry run. Use the
            # archived nominal hold receipt to exercise the exact equality gate.
            if self.context["arm"] == 1:
                self.digests[-1] = self.source["trace"]["digests"][D].copy()
            if self.defect == "nominal_digest":
                self.digests[-1] = fixture.flipped(self.digests[-1])
            elif self.defect == "resume_clock":
                self.env.data.time -= .002
            elif self.defect == "resume_count":
                self.pn -= 1
            elif self.defect == "resume_previous":
                self.previous = fixture.flipped(self.previous)
            elif self.defect == "resume_hold":
                row = list(self.rows[-1])
                row[3] = fixture.flipped(row[3])
                self.rows[-1] = tuple(row)


def check_case(context, actor, torch, case, negative, guard):
    actual = context
    if case == "fork_command":
        command = context["command"].copy()
        command[1:] = fixture.flipped(command[1:])
        actual = dict(context, command=command)
    session = NorthFixture(context, case)
    advance = entry.replay.step_actor
    carry = entry.check_carry

    def injected_advance(actor, torch, packet, hidden):
        action, updated = advance(actor, torch, packet, hidden)
        if session.steps == FORK:
            if case == "fork_policy":
                action[1:] = fixture.flipped(action[1:])
            elif case == "fork_hidden":
                updated = torch.from_numpy(fixture.flipped(updated.numpy()))
        if session.steps == RESUME and case == "resume_proposal":
            action[1] = np.nan
        return action, updated

    def injected_carry(session, source, snapshot, command, hidden, packet):
        if case == "resume_hidden":
            hidden = torch.from_numpy(fixture.flipped(hidden.numpy()))
        return carry(session, source, snapshot, command, hidden, packet)

    with patch.object(entry.replay, "step_actor", injected_advance), patch.object(entry, "check_carry", injected_carry):
        try:
            entry.run_holds(session, actual, actor, torch, session.integration, session.emit, session.save, guard)
        except entry.ContractViolation as exc:
            reason, count = negative[case]
            assert str(exc) == reason, (case,str(exc),reason)
            assert len(session.emitted) == D+count and "resume.npz" not in session.saves
            assert session.charged == session.clock_calls == list(range(FORK+1,FORK+1+count*HOLD))
            return dict(case=case, gate=reason, first_commands=count, autonomous_commands=0)
    assert case in ("handback","early_terminal"), case
    assert session.steps == session.end and session.charged == session.clock_calls == list(range(FORK+1,session.end+1))
    fork, resume = session.saves["fork.npz"], session.saves.get("resume.npz")
    trace = session.trace()
    cold.audit_commands(trace, context, actor, torch, fork, resume, guard)
    ledger = cold.check_account(dict(physics=session.steps,completed_holds=len(session.rows)),trace,fork,resume)
    if resume is None:
        assert case == "early_terminal" and len(session.emitted)==D+1 and session.pn==37
        assert ledger == dict(replay=800,intervention=37,autonomous=0)
    else:
        assert case == "handback" and len(session.emitted)==D+2 and session.pn==7
        assert ledger == dict(replay=800,intervention=100,autonomous=7)
        bad = dict(resume, hidden_before=fixture.flipped(resume["hidden_before"]))
        try:
            cold.audit_commands(trace, context, actor, torch, fork, bad, guard)
        except entry.ContractViolation as exc:
            assert str(exc) == "audit_resume_policy"
        else:
            raise AssertionError("cold audit accepted a corrupted recurrent state")
    return dict(case=case, simulated_step_account=ledger, cold_command_recalculation=True,
                autonomous_commands=int(resume is not None))


def verify():
    assert __debug__ and os.sched_getaffinity(0) == {14}
    cycle.quiet()
    assert not any(path.exists() for path in (entry.PREP, entry.DOC, entry.RUN))
    resources = entry.RESOURCES
    group = Path("/sys/fs/cgroup")/Path("/proc/self/cgroup").read_text().strip().removeprefix("0::").lstrip("/")
    assert int((group/"memory.max").read_text())==resources["memory_max_bytes"]
    assert int((group/"memory.swap.max").read_text())==resources["swap_max_bytes"]
    used = int(subprocess.check_output(["du","-sb",str(core.supervisor.RUNS)]).split()[0])
    free = shutil.disk_usage(cycle.ROOT).free
    assert used+resources["run_bytes_max"]+resources["disk_reserve_bytes"] < resources["global_guard_bytes"]
    assert free > resources["min_free_bytes"]
    isolated = core.supervisor.wait_for_clear_cores(time.time()+resources["admission_limit_s"])
    guard = core.supervisor.check_resources
    root, source, snapshot, commands, parent = entry.pinned_sources()
    _, logic, _, factory = entry.crossover.registered.modules()
    entry.replay.install_offline_guard(logic)
    north.setup = north.open_root = core.forbid
    torch = logic.L.torch
    torch.optim.Optimizer.__init__ = core.forbid
    assert torch.get_num_threads()==1 and not torch.cuda.is_initialized()
    runtime = factory.install(logic)
    assert runtime["factory_code_unchanged"] and not runtime["sealed_data_read"]
    _, actor, _ = core.load_models(logic, parent)
    results = []
    with patch.multiple(fixture, DECISION=D,FORK=FORK,RESUME=RESUME,HOLD=HOLD):
        for arm, command in enumerate(commands,1):
            context = dict(source=source,snapshot=snapshot,command=command,arm=arm,command_sha256=entry.shared.digest(command))
            negative = BASE_NEGATIVES | ({"nominal_digest":("resume_900_nominal_archive",1)} if arm==1 else {})
            cases = [check_case(context,actor,torch,case,negative,guard) for case in ("handback","early_terminal",*negative)]
            results.append(dict(arm=arm,cases=cases))
    entry.replay.check_final_hold()
    assert 2*entry.CAP==69_394 and (entry.CAP-RESUME)%HOLD==97
    guard()

    old_lock = cycle.read(entry.shared.INPUT_LOCK)["inputs_sha256"]
    pins = {name:sha for name,sha in old_lock.items() if name.startswith(("stage/experiments/","stage/runtime/"))}
    for name, dig in parent["inputs_sha256"].items():
        assert pins.setdefault(name,dig)==dig
    for name, dig in runtime["runtime_hashes"].items():
        assert pins.setdefault(name,dig)==dig
    paths = {entry.DRAFT,entry.ENTRY,Path(__file__).resolve(),Path(cold.__file__).resolve(),
             north.END_DOC/"AUTHORIZATION.json"}
    for doc, artifacts in entry.EVIDENCE.items():
        if doc == entry.pair.north.DOC:
            # The original endpoint block predates the newer close schema.
            executed = cycle.read(doc/"EXECUTION.json")
            assert executed["state"] == "INDEPENDENT_AUDIT_PASS"
            assert cycle.service.startticks(executed["supervisor_pid"]) is None
            for row in executed["roles"].values():
                assert row["exited"] and row["returncode"] == 0
                assert cycle.service.startticks(row["pid"]) != row["startticks"]
            results_paths = [entry.pair.north.RUN/f"{role}_result.json" for role in ("main","audit")]
            scientific = [{k:v for k,v in cycle.read(path).items()
                           if k not in ("elapsed_seconds","isolation_sampled_seconds")} for path in results_paths]
            assert scientific[0] == scientific[1]
            artifacts = [*artifacts,*results_paths,doc/"EXECUTION.json"]
        else:
            assert cycle.verified_close(doc,backup=False)["main_and_cold_byte_identical"]
        paths.update(artifacts)
        paths.update(cycle.verified_index(doc,artifacts))
        paths.add(doc/"EXECUTION.json")
    for name in cold.geometry.RECORDS:
        files = [cycle.RUN/name/f"{role}_result.json" for role in ("main","audit")]
        paths.update(files)
        paths.update(cycle.verified_index(cycle.DOC/name,files))
    for mod in tuple(sys.modules.values()):
        path = Path(str(getattr(mod,"__file__",""))).resolve()
        if path.is_relative_to(cycle.ROOT) and path.suffix==".py" and path.is_file():
            paths.add(path)
    for p in paths:
        name = entry.pair.relative(p)
        assert not any(word in name for word in cycle.FORBIDDEN)
        dig = cycle.file_sha(p)
        assert pins.setdefault(name,dig)==dig
    entry.shared.verify_pins(pins)
    cycle.quiet()
    assert not any(path.exists() for path in (entry.PREP, entry.DOC, entry.RUN))
    entry.PREP.mkdir()
    cycle.write(entry.LOCK,dict(state="NORTH_FIRST_STEER_INPUTS_LOCKED",
                                runtime_versions=entry.crossover.runtime_versions(),inputs_sha256=dict(sorted(pins.items()))))
    cycle.write(entry.VERIFICATION,dict(state="NORTH_FIRST_STEER_ZERO_PHYSICS_PASS",root_id=root["id"],
        budget=entry.BUDGET, input_lock_sha256=cycle.file_sha(entry.LOCK),pinned_paths=len(pins),
        native_initializations=0,native_physics_steps=0,optimizer_updates=0,final_97_hold_mock_pass=True,
        resume_fixture="archived 117 observation fields; intercepted stepper and original nominal hold digest",
        smt_isolation_seconds=isolated,arms=results))
    entry.locked_contract()
    print(f"ZERO_PHYSICS_PASS with {len(pins)} pins, two handbacks, two early stops and 29 blocked dispatch cases")


if __name__ == "__main__":
    verify()
