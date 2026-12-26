"""Seal the archival and simulated eight-hold evidence with physics disabled."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_12100_eight_hold as entry
import memory_weighted_east_extension_12100_eight_hold_audit as cold
import memory_weighted_south_inner_900_first_steer_check as fixture

core, cycle = entry.core, entry.cycle
D, H, F, FIRST, R = entry.DECISION, entry.HOLD, entry.FORK, entry.FIRST_END, entry.RESUME_DECISION
flip = fixture.flipped
FAULTS = {
    "fork_state": ("fork_archive_state", 0),
    "fork_integral": ("completed_hold_integral_digest", 0),
    "fork_packet": ("completed_hold_packet", 0),
    "fork_proposal": ("proposal_exact", 0),
    "fork_hidden": ("hidden_exact", 0),
    "first_terminal": ("first_hold_early_terminal", 1),
    "first_qpos": ("first_hold_physics_exact", 1),
    "first_state": ("first_hold_archive_state", 1),
    "first_proposal": ("proposal_exact", 1),
    "first_hidden": ("hidden_exact", 1),
    "middle_count": ("completed_hold_count", 4),
    "middle_packet": ("completed_hold_actual_command", 4),
    "middle_integral": ("completed_hold_integral_digest", 4),
    "middle_carry": ("carried_hidden_exact", 4),
    "handback_count": ("completed_hold_count", 8),
    "handback_previous": ("completed_hold_actual_command", 8),
    "handback_packet": ("completed_hold_packet", 8),
    "handback_integral": ("completed_hold_integral_digest", 8),
    "handback_carry": ("carried_hidden_exact", 8),
    "handback_proposal": ("proposal_exact", 8),
    "handback_hidden": ("hidden_exact", 8),
}


class Simulated(fixture.Fixture):
    """Recorded prefix and first hold, then the original hold loop on a fake clock."""

    def __init__(self, context, case):
        super().__init__(context, case)
        self.env.data.qpos = self.source["episode"]["initial_native_integration"][1:21].copy()
        self.env._collision = lambda: bool(self.info.get("collision"))
        self.info = {}
        self.end = F+4*H+37 if case == "middle_terminal" else entry.RESUME+7

    def history(self):
        archive = self.source["first_episode"] if self.steps <= FIRST else self.source["episode"]
        return tuple(archive[key][self.steps//H] for key in entry.HISTORY)

    def integration(self, _env):
        key = {F: "positive_fork", FIRST: "positive_resume"}.get(self.steps)
        if key:
            return self.source[key]["integration"].copy()
        result = self.source["positive_resume"]["integration"].copy()
        result[0] = self.env.data.time
        result[1:21] = self.env.data.qpos
        return result

    def packet(self):
        if self.steps == FIRST:
            return self.source["positive_resume"]["packet"].copy()
        return super().packet()

    def step_clock(self, env, _action):
        result = super().step_clock(env, _action)
        env.data.qpos[1] += .0001
        return result

    def emit(self, packet, command):
        index = self.steps//H
        if index > D:
            return super().emit(packet, command)
        trace, episode = self.source["trace"], self.source["first_episode"]
        self.emitted.append((index, packet.copy(), command.copy()))
        if index < D:
            assert core.same(command, trace["actions"][index])
            assert core.same(packet, trace["packets"][index])
        else:
            assert core.same(command, self.source["positive_fork"]["executed_command"])
            for i, qpos in enumerate(self.source["first_qpos"]):
                self.steps = self.env.step_count = F+i+1
                self.env.data.qpos = qpos.copy()
                if self.defect == "first_qpos" and i == 60:
                    self.env.data.qpos = flip(self.env.data.qpos)
                self.term = self.defect == "first_terminal" and i == 36
                self.info = {"collision": self.term}
                self.clock_calls.append(self.steps)
                self.physics()
                if self.term:
                    self.pn, self.previous = i+1, command.copy()
                    return

        self.steps = self.env.step_count = (index+1)*H
        self.env.data.time = self.steps*.002
        key = {F:"positive_fork", FIRST:"positive_resume"}.get(self.steps)
        if key:
            self.env.data.time = self.source[key]["clock_s"].item()
            self.env.data.qpos = self.source[key]["integration"][1:21].copy()
        self.previous, self.pn = command.copy(), H
        data_row = tuple(episode[name][index] for name in
                         ("states","actions","native_counts","next_states","poses","next_poses","end_flags","rewards"))
        self.rows.append((*data_row[:2], int(data_row[2]), *data_row[3:6],
                          data_row[6].astype(bool).tolist(), float(data_row[7])))
        self.hist.append(tuple(episode[k][index] for k in entry.HISTORY))
        self.digests.append(trace["digests"][index].copy() if index < D
                            else np.frombuffer(bytes.fromhex(entry.FIRST_DIGEST), dtype=np.uint8).copy())


def seal_archive(actor, torch, source, guard):
    entry.replay.start_actor(actor)
    hidden = independent = None
    with torch.inference_mode():
        for i in range(D+2):
            guard()
            before = hidden
            packet = source["trace"]["packets"][i] if i <= D else source["positive_resume"]["packet"]
            proposed, hidden = entry.replay.step_actor(actor, torch, packet, hidden)
            direct, independent = entry.short.direct_proposal(actor, torch, packet, independent)
            expected = (source["trace"]["actions"][i] if i <= D
                        else source["positive_resume"]["autonomous_command"])
            assert core.same(proposed, expected) and core.same(direct, proposed)
            assert core.same(hidden.numpy(), independent.numpy())
            if i in (D, D+1):
                boundary = source["positive_fork"] if i == D else source["positive_resume"]
                assert core.same(boundary["hidden_before"], before.numpy()) and core.same(boundary["hidden"], hidden.numpy())
    return dict(prior_decisions=D, original_fork_command_sha256=entry.digest(source["positive_fork"]["original_command"]),
                first_executed_command_sha256=entry.FIRST_COMMAND_SHA, first_qpos_sha256=entry.QPOS_DIGEST,
                first_completed_hold_sha256=entry.FIRST_DIGEST,
                second_original_proposal_sha256=entry.digest(proposed), second_hidden_sha256=entry.digest(hidden.numpy()))


def run_case(context, actor, torch, case, guard):
    session = Simulated(context, case)
    raw_advance = entry.replay.step_actor
    raw_direct = entry.short.direct_proposal
    raw_capture, raw_adjust = entry.crossover.capture_boundary, entry.adjusted
    calls = []

    def proposal_for(proposal, packet):
        if case == "saturation" and packet[:117].tobytes() == clip_packet[:117].tobytes():
            return np.asarray([.37, .99], dtype=np.float32)
        return proposal

    clip_packet = context["source"]["trace"]["packets"][D+2]
    assert all(clip_packet[:117].tobytes() != p[:117].tobytes() for p in
               (context["source"]["positive_fork"]["packet"], context["source"]["positive_resume"]["packet"]))

    def advance(model, tensor, packet, hidden):
        calls.append(session.steps)
        proposal, updated = raw_advance(model, tensor, packet, hidden)
        if (session.steps, case) in ((F,"fork_proposal"), (FIRST,"first_proposal"), (entry.RESUME,"handback_proposal")):
            proposal = flip(proposal)
        if (session.steps, case) in ((F,"fork_hidden"), (FIRST,"first_hidden"), (entry.RESUME,"handback_hidden")):
            updated = tensor.from_numpy(flip(updated.numpy()))
        return proposal_for(proposal, packet), updated

    def direct(model, tensor, packet, hidden):
        proposal, updated = raw_direct(model, tensor, packet, hidden)
        return proposal_for(proposal, packet), updated

    def capture(*args):
        state = raw_capture(*args)
        step = session.steps
        if (step, case) in ((F, "fork_state"), (FIRST, "first_state"), (F+4*H, "middle_carry"),
                            (entry.RESUME, "handback_carry")):
            state["hidden_before"] = flip(state["hidden_before"])
        if (step, case) in ((F, "fork_integral"), (F+4*H, "middle_integral"),
                            (entry.RESUME, "handback_integral")):
            state["integration"][1:] = flip(state["integration"][1:])
        if (step, case) in ((F, "fork_packet"), (entry.RESUME, "handback_packet")):
            state["packet"] = flip(state["packet"])
        if (step, case) == (F+4*H, "middle_packet"):
            state["packet"][117:119] = flip(state["packet"][117:119])
        if (step, case) == (entry.RESUME, "handback_previous"):
            state["previous"] = flip(state["previous"])
        if (step, case) in ((F+4*H, "middle_count"), (entry.RESUME, "handback_count")):
            session.pn -= 1
        return state

    def adjust(proposal):
        action = raw_adjust(proposal)
        if case == f"correction_{session.steps // H}":
            action[1:] = flip(action[1:])
        return action

    with patch.object(entry.replay, "step_actor", advance), patch.object(entry.short, "direct_proposal", direct), patch.object(
            entry.crossover, "capture_boundary", capture), patch.object(entry, "adjusted", adjust):
        try:
            entry.run_holds(session, context, actor, torch, session.integration, session.emit, session.save, guard)
        except entry.ContractViolation as exc:
            if case.startswith("correction_"):
                count = int(case.split("_")[1])-D
                reason = "first_command_exact" if count == 0 else "steering_correction_exact"
            else:
                reason, count = FAULTS[case]
            assert str(exc) == reason and len(session.emitted) == D+count, (case,str(exc),len(session.emitted))
            assert "resume.npz" not in session.saves
            steps = 37 if case == "first_terminal" else count*H
            assert session.charged == session.clock_calls == list(range(F+1,F+steps+1))
            return dict(case=case, stop=reason, simulated_biased_dispatches=count, autonomous_dispatches=0)

        assert case in ("handback","middle_terminal","saturation"), case
        trace = session.trace()
        names = {D:"fork.npz",R:"resume.npz"} | {i:f"hold_{i}.npz" for i in range(D+1,R)}
        boundaries = {i:session.saves[name] for i,name in names.items() if name in session.saves}
        first = session.saves["first_hold.npz"]
        cold.audit_commands(trace,context,actor,torch,boundaries,first,guard)
        ledger = cold.audit_ledger(dict(physics=session.steps,completed_holds=len(session.rows)),trace,
                                   boundaries[D],boundaries.get(R),len(session.charged)+F)
        assert session.steps==session.end and session.charged==session.clock_calls==list(range(F+1,session.end+1))
        assert all(calls.count(i*H)==1 for i in boundaries)
        if R in boundaries:
            resume = boundaries[R]
            assert core.same(resume["original_command"],trace["actions"][R])
            for key in ("executed_command","autonomous_command","hidden_before","hidden","previous","previous_digest"):
                altered = dict(resume, **{key:flip(resume[key])})
                try:
                    cold.audit_commands(trace,context,actor,torch,boundaries | {R:altered},first,guard)
                except entry.ContractViolation:
                    pass
                else:
                    raise AssertionError(f"Cold audit accepted changed {key}")
        if case == "saturation":
            clipped = boundaries[D+2]
            assert core.same(clipped["original_command"],np.asarray([.37,.99],np.float32))
            assert core.same(clipped["executed_command"],np.asarray([.37,1.],np.float32))
        return dict(case=case, simulated_step_ledger=ledger, autonomous_dispatches=int(R in boundaries),
                    simulated_biased_dispatches=min(entry.HOLDS,len(session.emitted)-D),
                    cold_dispatched_bytes_verified=True)


def check_role(role, deadline):
    cpu=entry.RESOURCES["role_cpus"][role]
    assert os.sched_getaffinity(0)=={cpu}
    root, source, parent, paths=entry.source_inputs()
    _, logic, _, factory=entry.crossover.registered.modules()
    os.sched_setaffinity(0,{cpu})
    entry.replay.install_offline_guard(logic)
    entry.east.open_training_session = core.setup_native = core.open_session = core.forbid
    torch=logic.L.torch
    torch.optim.Optimizer.__init__=core.forbid
    assert torch.get_num_threads()==1 and not torch.cuda.is_initialized()
    runtime=factory.install(logic)
    assert runtime["factory_code_unchanged"] and not runtime["sealed_data_read"]
    with patch.object(cold.geometry,"geometry",entry.short_recovery.restored_cylinder_masks):
        cold.geometry.zero_geometry_contract(root, source)
    guard=cycle.runner.front.make_guard(deadline,audit=True)
    _, actor, _=core.load_models(logic,parent)
    evidence=seal_archive(actor,torch,source,guard)
    context=dict(source=source)
    with patch.multiple(fixture,DECISION=D,HOLD=H,FORK=F,RESUME=entry.RESUME):
        cases=[run_case(context, actor, torch, case, guard) for case in
               ("handback","middle_terminal","saturation",*FAULTS,*(f"correction_{i}" for i in range(D,R)))]
    entry.replay.check_final_hold()
    assert entry.BUDGET["max_native"]==1 and F+entry.HOLDS*H+entry.CAP-entry.RESUME==34697
    assert (entry.CAP-entry.RESUME)%H==97 and entry.RESUME==12900

    pins=dict(parent["inputs_sha256"])
    inherited=(cycle.read(entry.east.DOC/"AUTHORIZATION.json")["inputs_sha256"],
               cycle.read(entry.short.REGISTRATION)["inputs_sha256"],runtime["runtime_hashes"])
    for group in inherited:
        for name,sha in group.items():
            assert pins.setdefault(name,sha)==sha,name
    policy_protocol=Path(logic.L.C.BASE).resolve()
    anchor=Path(logic.L.C.read(policy_protocol)["initial"]["path"]).resolve()
    paths.extend((entry.ENTRY,Path(cold.__file__).resolve(),Path(__file__).resolve(),policy_protocol,anchor,
                  entry.short.REGISTRATION,entry.east.DOC/"AUTHORIZATION.json"))
    for module in tuple(sys.modules.values()):
        filename=getattr(module,"__file__",None)
        if filename:
            p=Path(filename).resolve()
            if p.suffix==".py" and p.is_relative_to(cycle.ROOT) and p.is_file():
                paths.append(p)
    for p in paths:
        name=entry.pair.relative(p)
        assert not any(word in name for word in cycle.FORBIDDEN)
        sha=cycle.file_sha(p)
        assert pins.setdefault(name,sha)==sha,name
    entry.shared.verify_pins(pins)
    core.supervisor.check_resources()
    cycle.write(entry.PREP/f"{role}_result.json",dict(root_id=root["id"],budget=entry.BUDGET,
        native_initializations=0,native_physics_steps=0,optimizer_updates=0,
        first_hold_from_archives=evidence, cases=cases, final_97_hold_mock_pass=True,
        cylinder_masks_bound_to_both_live_receipts=True, runtime_versions=entry.crossover.runtime_versions(),
        inputs_sha256=dict(sorted(pins.items())),
        fixture_scope="Archived first hold; holds 2–8 and handback use a mocked stepper and synthetic observations."))


def verify():
    resources=entry.RESOURCES
    cycle.quiet()
    assert not any(path.exists() for path in (entry.PREP,entry.DOC,entry.RUN))
    group=Path("/sys/fs/cgroup")/Path("/proc/self/cgroup").read_text().strip().removeprefix("0::").lstrip("/")
    assert int((group/"memory.max").read_text())==resources["memory_max_bytes"]
    assert int((group/"memory.swap.max").read_text())==resources["swap_max_bytes"]
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    used=int(subprocess.check_output(["du","-sb",str(core.supervisor.RUNS)]).split()[0])
    assert used+resources["run_bytes_max"]+resources["disk_reserve_bytes"] < resources["global_guard_bytes"]
    assert shutil.disk_usage(cycle.ROOT).free>resources["min_free_bytes"]
    start=time.time()
    seconds=core.supervisor.wait_for_clear_cores(start+resources["admission_limit_s"])
    entry.PREP.mkdir()
    try:
        for role,cpu in resources["role_cpus"].items():
            deadline=min(start+resources["total_computation_limit_s"],time.time()+resources["role_limit_s"])
            subprocess.run(["taskset","-c",str(cpu),sys.executable,str(Path(__file__).resolve()),role,str(deadline)],
                           check=True,timeout=max(1.,deadline-time.time()))
        a,b=(entry.PREP/f"{role}_result.json" for role in ("main","audit"))
        assert a.read_bytes()==b.read_bytes(),"independent_zero_physics_disagreement"
        result=cycle.read(a)
        pins=result.pop("inputs_sha256")
        cycle.write(entry.LOCK,dict(state="INPUTS_LOCKED",inputs_sha256=pins,
                                   runtime_versions=result["runtime_versions"]))
        cycle.write(entry.VERIFICATION,dict(state="ZERO_PHYSICS_PASS",**result,main_cold_byte_identical=True,
                    role_result_sha256=cycle.file_sha(a),input_lock_sha256=cycle.file_sha(entry.LOCK),
                    pinned_paths=len(pins),smt_isolation_seconds=seconds))
        entry.locked_contract()
        try:
            entry.locked_contract(allow_launch=True)
        except entry.ContractViolation as exc:
            assert str(exc)=="separate_native_authorization_required"
        else:
            raise AssertionError("Native path passed without authorization")
        cycle.quiet()
        assert not entry.DOC.exists() and not entry.RUN.exists()
    except BaseException:
        cycle.write(entry.PREP/"FAILED_PREFLIGHT.json",dict(state="FAILED_ZERO_PHYSICS",
                    native_initializations=0,native_physics_steps=0,failure=traceback.format_exc()))
        raise
    print(f"ZERO_PHYSICS_PASS {len(pins)} pins, {len(FAULTS)+entry.HOLDS} stop cases")


if __name__=="__main__":
    if len(sys.argv)==1:
        verify()
    else:
        role,deadline=sys.argv[1:]
        check_role(role,float(deadline))
