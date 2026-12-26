"""Zero-physics verification of the late north-wall handoff and source lock."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_north_wall_12100_approach_steer as entry
import memory_weighted_north_wall_12100_approach_steer_audit as cold
import memory_weighted_south_inner_900_first_steer_check as fixture


D,FORK,RESUME,HOLD=entry.DECISION,entry.FORK,entry.RESUME,entry.HOLD
core,cycle=entry.core,entry.cycle
NEGATIVE={
    "fork_clock":("fork_12100_integral",0),
    "fork_integral":("fork_12100_hold_digest",0),
    "fork_packet":("fork_12100_packet_or_previous",0),
    "fork_hidden":("fork_12100_policy",0),
    "fork_command":("fork_12100_execution",0),
    "resume_clock":("resume_12200_clock",1),
    "resume_count":("resume_900_count",1),
    "resume_previous":("resume_900_actual_previous",1),
    "resume_packet":("resume_900_completed_hold",1),
    "resume_hidden":("resume_900_hidden",1),
    "resume_proposal":("resume_12200_proposal",1),
}


class LateFixture(fixture.Fixture):
    def __init__(self,context,case,synthetic):
        super().__init__(context,case)
        self.synthetic=synthetic

    def integration(self,env):
        if self.steps in (800,900):
            key="first" if self.steps==800 else "handback"
            return self.source[key]["integration"]
        value=self.synthetic.copy()
        value[0]=self.env.data.time
        if self.steps==FORK:
            if self.defect=="fork_clock":
                value[0]+=.002
            elif self.defect=="fork_integral":
                value[1:2]=fixture.flipped(value[1:2])
        return value

    def packet(self):
        packet=super().packet()
        if (self.steps,self.defect) in ((FORK,"fork_packet"),(RESUME,"resume_packet")):
            return fixture.flipped(packet)
        return packet

    def emit(self,packet,command):
        k=self.steps//HOLD
        if k<D:
            trace=self.source["trace"]
            assert core.same(packet,trace["packets"][k]) and core.same(command,trace["actions"][k])
            self.emitted.append((k,packet.copy(),command.copy()))
            self.rows.append(None)
            self.previous,self.pn=command.copy(),HOLD
            self.steps+=HOLD
            self.env.step_count=self.steps
            self.env.data.time=({800:self.source["first"]["clock_s"].item(),
                                 900:self.source["handback"]["clock_s"].item()}.get(self.steps,self.steps*.002))
            self.digests.append(trace["digests"][k].copy())
            return
        super().emit(packet,command)
        if k==D and self.steps==RESUME:
            if self.context["arm"]==1:
                # The intercepted stepper lacks live physics. Use the archived
                # hold receipt here so the nominal digest gate can be tested.
                value=self.source["trace"]["digests"][D]
                self.digests[-1]=fixture.flipped(value) if self.defect=="nominal_digest" else value.copy()
            if self.defect=="resume_clock":
                self.env.data.time-=.002
            elif self.defect=="resume_count":
                self.pn-=1
            elif self.defect=="resume_previous":
                self.previous=fixture.flipped(self.previous)


def sealed_state(actor,torch,source):
    packets=source["trace"]["packets"][:D+1]
    hashes=[]
    with torch.inference_mode():
        for direct in (False,True):
            entry.replay.start_actor(actor)
            hidden=None
            for i,packet in enumerate(packets):
                before=hidden
                if direct:
                    normalized=actor.normalized(torch.from_numpy(packet[None]))
                    sequence,hidden=actor.core(actor.encoder(normalized)[None],hidden)
                    command=actor.location(sequence[0],normalized)[0].numpy().clip(-1,1).astype(np.float32)
                else:
                    command,hidden=entry.replay.step_actor(actor,torch,packet,hidden)
                expected=source["first"]["original_command"] if i==8 else source["trace"]["actions"][i]
                assert core.same(command,expected),(i,direct)
            hashes.append((entry.digest(before.numpy()),entry.digest(hidden.numpy())))
    assert hashes[0]==hashes[1]
    return dict(hidden_before_sha256=hashes[0][0],hidden_after_sha256=hashes[0][1],hidden_after=hidden.numpy().tolist())


def check_case(context,actor,torch,case,negative,integral,guard):
    actual=context
    if case=="fork_command":
        command=context["command"].copy()
        command[1:]=fixture.flipped(command[1:])
        actual=dict(context,command=command)
    session=LateFixture(context,case,integral)
    advance=entry.replay.step_actor
    carry=entry.base.check_carry

    def inject_proposal(model,tensor,packet,hidden):
        proposal,updated=advance(model,tensor,packet,hidden)
        if (session.steps,case)==(FORK,"fork_hidden"):
            updated=torch.from_numpy(fixture.flipped(updated.numpy()))
        if (session.steps,case)==(RESUME,"resume_proposal"):
            proposal[1]=np.nan
        return proposal,updated

    def inject_carry(session,source,snapshot,command,hidden,packet):
        if case=="resume_hidden":
            hidden=torch.from_numpy(fixture.flipped(hidden.numpy()))
        return carry(session,source,snapshot,command,hidden,packet)

    with patch.object(entry.replay,"step_actor",inject_proposal),patch.object(entry.base,"check_carry",inject_carry):
        try:
            entry.run_holds(session,actual,actor,torch,session.integration,session.emit,session.save,guard)
        except entry.ContractViolation as exc:
            reason,dispatches=negative[case]
            assert str(exc)==reason,(case,str(exc),reason)
            assert len(session.emitted)==D+dispatches and "resume.npz" not in session.saves
            assert session.charged==session.clock_calls==list(range(FORK+1,FORK+1+dispatches*HOLD))
            return dict(case=case,stop=str(exc),fixed_hold_commands=dispatches,autonomous_commands=0)
    assert case in ("handback","early_terminal"),case
    assert session.steps==session.end and session.charged==session.clock_calls==list(range(FORK+1,session.end+1))
    trace=session.trace()
    fork,resume=session.saves["fork.npz"],session.saves.get("resume.npz")
    cold.audit_commands(trace,context,actor,torch,fork,resume,guard)
    with patch.multiple(entry.base_audit,DECISION=D,FORK=FORK,RESUME=RESUME):
        ledger=entry.base_audit.check_account(dict(physics=session.steps,completed_holds=len(session.rows)),trace,fork,resume)
    if case=="early_terminal":
        assert resume is None and ledger==dict(replay=12100,intervention=37,autonomous=0)
    else:
        assert resume is not None and ledger==dict(replay=12100,intervention=100,autonomous=7)
        bad=dict(resume,hidden_before=fixture.flipped(resume["hidden_before"]))
        try:
            cold.audit_commands(trace,context,actor,torch,fork,bad,guard)
        except entry.ContractViolation as exc:
            assert str(exc)=="cold_resume_policy"
        else:
            raise AssertionError("cold audit admitted bad hidden state")
    return dict(case=case,synthetic_ledger=ledger,independent_command_reconstruction=True)


def verify():
    assert __debug__ and os.sched_getaffinity(0)=={14}
    cycle.quiet()
    assert not any(p.exists() for p in (entry.PREP,entry.DOC,entry.RUN))
    resources=entry.RESOURCES
    scope=Path("/sys/fs/cgroup")/Path("/proc/self/cgroup").read_text().strip().removeprefix("0::").lstrip("/")
    assert (int((scope/"memory.max").read_text()),int((scope/"memory.swap.max").read_text()))==(8*2**30,0)
    used=int(subprocess.check_output(["du","-sb",str(core.supervisor.RUNS)]).split()[0])
    free=shutil.disk_usage(cycle.ROOT).free
    assert used+resources["run_bytes_max"]+resources["disk_reserve_bytes"]<resources["global_guard_bytes"]
    assert free>resources["min_free_bytes"]
    seconds=core.supervisor.wait_for_clear_cores(time.time()+resources["admission_limit_s"])
    guard=cycle.runner.front.make_guard(time.time()+120,audit=True)
    prior=cycle.verified_close(entry.base.DOC,backup=False)
    assert prior["main_and_cold_byte_identical"] and prior["native_physics_steps"]==32_453
    root,source,commands,parent,paths=entry.source_inputs()
    _,logic,_,factory=entry.crossover.registered.modules()
    entry.replay.install_offline_guard(logic)
    entry.north.setup=entry.north.open_root=core.forbid
    torch=logic.L.torch
    torch.optim.Optimizer.__init__=core.forbid
    assert torch.get_num_threads()==1 and not torch.cuda.is_initialized()
    runtime=factory.install(logic)
    assert runtime["factory_code_unchanged"] and not runtime["sealed_data_read"]
    _,actor,_=core.load_models(logic,parent)
    proof=sealed_state(actor,torch,source)
    contexts=entry.contexts_for(source,commands,proof)
    integral=source["handback"]["integration"].copy()
    integral[0]=FORK*.002
    synthetic_digest=entry.north.archive_hold_digest(source["episode"],D-1,integral)
    assert synthetic_digest!=contexts[0]["snapshot"]["prefix_digest"]
    evidence=[]
    with patch.multiple(fixture,DECISION=D,FORK=FORK,RESUME=RESUME,HOLD=HOLD):
        for context in contexts:
            actual=dict(context,snapshot=dict(context["snapshot"],prefix_digest=synthetic_digest))
            negative=NEGATIVE | ({"nominal_digest":("resume_900_nominal_archive",1)} if actual["arm"]==1 else {})
            cases=[check_case(actual,actor,torch,case,negative,integral,guard) for case in ("handback","early_terminal",*negative)]
            evidence.append(dict(arm=actual["arm"],cases=cases))
    entry.replay.check_final_hold()
    assert 2*entry.CAP==69_394 and (entry.CAP-RESUME)%HOLD==97
    core.supervisor.check_resources()

    pins=dict(cycle.read(entry.base.LOCK)["inputs_sha256"])
    for name,sha in runtime["runtime_hashes"].items():
        assert pins.setdefault(name,sha)==sha
    sources=[entry.ENTRY,entry.PROTOCOL,Path(cold.__file__).resolve(),Path(__file__).resolve(),
             entry.base.REGISTRATION,entry.base.VERIFICATION,entry.base.LOCK]
    paths.extend((entry.base.DOC/"EXECUTION.json",entry.base.RUN/"main_result.json",entry.base.RUN/"audit_result.json"))
    sources.extend((*paths,*cycle.verified_index(entry.base.DOC,paths)))
    for module in tuple(sys.modules.values()):
        p=Path(str(getattr(module,"__file__",""))).resolve()
        if p.is_relative_to(cycle.ROOT) and p.suffix==".py" and p.is_file():
            sources.append(p)
    for p in sources:
        name=entry.pair.relative(p)
        assert not any(word in name for word in cycle.FORBIDDEN)
        dig=cycle.file_sha(p)
        assert pins.setdefault(name,dig)==dig
    entry.base.shared.verify_pins(pins)
    cycle.quiet()
    assert not any(p.exists() for p in (entry.PREP,entry.DOC,entry.RUN))
    entry.PREP.mkdir()
    cycle.write(entry.LOCK,dict(state="NORTH_APPROACH_INPUTS_LOCKED",runtime_versions=entry.crossover.runtime_versions(),
                     inputs_sha256=dict(sorted(pins.items()))))
    cycle.write(entry.VERIFICATION,dict(state="NORTH_APPROACH_ZERO_PHYSICS_PASS",
        root_id=root["id"],budget=entry.BUDGET,input_lock_sha256=cycle.file_sha(entry.LOCK),pinned_paths=len(pins),
        native_initializations=0,native_physics_steps=0,optimizer_updates=0,final_97_hold_mock_pass=True,
        long_fork_integration_fixture="synthetic at 12100; true archived 800 and 900 snapshots",
        prior_packet_fields="archived 117; actual mock previous command and hold count",
        smt_isolation_seconds=seconds,arms=evidence,**proof))
    entry.locked_contract()
    print(f"ZERO_PHYSICS_PASS {len(pins)} pins, 23 blocked dispatch cases, two handbacks and two early stops")


if __name__=="__main__":
    verify()
