"""Single late steering hold on the archived north-wall collision history."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_wall_800_first_steer as base
import memory_weighted_north_wall_800_first_steer_audit as base_audit


cycle, core, north, pair = base.cycle, base.core, base.north, base.pair
replay, crossover = base.replay, base.crossover
require, ContractViolation = base.require, base.ContractViolation
HISTORY = base.HISTORY
DECISION, HOLD, CAP = 121, 100, 34_697
FORK, RESUME = DECISION*HOLD, (DECISION+1)*HOLD
ENTRY = Path(__file__).resolve()
DOC = cycle.DOC/"north_wall_12100_approach_steer"
RUN = cycle.RUN/DOC.name
PREP = cycle.RUN/(DOC.name+"_preflight")
PROTOCOL = cycle.DOC/"NORTH_WALL_12100_APPROACH_STEER_PROTOCOL.md"
UNIT = "stage-north-wall-12100-approach-steer.service"
REGISTRATION, LAUNCH_AUTHORIZATION = (DOC/name for name in ("AUTHORIZATION.json","NATIVE_LAUNCH_AUTHORIZATION.json"))
LOCK, VERIFICATION = (PREP/name for name in ("NATIVE_INPUT_LOCK.json","PREFLIGHT.json"))
BUDGET = base.BUDGET | dict(max_replay_per_arm=FORK,max_autonomous_per_arm=CAP-RESUME)
RESOURCES = base.RESOURCES
SOURCE_DOC = base.DOC
SOURCE = base.RUN/"arm_2"
ORIGINAL_TERMINAL = 15_095
digest = base.shared.digest


def source_inputs():
    require(cycle.file_sha(PROTOCOL) == "91a7eec4edcc4e84f53e9ff25c0d234537d07db5ed11ca0c0954c6910b7e8ae1",
            "fixed_protocol")
    root, earlier, _, _, parent = base.pinned_sources()
    paths = [SOURCE/name for name in ("commands.npz","episode.npz","physics.npz","fork.npz","resume.npz",
                                     "ACCOUNT.json","ATTEMPT.json","PHYSICS_COUNT.u8")]
    cycle.verified_index(SOURCE_DOC, paths)
    trace, episode, physical, first, handback = (pair.load_npz(path) for path in paths[:5])
    account, attempt = (cycle.read(path) for path in paths[5:7])
    require(attempt["reset"] == earlier["reset"] and attempt["policy"] == parent["policies"][1]
            and account["physics"] == ORIGINAL_TERMINAL and account["failure"] is None
            and physical["flags"][-1].tolist() == [1,0,0,1]
            and (paths[-1]).read_bytes() == b"\x01"*ORIGINAL_TERMINAL, "reference_perturbed_terminal")
    require(core.same(episode["states"],trace["packets"]) and core.same(episode["actions"],trace["actions"])
            and core.same(episode["initial_native_integration"],earlier["episode"]["initial_native_integration"])
            and np.array_equal(trace["starts"],np.arange(len(trace["starts"]))*HOLD)
            and core.same(trace["packets"][8],first["packet"]) and core.same(trace["actions"][8],first["executed_command"])
            and core.same(trace["packets"][9],handback["packet"])
            and core.same(trace["actions"][9],handback["autonomous_command"]), "reference_perturbed_prefix")
    command = trace["actions"][DECISION]
    replacement = command.copy()
    replacement[1] = np.float32(np.clip(float(command[1])-.03,-1.,1.))
    require(command.tolist() == [1.,.3513322174549103] and replacement.tolist() == [1.,.3213322162628174]
            and digest(trace["packets"][DECISION]) == "32eb2ab4977aeab6b1767ead49ffffdb7efe95b3b5614a2343ed3cce17023c5f"
            and trace["digests"][DECISION-1].tobytes().hex() == "c232f82b25459bc9eb1f08855f6a7ce1bcd022f9648204abf16ff9c67facbef1"
            and digest(replacement) == "ae168ceb7db47f92ebaf4d76314b0a59aa9ff397df1f63e334cd7ad2f0918345",
            "fixed_late_intervention")
    source = dict(reset=earlier["reset"],trace=trace,episode=episode,first=first,handback=handback)
    return root,source,(command,replacement),parent,paths


def check_fork(state, source, snapshot):
    integral = state["integration"]
    require(integral.shape == (203,) and integral.dtype == np.float64 and np.isfinite(integral).all()
            and integral[0] == state["clock_s"].item()
            and abs(integral[0]-FORK*.002)<1e-8, "fork_12100_integral")
    require(core.same(state["packet"],snapshot["packet"]) and core.same(state["previous"],snapshot["previous"]),
            "fork_12100_packet_or_previous")
    require(all(core.same(state[k],source["episode"][k][DECISION]) for k in HISTORY), "fork_12100_history")
    require(north.archive_hold_digest(source["episode"],DECISION-1,integral)
            == snapshot["prefix_digest"], "fork_12100_hold_digest")
    require(digest(state["hidden_before"]) == snapshot["hidden_before_sha256"], "fork_12100_hidden_before")


def prove_archived_boundary(session, source, i, packet, hidden, integration):
    boundary = source["first"] if i == 8 else source["handback"]
    observed = crossover.capture_boundary(session,integration,hidden,packet)
    require(all(core.same(observed[k],boundary[k]) for k in
            ("integration","packet","previous","clock_s","hidden_before",*HISTORY)), f"long_prefix_boundary:{i}")
    if i == 9:
        require(session.pn == boundary["previous_count"].item() == HOLD, "historical_handback_count")


def run_holds(session, context, actor, torch, integration, emit, save, guard):
    source,snapshot,command = (context[k] for k in ("source","snapshot","command"))
    trace=source["trace"]
    hidden=None
    replay.start_actor(actor)
    with torch.inference_mode():
        for i in range(DECISION):
            guard()
            packet=session.packet().copy()
            require(session.steps == session.env.step_count == i*HOLD and not session.done()
                    and core.same(packet,trace["packets"][i]), f"long_prefix_packet:{i}")
            if i in (8,9):
                prove_archived_boundary(session,source,i,packet,hidden,integration)
            proposal,hidden=replay.step_actor(actor,torch,packet,hidden)
            expected = source["first"]["original_command"] if i==8 else trace["actions"][i]
            require(core.same(proposal,expected), f"long_prefix_proposal:{i}")
            if i in (8,9):
                archive = source["first"] if i==8 else source["handback"]
                require(core.same(hidden.numpy(),archive["hidden"]),f"long_prefix_hidden:{i}")
            emit(packet,trace["actions"][i])
            require(session.steps == (i+1)*HOLD and not session.done()
                    and core.same(session.digests[-1],trace["digests"][i]),f"long_prefix_digest:{i}")

        guard()
        require(session.steps==session.env.step_count==FORK and not session.done(),"fork_12100_count")
        packet=session.packet().copy()
        proof=crossover.capture_boundary(session,integration,hidden,packet)
        try:
            check_fork(proof,source,snapshot)
            proposed,hidden=replay.step_actor(actor,torch,packet,hidden)
            proof.update(hidden=hidden.numpy().copy(),original_command=proposed.copy(),executed_command=command.copy())
            require(core.same(proof["hidden"],snapshot["hidden"])
                    and core.same(proposed,snapshot["old_command"]),"fork_12100_policy")
            require(digest(command)==context["command_sha256"]
                    and core.same(command[:1],proposed[:1]),"fork_12100_execution")
        except ContractViolation:
            save("FAILED_12100.npz",proof)
            raise
        save("fork.npz",proof)
        guard()
        emit(packet,command)

        guard()
        require(FORK<session.steps==session.env.step_count<=RESUME
                and abs(session.env.data.time-session.steps*.002)<1e-8,"resume_12200_clock")
        if session.done():
            require(session.pn==session.steps-FORK and core.same(session.previous,command),"early_terminal_account")
            return
        packet=session.packet().copy()
        proof=crossover.capture_boundary(session,integration,hidden,packet)
        try:
            with patch.multiple(base,DECISION=DECISION,FORK=FORK,RESUME=RESUME):
                base.check_carry(session,source,snapshot,command,hidden,packet)
            integral=proof["integration"]
            require(integral.shape==(203,) and integral.dtype==np.float64 and np.isfinite(integral).all()
                    and integral[0]==proof["clock_s"].item(),"resume_12200_integral")
            proposal,hidden=replay.step_actor(actor,torch,packet,hidden)
            require(proposal.shape==(2,) and proposal.dtype==np.float32 and np.isfinite(proposal).all()
                    and np.abs(proposal).max()<=1 and np.isfinite(hidden.numpy()).all(),"resume_12200_proposal")
            proof.update(hidden=hidden.numpy().copy(),autonomous_command=proposal.copy(),
                         previous_count=np.asarray(session.pn,dtype=np.int64))
        except ContractViolation:
            save("FAILED_12200.npz",proof)
            raise
        save("resume.npz",proof)
        guard()
        emit(packet,proposal)
        while not session.done():
            guard()
            require(session.steps<CAP,"arm_step_cap")
            packet=session.packet().copy()
            proposal,hidden=replay.step_actor(actor,torch,packet,hidden)
            emit(packet,proposal)


def contexts_for(source,commands,proof):
    hidden=np.asarray(proof["hidden_after"],dtype=np.float64)
    require(hidden.shape==(1,1,64) and np.isfinite(hidden).all()
            and digest(hidden)==proof["hidden_after_sha256"],"sealed_hidden")
    trace=source["trace"]
    snapshot=dict(packet=trace["packets"][DECISION],previous=trace["actions"][DECISION-1],
                  hidden_before_sha256=proof["hidden_before_sha256"],hidden=hidden,old_command=commands[0],
                  prefix_digest=trace["digests"][DECISION-1].tobytes().hex())
    return [dict(base.job(i),source=source,snapshot=snapshot,command=command,executed_command=command.tolist(),
                 command_sha256=digest(command)) for i,command in enumerate(commands,1)]


def locked_contract(allow_launch=False):
    lock,proof=cycle.read(LOCK),cycle.read(VERIFICATION)
    require(lock["state"]=="NORTH_APPROACH_INPUTS_LOCKED" and lock["runtime_versions"]==crossover.runtime_versions()
            and proof["state"]=="NORTH_APPROACH_ZERO_PHYSICS_PASS"
            and proof["input_lock_sha256"]==cycle.file_sha(LOCK) and proof["budget"]==BUDGET
            and proof["native_initializations"]==proof["native_physics_steps"]==proof["optimizer_updates"]==0,
            "north_approach_preflight")
    base.shared.verify_pins(lock["inputs_sha256"])
    root,source,commands,parent,_=source_inputs()
    contexts=contexts_for(source,commands,proof)
    arms=[{k:v for k,v in row.items() if k not in ("source","snapshot","command")} for row in contexts]
    config=dict(state="REGISTERED",unit=UNIT,root_id=root["id"],seed=root["seed"],goal=root["goal"],
                authorization_scope="registration_only",arms=arms,scene_and_reset=source["reset"],
                policies=parent["policies"],height_domain=parent["height_domain"],geometry=parent["geometry"],
                fork_step=FORK,fork_decision=DECISION,autonomous_after_step=RESUME,
                protocol_sha256=cycle.file_sha(PROTOCOL),verification_sha256=cycle.file_sha(VERIFICATION),
                input_lock_sha256=cycle.file_sha(LOCK),pinned_paths=len(lock["inputs_sha256"]),
                **BUDGET,**RESOURCES,inputs_sha256=lock["inputs_sha256"])
    if allow_launch:
        reg=cycle.read(REGISTRATION)
        require(all(reg.get(k)==v for k,v in config.items())
                and reg["native_launch_authorized"] is False,"registered_approach_contract")
        require(cycle.read(LAUNCH_AUTHORIZATION)==dict(state="AUTHORIZED",unit=UNIT,
                registration_sha256=cycle.file_sha(REGISTRATION),verification_sha256=cycle.file_sha(VERIFICATION),
                max_native=2,max_physics=69_394),"separate_launch_authorization")
        config["inputs_sha256"]=dict(config["inputs_sha256"])
        config["inputs_sha256"].update({pair.relative(p):cycle.file_sha(p) for p in
                                       (REGISTRATION,LAUNCH_AUTHORIZATION,LOCK,VERIFICATION)})
    return config,root,contexts


def findings(result,status):
    status["qualification_state"]=result["interpretation"] if result else "incomplete_pair"
    text=["# 北墙第 12,100 步绕端转向配对",""]
    if result is None:
        return "\n".join(text+["执行或独审未完成，保留原件与账本。",""])
    status.update(native_physics_steps=result["native_physics_steps"],
                  native_attempts=sum(r["attempted"] for r in result["arms"]),
                  native_physics_steps_by_arm=[r["physics"] for r in result["arms"]])
    text+=["| 臂 | 原生终局或缺测 | 实际步数 |","|---|---|---|"]
    text += [f"| {r['kind']} | {r['outcome']} | {r['physics']} |" for r in result["arms"]]
    text += ["",f"合计 {result['native_physics_steps']:,} 步。配对判读为 `{result['interpretation']}`。",""]
    return "\n".join(text)


def main(mode):
    from memory_weighted_north_wall_12100_approach_steer_audit import audit_pair
    with patch.multiple(base,DOC=DOC,RUN=RUN,ENTRY=ENTRY,UNIT=UNIT,REGISTRATION=REGISTRATION,
                        LAUNCH_AUTHORIZATION=LAUNCH_AUTHORIZATION,locked_contract=locked_contract,
                        run_holds=run_holds,findings=findings), patch.object(base_audit,"audit_pair",audit_pair):
        base.main(mode)


if __name__=="__main__":
    mode,=sys.argv[1:]
    main(mode)
