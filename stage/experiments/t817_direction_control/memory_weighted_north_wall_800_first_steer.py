"""Run one nominal and one perturbed frozen T786 continuation at the north wall."""

from pathlib import Path
import os
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_north_south_prefix_native as north
import memory_weighted_south_inner_900_first_steer as shared


cycle, pair, core = north.cycle, north.pair, north.core
replay, prior, crossover = shared.replay, shared.prior, shared.crossover
require, ContractViolation = shared.require, shared.ContractViolation
HISTORY = crossover.HISTORY
DECISION, HOLD, CAP = 8, 100, 34_697
FORK, RESUME = DECISION * HOLD, (DECISION + 1) * HOLD
ENTRY = Path(__file__).resolve()
DOC = cycle.DOC / "north_wall_800_first_steer"
RUN = cycle.RUN / DOC.name
PREP = cycle.RUN / (DOC.name + "_preflight")
DRAFT = cycle.DOC / "NORTH_WALL_800_FIRST_STEER_PREREG_DRAFT.md"
UNIT = "stage-north-wall-800-first-steer.service"
REGISTRATION = DOC / "AUTHORIZATION.json"
LAUNCH_AUTHORIZATION = DOC / "NATIVE_LAUNCH_AUTHORIZATION.json"
LOCK, VERIFICATION = PREP / "NATIVE_INPUT_LOCK.json", PREP / "PREFLIGHT.json"
BUDGET = shared.BUDGET | dict(max_replay_per_arm=FORK, max_autonomous_per_arm=CAP-RESUME)
RESOURCES = shared.RESOURCES
EVIDENCE = {
    pair.north.DOC: [pair.north.RUN / f"{pair.NORTH_ID}_1.npz"],
    north.ZERO_DOC: [north.ZERO_RUN / "main" / "ZERO_STEP.npz"],
    north.END_DOC: [north.END_RUN / "main" / name for name in ("FORK_STATE.npz", "commands.npz")],
    shared.DOC: [shared.RUN / "arm_1" / "fork.npz"],
}


def pinned_sources():
    auth = cycle.read(north.END_DOC / "AUTHORIZATION.json")
    root, reset, archives, outcomes, counts = pair.sources(auth, "north")
    require(outcomes[1] == "collision" and counts[1] == 17_358 and root["seed"] == 202612067013
            and root["start"] == [4.42, 5.76] and root["goal"] == [-.77, 4.88], "north_source")
    archive = archives[1]
    for doc, paths in EVIDENCE.items():
        cycle.verified_index(doc, paths)
    zero = pair.load_npz(EVIDENCE[north.ZERO_DOC][0])
    snapshot, prefix = [pair.load_npz(path) for path in EVIDENCE[north.END_DOC]]
    require(core.same(zero["packet"], archive["states"][0])
            and core.same(zero["integration"], archive["initial_native_integration"])
            and core.same(prefix["packets"][:DECISION+1], archive["states"][:DECISION+1])
            and core.same(prefix["commands"][:DECISION], archive["actions"][:DECISION])
            and core.same(prefix["completed_hold_hashes"][:DECISION], archive["hold_hash"][:DECISION])
            and core.same(snapshot["packet"], archive["states"][DECISION])
            and core.same(snapshot["previous"], archive["actions"][DECISION-1])
            and core.same(snapshot["old_command"], archive["actions"][DECISION])
            and all(core.same(snapshot[name], archive[name][DECISION]) for name in HISTORY), "north_exact_archive")
    south = pair.load_npz(EVIDENCE[shared.DOC][0])
    step = float(south["replacement_command"][1])-float(south["original_command"][1])
    nominal = snapshot["old_command"]
    altered = nominal.copy()
    altered[1] = np.float32(np.clip(float(nominal[1])+step, -1., 1.))
    require(step == .00022980570793151855 and float(nominal[1]) == -.39816516637802124
            and float(altered[1]) == -.3979353606700897 and nominal[0] == altered[0] == 1., "locked_delta")
    fingerprints = (
        cycle.file_sha(core.ADAPTED), auth["policies"][1], cycle.file_sha(EVIDENCE[pair.north.DOC][0]),
        cycle.file_sha(EVIDENCE[north.ZERO_DOC][0]), cycle.file_sha(EVIDENCE[north.END_DOC][0]),
        *(shared.digest(snapshot[name]) for name in ("integration", "packet", "hidden")),
        archive["hold_hash"][DECISION-1].tobytes().hex(), archive["hold_hash"][DECISION].tobytes().hex(),
        shared.digest(nominal), shared.digest(altered), cycle.file_sha(EVIDENCE[shared.DOC][0]),
    )
    import re
    require(list(fingerprints) == re.findall(r"`([0-9a-f]{64})`", DRAFT.read_text()), "draft_fingerprints")
    trace = dict(packets=archive["states"], actions=archive["actions"], digests=archive["hold_hash"])
    source = dict(reset=reset, episode=archive, trace=trace)
    return root, source, snapshot, (nominal, altered), auth


def job(arm):
    return dict(arm=arm, id=f"arm_{arm}", kind=("nominal", "perturbed")[arm-1], prefix=DECISION)


def check_fork(state, source, snapshot):
    require(abs(state["clock_s"].item()-FORK*.002) < 1e-8
            and core.same(state["integration"], snapshot["integration"]), "fork_800_integral")
    require(core.same(state["packet"], snapshot["packet"])
            and core.same(state["previous"], snapshot["previous"]), "fork_800_packet_or_previous")
    require(all(core.same(state[name], snapshot[name]) for name in HISTORY), "fork_800_history")
    archive = source["episode"]
    require(north.archive_hold_digest(archive, DECISION-1, state["integration"])
            == archive["hold_hash"][DECISION-1].tobytes().hex(), "fork_800_hold_digest")


def check_carry(session, source, snapshot, command, hidden, packet):
    require(session.steps == RESUME and session.pn == HOLD and len(session.rows) == DECISION+1, "resume_900_count")
    require(core.same(session.previous, command), "resume_900_actual_previous")
    require(packet.shape == (120,) and packet.dtype == np.float32 and np.isfinite(packet).all()
            and core.same(packet[117:], np.r_[command, np.float32(1.)]), "resume_900_packet")
    row = session.rows[-1]
    require(row[2] == HOLD and not any(row[6]) and core.same(row[1], command)
            and core.same(row[3], packet), "resume_900_completed_hold")
    require(core.same(hidden.numpy(), snapshot["hidden"]), "resume_900_hidden")
    trace = source["trace"]
    if core.same(command, snapshot["old_command"]):
        require(core.same(packet, trace["packets"][DECISION+1])
                and core.same(session.digests[-1], trace["digests"][DECISION]), "resume_900_nominal_archive")


def run_holds(session, context, actor, torch, integration, emit, save, guard):
    source, snapshot, command = (context[k] for k in ("source", "snapshot", "command"))
    trace = source["trace"]
    hidden = None
    replay.start_actor(actor)
    with torch.inference_mode():
        for i in range(DECISION):
            guard()
            packet = session.packet().copy()
            require(session.steps == session.env.step_count == i*HOLD and not session.done()
                    and core.same(packet, trace["packets"][i]), f"archived_prefix_packet:{i}")
            proposal, hidden = replay.step_actor(actor, torch, packet, hidden)
            require(core.same(proposal, trace["actions"][i]), f"archived_prefix_proposal:{i}")
            emit(packet, proposal)
            require(session.steps == (i+1)*HOLD and not session.done()
                    and core.same(session.digests[-1], trace["digests"][i]), f"archived_prefix_hold:{i}")

        guard()
        require(session.steps == session.env.step_count == FORK and not session.done(), "fork_800_count")
        packet = session.packet().copy()
        proof = crossover.capture_boundary(session, integration, hidden, packet)
        try:
            check_fork(proof, source, snapshot)
            proposed, hidden = replay.step_actor(actor, torch, packet, hidden)
            proof.update(hidden=hidden.numpy().copy(), original_command=proposed.copy(), executed_command=command.copy())
            require(core.same(proof["hidden"], snapshot["hidden"])
                    and core.same(proposed, snapshot["old_command"]), "fork_800_policy")
            require(shared.digest(command) == context["command_sha256"]
                    and core.same(command[:1], proposed[:1]), "fork_800_execution_command")
        except ContractViolation:
            save("FAILED_800.npz", proof)
            raise
        save("fork.npz", proof)
        guard()
        emit(packet, command)

        guard()
        require(FORK < session.steps == session.env.step_count <= RESUME
                and abs(session.env.data.time-session.steps*.002) < 1e-8, "resume_900_clock")
        if session.done():
            require(session.pn == session.steps-FORK and core.same(session.previous, command), "early_terminal_account")
            return

        packet = session.packet().copy()
        proof = crossover.capture_boundary(session, integration, hidden, packet)
        try:
            check_carry(session, source, snapshot, command, hidden, packet)
            integral = proof["integration"]
            require(integral.shape == (203,) and integral.dtype == np.float64 and np.isfinite(integral).all()
                    and integral[0] == proof["clock_s"].item(), "resume_900_integral")
            action, hidden = replay.step_actor(actor, torch, packet, hidden)
            require(action.shape == (2,) and action.dtype == np.float32 and np.isfinite(action).all()
                    and np.abs(action).max() <= 1 and np.isfinite(hidden.numpy()).all(), "resume_900_proposal")
            proof.update(hidden=hidden.numpy().copy(), autonomous_command=action.copy(),
                         previous_count=np.asarray(session.pn, dtype=np.int64))
        except ContractViolation:
            save("FAILED_900.npz", proof)
            raise
        save("resume.npz", proof)
        guard()
        emit(packet, action)
        while not session.done():
            guard()
            require(session.steps < CAP, "arm_step_cap")
            packet = session.packet().copy()
            action, hidden = replay.step_actor(actor, torch, packet, hidden)
            emit(packet, action)


def execute(auth, root, contexts, logic, session_type, worker, guard):
    integration = worker["owner"].E.N.K.R.integration
    _, actor, _ = core.load_models(logic, auth)
    for context in contexts:
        guard()
        row = job(context["arm"])
        folder = RUN / row["id"]
        folder.mkdir()
        cycle.write(folder/"ATTEMPT.json", dict(row, policy=actor.phash(), reset=context["source"]["reset"]))
        try:
            session = north.open_root("north", root, session_type, worker, guard, lambda: None, False, folder)
        except Exception as exc:
            cycle.write(folder/"OPEN_FAILURE.json", dict(kind=type(exc).__name__, detail=str(exc)))
            break
        try:
            with patch.object(shared, "run_holds", run_holds):
                failure = shared.collect(auth, root, context, session, integration, actor, logic.L.torch, folder, guard)
        finally:
            session.close()
        if failure is not None:
            break


def locked_contract(allow_launch=False):
    lock, proof = cycle.read(LOCK), cycle.read(VERIFICATION)
    require(lock["state"] == "NORTH_FIRST_STEER_INPUTS_LOCKED" and lock["runtime_versions"] == crossover.runtime_versions()
            and proof["state"] == "NORTH_FIRST_STEER_ZERO_PHYSICS_PASS"
            and proof["input_lock_sha256"] == cycle.file_sha(LOCK) and proof["budget"] == BUDGET
            and proof["native_physics_steps"] == proof["native_initializations"] == proof["optimizer_updates"] == 0,
            "new_zero_physics_and_lock")
    shared.verify_pins(lock["inputs_sha256"])
    root, source, snapshot, commands, parent = pinned_sources()
    arms = [dict(job(i), executed_command=command.tolist(), command_sha256=shared.digest(command))
            for i, command in enumerate(commands, 1)]
    config = dict(unit=UNIT, root_id=root["id"], seed=root["seed"], goal=root["goal"], state="REGISTERED",
                  authorization_scope="registration_only", scene_and_reset=source["reset"], arms=arms,
                  policies=parent["policies"], height_domain=parent["height_domain"], geometry=parent["geometry"],
                  fork_decision=DECISION, fork_step=FORK, autonomous_after_step=RESUME,
                  draft_sha256=cycle.file_sha(DRAFT), verification_sha256=cycle.file_sha(VERIFICATION),
                  input_lock_sha256=cycle.file_sha(LOCK), pinned_paths=len(lock["inputs_sha256"]),
                  **BUDGET, **RESOURCES, inputs_sha256=lock["inputs_sha256"])
    if allow_launch:
        registered = cycle.read(REGISTRATION)
        require(all(registered.get(k) == v for k, v in config.items())
                and registered["native_launch_authorized"] is False, "fixed_registered_contract")
        require(cycle.read(LAUNCH_AUTHORIZATION) == dict(state="AUTHORIZED", unit=UNIT,
            registration_sha256=cycle.file_sha(REGISTRATION), verification_sha256=cycle.file_sha(VERIFICATION),
            max_native=2, max_physics=69_394), "separate_launch_authorization")
        config["inputs_sha256"] = dict(config["inputs_sha256"])
        config["inputs_sha256"].update({pair.relative(p): cycle.file_sha(p) for p in
                                       (REGISTRATION, LAUNCH_AUTHORIZATION, LOCK, VERIFICATION)})
    contexts = [dict(source=source, snapshot=snapshot, command=command, **arm)
                for arm, command in zip(arms, commands, strict=True)]
    return config, root, contexts


def solve(auth, root, contexts, role):
    from memory_weighted_north_wall_800_first_steer_audit import audit_pair
    offline = cycle.worker_guard(RUN, auth, role)
    status = cycle.read(RUN/"PROGRESS.json")
    ready = RUN/"NATIVE_DONE.json"
    if role == "main":
        work = RUN/"native"
        work.mkdir()
        deadline = status["roles_deadline_epoch"]-184
        guard = cycle.runner.front.make_guard(deadline)
        logic, _, session_type, worker = north.setup(work, deadline)
        os.sched_setaffinity(0, {14})
        logic.L.torch.optim.Optimizer.__init__ = core.forbid
        try:
            execute(auth, root, contexts, logic, session_type, worker, guard)
        finally:
            require(logic.Native.close() == os.getpid(), "native_close")
        pending = RUN/"NATIVE_DONE.pending.json"
        cycle.write(pending, dict(epoch=time.time()))
        pending.rename(ready)
    else:
        _, logic, _, _ = crossover.registered.modules()
        os.sched_setaffinity(0, {15})
        while not ready.exists():
            offline()
            time.sleep(.2)
    replay.install_offline_guard(logic)
    logic.L.torch.optim.Optimizer.__init__ = core.forbid
    guard = cycle.runner.front.make_guard(min(status["roles_deadline_epoch"]-4,
                                             cycle.read(ready)["epoch"]+180), audit=True)
    return audit_pair(auth, root, contexts, role, logic, guard)


def findings(result, status):
    status["qualification_state"] = result["interpretation"] if result else "incomplete_pair"
    lines = ["# 北墙第 800 步双臂首令复验", ""]
    if result is None:
        return "\n".join(lines + ["执行或独审未完成，保留原件与步账。", ""])
    status.update(native_physics_steps=result["native_physics_steps"],
                  native_attempts=sum(row["attempted"] for row in result["arms"]),
                  native_physics_steps_by_arm=[row["physics"] for row in result["arms"]])
    lines += ["| 臂 | 原生终局或缺测 | 实际步数 |", "|---|---|---|"]
    lines += [f"| {row['kind']} | {row['outcome']} | {row['physics']} |" for row in result["arms"]]
    lines += ["", f"合计 {result['native_physics_steps']:,} 步。配对判读为 `{result['interpretation']}`。", ""]
    return "\n".join(lines)


def main(mode):
    auth, root, contexts = locked_contract(allow_launch=True)
    if mode == "launch":
        cycle.quiet()
        require(not RUN.exists() and not (DOC/"LAUNCH.json").exists(), "unique_launch")
        cycle.service.launch(UNIT.removesuffix(".service"), "14-15", 525, (ENTRY, "supervise"), DOC/"LAUNCH.json")
    elif mode == "supervise":
        cutoff = time.time()+10
        while not (DOC/"LAUNCH.json").exists() and time.time() < cutoff:
            time.sleep(.05)
        launch = cycle.read(DOC/"LAUNCH.json")
        require(launch["pid"] == os.getpid() and launch["unit"] == UNIT
                and str(launch["startticks"]) == cycle.service.startticks(os.getpid()), "registered_launch_identity")
        now = launch["epoch"]
        auth.update(start_epoch=now, scout_wait_stop_epoch=now+120, stop_epoch=now+520)
        with patch.multiple(cycle.runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY), cycle.pause_on_overlap(cycle.runner, RUN):
            cycle.runner.supervise(auth)
    elif mode in ("main", "audit"):
        cycle.write(RUN/f"{mode}_result.json", solve(auth, root, contexts, mode))
    else:
        with patch.object(cycle, "READBACK", pair.volume.ENTRY):
            if mode == "close":
                cycle.close(DOC, RUN, ENTRY, findings)
            else:
                require(mode == "recover_backup", "unknown_mode")
                cycle.archive(DOC, RUN, ENTRY, recovery=True)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    main(mode)
