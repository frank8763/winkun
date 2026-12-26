"""Independently reconstruct frozen proposals, handoffs and native step accounts."""

import numpy as np

import memory_weighted_east_extension_13900_signed_steer as entry
from memory_weighted_south_inner_900_first_steer_audit import terminal_progress

core, cycle, require = entry.core, entry.cycle, entry.require
DECISION, HOLD, CAP = entry.DECISION, entry.HOLD, entry.CAP
FORK, RESUME = entry.FORK, entry.RESUME


def audit_commands(trace, context, actor, torch, fork, resume, guard):
    packets, actions, starts, digests = (trace[key] for key in ("packets", "actions", "starts", "digests"))
    count = len(actions)
    require(packets.shape == (count, 120) and packets.dtype == np.float32 and np.isfinite(packets).all()
            and actions.shape == (count, 2) and actions.dtype == np.float32 and np.isfinite(actions).all()
            and np.abs(actions).max(initial=0) <= 1 and core.same(starts, np.arange(count, dtype=np.int64) * HOLD)
            and digests.ndim == 2 and digests.shape[1] == 32 and digests.dtype == np.uint8, "cold_trace_shape")
    require(core.same(packets[1:, 117:119], actions[:-1])
            and (packets[1:, 119] == np.float32(1.)).all(), "cold_actual_history")
    source, snapshot, replacement = (context[k] for k in ("source", "snapshot", "command"))
    original = source["trace"]
    for key, limit in (("packets", DECISION + 1), ("actions", DECISION), ("digests", DECISION)):
        actual = trace[key][:limit]
        require(core.same(actual, original[key][:len(actual)]), f"cold_prefix_{key}")
    if fork is not None:
        entry.check_fork(fork, source, snapshot)
        require(core.same(fork["executed_command"], replacement)
                and entry.digest(replacement) == entry.ACTION_SHAS[context["arm"]], "cold_locked_replacement")
    if count > DECISION:
        require(fork is not None and core.same(actions[DECISION], replacement), "cold_intervention_dispatch")
    if count > DECISION + 1:
        require(resume is not None and core.same(packets[DECISION + 1], resume["packet"])
                and core.same(actions[DECISION + 1], resume["autonomous_command"]), "cold_resume_dispatch")
    if resume is not None:
        entry.check_integral(resume, RESUME)
        require(fork is not None and count >= DECISION + 1 and resume["previous_count"].item() == HOLD
                and core.same(resume["previous"], replacement)
                and core.same(resume["packet"][117:], np.r_[replacement, np.float32(1.)]),
                "cold_resume_previous")
    all_packets = packets
    if count == DECISION and fork is not None:
        all_packets = np.vstack((packets, fork["packet"]))
    if count == DECISION + 1 and resume is not None:
        all_packets = np.vstack((packets, resume["packet"]))

    hidden = None
    with torch.inference_mode():
        for index, packet in enumerate(all_packets):
            guard()
            before = hidden
            proposal, hidden = entry.direct_proposal(actor, torch, packet, hidden)
            if index == DECISION:
                require(core.same(before.numpy(), fork["hidden_before"])
                        and core.same(hidden.numpy(), fork["hidden"])
                        and core.same(fork["hidden"], snapshot["hidden"])
                        and core.same(proposal, fork["original_command"])
                        and core.same(proposal, snapshot["old_command"]), "cold_fork_policy")
                continue
            if index == DECISION + 1:
                require(core.same(before.numpy(), resume["hidden_before"])
                        and core.same(before.numpy(), snapshot["hidden"])
                        and core.same(hidden.numpy(), resume["hidden"])
                        and core.same(proposal, resume["autonomous_command"]), "cold_resume_policy")
            if index < count:
                require(core.same(proposal, actions[index]), f"cold_proposal:{index}")


def audit_ledger(account, trace, fork, resume, charged):
    count, completed = len(trace["actions"]), len(trace["digests"])
    require(account["physics"] == charged and 0 <= charged <= CAP
            and account["completed_holds"] == completed and completed <= count <= completed + 1,
            "cold_step_ledger")
    require((count == 0 and charged == 0) or
            (count > 0 and 0 <= charged - (count - 1) * HOLD <= min(HOLD, CAP - (count - 1) * HOLD)),
            "cold_hold_budget")
    require((charged <= FORK or fork is not None) and (charged <= RESUME or resume is not None)
            and (fork is None or charged >= FORK) and (resume is None or charged >= RESUME and fork is not None),
            "cold_gate_ledger")
    return dict(replay=min(charged, FORK), intervention=min(max(charged - FORK, 0), HOLD),
                autonomous=max(charged - RESUME, 0))


def audit_arm(auth, root, context, role, actor, torch, guard):
    job = entry.job(context["arm"])
    folder = entry.RUN / job["id"]
    if not folder.exists():
        return dict(job, attempted=False, outcome="missing", physics=0), None
    reset = context["source"]["reset"]
    require(cycle.read(folder / "ATTEMPT.json") == dict(job, policy=actor.phash(), reset=reset), "cold_attempt")
    failed_open = folder / "OPEN_FAILURE.json"
    if failed_open.exists():
        return dict(job, attempted=True, outcome="missing", physics=0, failure=cycle.read(failed_open)), None

    account = cycle.read(folder / "ACCOUNT.json")
    trace, telemetry = (entry.pair.load_npz(folder / name) for name in ("commands.npz", "physics.npz"))
    fork, resume = (entry.pair.load_npz(path) if path.exists() else None
                    for path in (folder / "fork.npz", folder / "resume.npz"))
    ledger = (folder / "PHYSICS_COUNT.u8").read_bytes()
    require(ledger == b"\x01" * len(ledger), "cold_charged_ticks")
    charged = len(ledger)
    breakdown = audit_ledger(account, trace, fork, resume, charged)
    audit_commands(trace, context, actor, torch, fork, resume, guard)
    poses, flags = telemetry["poses"].T, telemetry["flags"]
    extended = entry.shared.prior.extended
    require(poses.shape == (charged, len(extended.POSTURE)) and flags.shape == (charged, 4)
            and flags.dtype == np.uint8 and (flags <= 1).all() and not flags[:-1].any(), "cold_telemetry")
    home, height, field = entry.shared.prior.domain(auth, role, root)
    event = None
    for step, (pose, mark) in enumerate(zip(poses, flags, strict=True), 1):
        if step % 128 == 0:
            guard()
        event = extended.check_row(np.r_[step, step * .002, pose, mark], home, height, field, role == "audit")
        require(step == charged or not extended.inadmissible(event), "cold_earliest_stop")
    require(event == account["last_step"], "cold_last_event")
    outcome = entry.replay.outcome(event)
    failure = account["failure"]
    complete = folder / "episode.npz"
    if failure is not None:
        require(not complete.exists(), "cold_partial_episode")
        outcome = outcome if failure["kind"] == "AdministrativeStop" else "missing"
    else:
        require(outcome in ("arrival", "collision", "timeout") and flags[-1, :3].sum() == 1
                and (outcome != "timeout" or charged == CAP), "cold_native_terminal")
        if outcome == "arrival":
            require(np.linalg.norm(poses[-1, :2] - root["goal"]) <= .2, "cold_arrival_radius")
        episode = entry.pair.load_npz(complete)
        counts = episode["native_counts"].astype(np.int64)
        require(core.same(episode["states"], trace["packets"]) and core.same(episode["actions"], trace["actions"])
                and entry.digest(episode["initial_native_integration"]) == reset["integration_sha256"]
                and episode["scene"].item() == reset["scene_sha256"] and episode["goal"].tolist() == root["goal"]
                and len(counts) == account["completed_holds"] and 0 < counts[-1] <= HOLD and counts.sum() == charged
                and core.same(np.r_[0, counts.cumsum()[:-1]], trace["starts"])
                and np.isfinite(episode["environment_rewards"]).all() and not episode["end_flags"][:-1].any()
                and episode["end_flags"][-1].tolist() == flags[-1, :3].tolist(), "cold_complete_episode")
        if resume is not None:
            require(core.same(episode["next_states"][DECISION], resume["packet"])
                    and all(core.same(episode[key][DECISION + 1], resume[key]) for key in entry.HISTORY)
                    and entry.north.archive_hold_digest(episode, DECISION, resume["integration"])
                    == trace["digests"][DECISION].tobytes().hex(), "cold_live_hold_digest")
    progress = terminal_progress(poses, root["goal"]) if charged and np.isfinite(poses).all() else None
    return dict(job, attempted=True, outcome=outcome, physics=charged, breakdown=breakdown,
                failure=failure, fork_verified=fork is not None, handback_verified=resume is not None,
                terminal_during_intervention=outcome in ("collision", "arrival", "timeout") and FORK < charged <= RESUME,
                progress=progress), fork


def audit_pair(auth, root, contexts, role, logic, guard):
    _, actor, _ = core.load_models(logic, auth)
    audited = [audit_arm(auth, root, context, role, actor, logic.L.torch, guard) for context in contexts]
    arms, forks = zip(*audited, strict=True)
    if all(fork is not None for fork in forks):
        require(all(core.same(value, forks[1][key]) for key, value in forks[0].items()
                    if key != "executed_command"), "cold_paired_fork")
    charged = sum(row["physics"] for row in arms)
    require(charged <= auth["max_physics"] and sum(row["attempted"] for row in arms) <= auth["max_native"],
            "cold_pair_budget")
    rescue_signs = [row["kind"] for row in arms if row["outcome"] == "arrival"]
    complete = all(row["outcome"] in ("arrival", "collision", "timeout") for row in arms)
    interpretation = ("rescued" if rescue_signs else "not_rescued") if complete else "incomplete_pair"
    return dict(state="EAST_SIGNED_STEER_AUDITED", nominal_archived_collision_step=16_211,
                arms=list(arms), interpretation=interpretation, rescue_signs=rescue_signs,
                native_physics_steps=charged, optimizer_steps=0)
