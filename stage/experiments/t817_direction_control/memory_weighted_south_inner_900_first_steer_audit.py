"""Offline audit of the first-steer runner's actions, boundaries and step ledger."""

import numpy as np

import memory_weighted_south_inner_900_first_steer as entry


core, cycle, pair, prior = entry.core, entry.cycle, entry.pair, entry.prior
require = entry.require
CAP, HOLD, DECISION = entry.CAP, entry.HOLD, entry.DECISION
FORK_STEP, RESUME_STEP = entry.FORK_STEP, entry.RESUME_STEP


def audit_commands(trace, context, actor, torch, boundary, resume, guard):
    """Recompute the policy directly and check the one exception to its execution."""
    packets, actions, starts, digests = (trace[name] for name in ("packets", "actions", "starts", "digests"))
    count = len(actions)
    prefix = min(count, DECISION)
    source = context["source"]["trace"]
    require(packets.shape == (count, 120) and packets.dtype == np.float32 and np.isfinite(packets).all()
            and actions.shape == (count, 2) and actions.dtype == np.float32 and np.isfinite(actions).all()
            and np.abs(actions).max(initial=0) <= 1 and core.same(starts, np.arange(count, dtype=np.int64)*HOLD)
            and digests.ndim == 2 and digests.shape[1] == 32 and digests.dtype == np.uint8, "trace_contract")
    require(core.same(packets[1:, 117:119], actions[:-1])
            and (count < 2 or (packets[1:, 119] == np.float32(1)).all()), "trace_actual_previous")
    require(core.same(packets[:prefix], source["packets"][:prefix])
            and core.same(actions[:prefix], source["actions"][:prefix])
            and core.same(digests[:prefix], source["digests"][:min(prefix, len(digests))]), "archived_prefix")
    if count > DECISION:
        require(boundary is not None and core.same(packets[DECISION], source["packets"][DECISION])
                and core.same(actions[DECISION], context["replacement"]), "trace_intervention")
    if count > DECISION + 1:
        require(resume is not None and core.same(packets[DECISION+1], resume["packet"])
                and core.same(actions[DECISION+1], resume["autonomous_command"]), "trace_resume")

    expected = context["expected"]
    proposal_packets = packets
    if count == DECISION and boundary is not None:
        proposal_packets = np.vstack((packets, boundary["packet"]))
    if count == DECISION + 1 and resume is not None:
        proposal_packets = np.vstack((packets, resume["packet"]))
    hidden = None
    with torch.inference_mode():
        for index, packet in enumerate(proposal_packets):
            guard()
            before = None if hidden is None else hidden.numpy().copy()
            normalized = actor.normalized(torch.from_numpy(packet[None]))
            encoded, hidden = actor.core(actor.encoder(normalized)[None], hidden)
            location = actor.location(encoded[0], normalized)[0].numpy()
            command = location.clip(-1, 1).astype(np.float32)
            if index < DECISION:
                require(core.same(location, source["locations"][index]), f"prefix_actor:{index}")
                if index == DECISION-1:
                    require(core.same(command, source["actions"][index]), "decision_8_original")
            elif index == DECISION:
                require(core.same(packet, boundary["packet"]) and core.same(before, boundary["hidden_before"])
                        and core.same(hidden.numpy(), boundary["hidden"])
                        and core.same(boundary["integration"], context["snapshot"]["integration"])
                        and entry.digest(boundary["integration"]) == expected["integration_sha256"]
                        and core.same(command, boundary["original_command"])
                        and core.same(command, source["actions"][index])
                        and entry.digest(command) == expected["original_command_sha256"], "cold_900_state_and_proposal")
                replacement = boundary["replacement_command"]
                require(core.same(replacement, context["replacement"])
                        and core.same(replacement[:1], command[:1])
                        and not core.same(replacement[1:], command[1:])
                        and entry.digest(replacement) == expected["replacement_command_sha256"], "cold_900_replacement")
            else:
                if index == DECISION + 1:
                    require(core.same(before, resume["hidden_before"]) and core.same(hidden.numpy(), resume["hidden"])
                            and entry.digest(before) == expected["hidden_after_packet_9_sha256"]
                            and core.same(command, resume["autonomous_command"])
                            and core.same(resume["previous"], context["replacement"])
                            and resume["previous_count"].item() == HOLD
                            and core.same(packet[117:], np.r_[context["replacement"], np.float32(1.)])
                            and abs(resume["clock_s"].item() - RESUME_STEP*.002) < 1e-8
                            and resume["integration"].shape == (203,) and np.isfinite(resume["integration"]).all()
                            and resume["integration"][0] == resume["clock_s"].item(), "cold_1000_state_and_proposal")
                if index < count:
                    require(core.same(command, actions[index]), f"autonomous_actor:{index}")


def terminal_progress(poses, goal):
    """Interpolate target bearing at the first inward crossings."""
    dx, dy = (np.asarray(goal) - poses[:, :2]).T
    w, x, y, z = poses[:, 3:7].T
    yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    bearing = np.arctan2(np.sin(np.arctan2(dy, dx)-yaw), np.cos(np.arctan2(dy, dx)-yaw))
    distance = np.hypot(dx, dy)
    angles = np.abs(np.rad2deg(bearing))
    crossings = {}
    for radius in (.65, .50, .25):
        indices = np.flatnonzero((distance[:-1] > radius) & (distance[1:] <= radius))
        point = None
        if len(indices):
            i = int(indices[0])
            frac = (distance[i]-radius)/(distance[i]-distance[i+1])
            delta = np.arctan2(np.sin(bearing[i+1]-bearing[i]), np.cos(bearing[i+1]-bearing[i]))
            angle = bearing[i] + frac*delta
            point = dict(step=round(i+1+float(frac), 8), abs_bearing_deg=round(abs(float(np.rad2deg(
                np.arctan2(np.sin(angle), np.cos(angle))))), 6))
        crossings[f"{radius:.2f}"] = point
    near = np.flatnonzero(distance <= .65)
    first = int(near[0]) if len(near) else len(distance)
    turn = np.flatnonzero(angles[first:] >= 90)
    retreat = np.flatnonzero(distance[first:] - np.minimum.accumulate(distance[first:]) >= .15)
    closest = int(np.argmin(distance))
    return dict(inward_crossings=crossings,
                first_90=dict(step=first+int(turn[0])+1, distance_m=round(float(distance[first+turn[0]]), 8)) if len(turn) else None,
                retreat_step=first+int(retreat[0])+1 if len(retreat) else None,
                closest=dict(step=closest+1, distance_m=round(float(distance[closest]), 8)))


def check_account(account, trace, boundary, resume, charged):
    count = len(trace["actions"])
    completed = len(trace["digests"])
    require(0 <= charged <= CAP and account["physics"] == charged
            and account["completed_holds"] == completed
            and completed <= count <= completed+1, "physics_and_hold_ledger")
    if count:
        require(0 <= charged - (count-1)*HOLD <= min(HOLD, CAP-(count-1)*HOLD)
                and (completed == count or charged <= completed*HOLD+HOLD), "hold_step_budget")
    else:
        require(charged == 0, "no_command_physics")
    require((charged <= FORK_STEP or boundary is not None) and (charged <= RESUME_STEP or resume is not None)
            and (boundary is None or charged >= FORK_STEP)
            and (resume is None or charged >= RESUME_STEP and boundary is not None), "verified_boundary_ledger")
    return dict(replay=min(charged, FORK_STEP), intervention=min(max(charged-FORK_STEP, 0), HOLD),
                autonomous=max(charged-RESUME_STEP, 0))


def audit_arm(auth, role, root, context, logic, actor, folder, guard):
    job = entry.crossover.job_for(context["arm"])
    if not folder.exists():
        return dict(job, attempted=False, outcome="missing", physics=0)
    reset = context["source"]["reset"]
    require(cycle.read(folder / "ATTEMPT.json") == dict(job, policy=actor.phash(), reset=reset), "attempt_identity")
    if (folder / "OPEN_FAILURE.json").exists():
        return dict(job, attempted=True, outcome="missing", physics=0, failure=cycle.read(folder / "OPEN_FAILURE.json"))

    account = cycle.read(folder / "ACCOUNT.json")
    trace, phys = (pair.load_npz(folder/name) for name in ("commands.npz", "physics.npz"))
    boundary, resume = (pair.load_npz(path) if path.exists() else None
                        for path in (folder/"fork.npz", folder/"resume.npz"))
    charged = account["physics"]
    require(0 <= charged <= CAP and (folder/"PHYSICS_COUNT.u8").read_bytes() == b"\x01"*charged, "step_ledger_bytes")
    breakdown = check_account(account, trace, boundary, resume, charged)
    audit_commands(trace, context, actor, logic.L.torch, boundary, resume, guard)
    if boundary is not None:
        entry.crossover.check_boundary(boundary, context["source"], context["arm"], context["expected"])

    poses, flags = phys["poses"].T, phys["flags"]
    require(poses.shape == (charged, len(prior.extended.POSTURE)) and flags.shape == (charged, 4)
            and (flags <= 1).all() and not flags[:-1].any(), "physics_telemetry")
    home, domain, field = prior.domain(auth, role, root)
    event = None
    for step, (pose, mark) in enumerate(zip(poses, flags, strict=True), 1):
        if step % 128 == 0:
            guard()
        event = prior.extended.check_row(np.asarray([step, step*.002, *pose, *mark]), home, domain, field, role == "audit")
        require(step == charged or not prior.extended.inadmissible(event), "earliest_physics_stop")
    failure = account["failure"]
    require(event == account["last_step"], "last_physics_event")
    outcome = entry.replay.outcome(event)
    if failure is not None:
        outcome = outcome if failure["kind"] == "AdministrativeStop" else "missing"
        require(not (folder/"episode.npz").exists(), "incomplete_episode")
    else:
        require(outcome in ("arrival", "collision", "timeout") and flags[-1, :3].sum() == 1
                and (outcome != "timeout" or charged == CAP), "terminal_identity")
        if outcome == "arrival":
            require(np.linalg.norm(poses[-1, :2]-root["goal"]) <= .2, "arrival_radius")
        episode = pair.load_npz(folder/"episode.npz")
        counts = episode["native_counts"].astype(np.int64)
        require(core.same(episode["states"], trace["packets"]) and core.same(episode["actions"], trace["actions"])
                and entry.digest(episode["initial_native_integration"]) == reset["integration_sha256"]
                and episode["scene"].item() == reset["scene_sha256"] and episode["goal"].tolist() == root["goal"]
                and len(counts) == account["completed_holds"] and 0 < counts[-1] <= HOLD and counts.sum() == charged
                and core.same(np.r_[0, counts.cumsum()[:-1]], trace["starts"])
                and np.isfinite(episode["environment_rewards"]).all() and not episode["end_flags"][:-1].any()
                and episode["end_flags"][-1].tolist() == flags[-1, :3].tolist(), "complete_episode")
        if resume is not None:
            hold = DECISION
            require(core.same(episode["next_states"][hold], resume["packet"])
                    and all(core.same(episode[name][hold+1], resume[name]) for name in entry.crossover.HISTORY)
                    and entry.native.archive_hold_digest(episode, hold, resume["integration"])
                    == trace["digests"][hold].tobytes().hex(), "completed_intervention_digest")
    return dict(job, attempted=True, outcome=outcome, physics=charged, breakdown=breakdown, failure=failure,
                intervention_verified=boundary is not None, resume_verified=resume is not None,
                terminal_progress=terminal_progress(poses, root["goal"]) if charged and np.isfinite(poses).all() else None)


def audit_pair(auth, role, root, contexts, logic, backbone, run, guard):
    arms = []
    for context in contexts:
        guard()
        actor = entry.crossover.actor_for(logic, context["source"], context["expected"]["policy_sha256"], backbone)
        arms.append(audit_arm(auth, role, root, context, logic, actor, run/f"arm_{context['arm']['arm']}", guard))
    physics = sum(arm["physics"] for arm in arms)
    require(physics <= auth["max_physics"] and sum(arm["attempted"] for arm in arms) <= auth["max_native"],
            "pair_budget")
    outcomes = tuple(arm["outcome"] for arm in arms)
    interpretation = "incomplete_pair"
    if all(value in ("arrival", "collision", "timeout") for value in outcomes):
        arrived = tuple(value == "arrival" for value in outcomes)
        interpretation = {(True, False): "both_flip", (False, True): "neither_flips"}.get(arrived, "one_flips")
    return dict(state="FIRST_STEER_AUDITED", arms=arms, interpretation=interpretation,
                native_physics_steps=physics, optimizer_steps=0)
