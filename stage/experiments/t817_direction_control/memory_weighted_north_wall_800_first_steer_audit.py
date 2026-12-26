"""Cold reconstruction of north-wall commands, accounting and paired endpoints."""

import numpy as np

import memory_weighted_north_wall_800_first_steer as entry
import memory_weighted_stochastic_suffix_8hold as geometry
from memory_weighted_south_inner_900_first_steer_audit import terminal_progress


core, cycle, require = entry.core, entry.cycle, entry.require
DECISION, HOLD, FORK, RESUME, CAP = entry.DECISION, entry.HOLD, entry.FORK, entry.RESUME, entry.CAP


def audit_commands(trace, context, actor, torch, fork, resume, guard):
    packets, actions, starts, digests = (trace[k] for k in ("packets", "actions", "starts", "digests"))
    count = len(actions)
    require(packets.shape == (count, 120) and packets.dtype == np.float32 and np.isfinite(packets).all()
            and actions.shape == (count, 2) and actions.dtype == np.float32 and np.isfinite(actions).all()
            and np.abs(actions).max(initial=0) <= 1 and core.same(starts, np.arange(count, dtype=np.int64)*HOLD)
            and digests.ndim == 2 and digests.shape[1] == 32 and digests.dtype == np.uint8, "audit_trace_shape")
    require(core.same(packets[1:, 117:119], actions[:-1])
            and (packets[1:, 119] == np.float32(1.)).all(), "audit_actual_history")
    source, snapshot = context["source"], context["snapshot"]
    old = source["trace"]
    require(core.same(packets[:min(DECISION+1,count)], old["packets"][:min(DECISION+1,count)])
            and core.same(actions[:min(DECISION,count)], old["actions"][:min(DECISION,count)])
            and core.same(digests[:min(DECISION,len(digests))], old["digests"][:min(DECISION,len(digests))]),
            "audit_common_prefix")
    if fork is not None:
        entry.check_fork(fork, source, snapshot)
        require(core.same(fork["executed_command"], context["command"])
                and shared_digest(fork["executed_command"]) == context["command_sha256"], "audit_locked_execution")
    if count > DECISION:
        require(fork is not None and core.same(actions[DECISION], fork["executed_command"]), "audit_intervention")
    if count > DECISION+1:
        require(resume is not None and core.same(packets[DECISION+1], resume["packet"])
                and core.same(actions[DECISION+1], resume["autonomous_command"]), "audit_resume_execution")

    full_packets = packets
    if count == DECISION and fork is not None:
        full_packets = np.vstack((packets, fork["packet"]))
    if count == DECISION+1 and resume is not None:
        full_packets = np.vstack((packets, resume["packet"]))
    hidden = None
    with torch.inference_mode():
        for i, packet in enumerate(full_packets):
            guard()
            before = None if hidden is None else hidden.numpy().copy()
            normalized = actor.normalized(torch.from_numpy(packet[None]))
            encoded, hidden = actor.core(actor.encoder(normalized)[None], hidden)
            command = actor.location(encoded[0], normalized)[0].numpy().clip(-1, 1).astype(np.float32)
            if i == DECISION:
                require(core.same(packet, fork["packet"]) and core.same(before, fork["hidden_before"])
                        and core.same(hidden.numpy(), fork["hidden"]) and core.same(fork["hidden"], snapshot["hidden"])
                        and core.same(command, fork["original_command"])
                        and core.same(command, snapshot["old_command"]), "audit_fork_policy")
                continue
            if i == DECISION+1:
                integral = resume["integration"]
                require(core.same(before, resume["hidden_before"]) and core.same(before, snapshot["hidden"])
                        and core.same(hidden.numpy(), resume["hidden"])
                        and core.same(command, resume["autonomous_command"])
                        and core.same(resume["previous"], context["command"])
                        and core.same(packet[117:], np.r_[context["command"], np.float32(1.)])
                        and resume["previous_count"].item() == HOLD and integral.shape == (203,)
                        and np.isfinite(integral).all() and integral[0] == resume["clock_s"].item()
                        and abs(integral[0]-RESUME*.002) < 1e-8, "audit_resume_policy")
                if context["arm"] == 1:
                    require(core.same(packet, old["packets"][i]) and core.same(digests[i-1], old["digests"][i-1]),
                            "audit_nominal_resume_reference")
            if i < count:
                require(core.same(command, actions[i]), f"audit_frozen_policy:{i}")


shared_digest = entry.shared.digest


def check_account(account, trace, fork, resume):
    charged, count, complete = account["physics"], len(trace["actions"]), len(trace["digests"])
    require(0 <= charged <= CAP and account["completed_holds"] == complete
            and complete <= count <= complete+1, "account_hold_count")
    require((count == 0 and charged == 0)
            or (count > 0 and 0 <= charged-(count-1)*HOLD <= min(HOLD,CAP-(count-1)*HOLD)), "account_hold_budget")
    require((charged <= FORK or fork is not None) and (charged <= RESUME or resume is not None)
            and (fork is None or charged >= FORK) and (resume is None or charged >= RESUME and fork is not None),
            "account_gate_dispatches")
    return dict(replay=min(charged,FORK), intervention=min(max(charged-FORK,0),HOLD), autonomous=max(charged-RESUME,0))


def wall_progress(auth, role, poses):
    steps = np.arange(1,len(poses)+1)
    full = geometry.north_wall(auth, role, np.column_stack((steps, steps*.002, poses)))
    indices = np.flatnonzero((poses[:-1,0]>0.) & (poses[1:,0]<=0.))
    full["axis_crossing"] = None
    if len(indices):
        i = int(indices[0])
        fraction = poses[i,0]/(poses[i,0]-poses[i+1,0])
        y = poses[i,1]+fraction*(poses[i+1,1]-poses[i,1])
        full["axis_crossing"] = dict(step=round(i+1+float(fraction),8), north_of_tip_m=round(float(y)-5.,7))
    return full


def audit_arm(auth, role, root, context, actor, torch, guard):
    job = entry.job(context["arm"])
    folder = entry.RUN / job["id"]
    if not folder.exists():
        return dict(job, attempted=False, outcome="missing", physics=0)
    source = context["source"]
    require(cycle.read(folder/"ATTEMPT.json") == dict(job, policy=actor.phash(), reset=source["reset"]), "attempt_identity")
    if (folder/"OPEN_FAILURE.json").is_file():
        return dict(job, attempted=True, outcome="missing", physics=0, failure=cycle.read(folder/"OPEN_FAILURE.json"))
    account = cycle.read(folder/"ACCOUNT.json")
    trace, physical = (entry.pair.load_npz(folder/name) for name in ("commands.npz","physics.npz"))
    fork, resume = (entry.pair.load_npz(file) if file.exists() else None for file in (folder/"fork.npz",folder/"resume.npz"))
    charged = account["physics"]
    require(0 <= charged <= CAP and (folder/"PHYSICS_COUNT.u8").read_bytes() == b"\x01"*charged, "step_ledger")
    breakdown = check_account(account, trace, fork, resume)
    audit_commands(trace, context, actor, torch, fork, resume, guard)
    poses, flags = physical["poses"].T, physical["flags"]
    extended = entry.prior.extended
    require(poses.shape == (charged,len(extended.POSTURE)) and flags.shape == (charged,4)
            and (flags <= 1).all() and not flags[:-1].any(), "physics_trace")
    home, height, field = entry.prior.domain(auth,role,root)
    event = None
    for step,(pose,mark) in enumerate(zip(poses,flags,strict=True),1):
        if step % 128 == 0:
            guard()
        event = extended.check_row(np.asarray([step,step*.002,*pose,*mark]),home,height,field,role=="audit")
        require(step == charged or not extended.inadmissible(event), "first_physics_stop")
    require(event == account["last_step"], "recorded_terminal")
    failure = account["failure"]
    outcome = entry.replay.outcome(event)
    nominal_match = False
    if failure is not None:
        outcome = outcome if failure["kind"] == "AdministrativeStop" else "missing"
        require(not (folder/"episode.npz").exists(), "recorded_partial")
    else:
        require(outcome in ("arrival","collision","timeout") and flags[-1,:3].sum() == 1
                and (outcome != "timeout" or charged == CAP), "native_terminal")
        if outcome == "arrival":
            require(np.linalg.norm(poses[-1,:2]-root["goal"]) <= .2, "arrival_distance")
        episode = entry.pair.load_npz(folder/"episode.npz")
        counts = episode["native_counts"].astype(np.int64)
        require(core.same(episode["states"],trace["packets"]) and core.same(episode["actions"],trace["actions"])
                and shared_digest(episode["initial_native_integration"]) == source["reset"]["integration_sha256"]
                and episode["scene"].item() == source["reset"]["scene_sha256"] and episode["goal"].tolist() == root["goal"]
                and len(counts) == account["completed_holds"] and 0 < counts[-1] <= HOLD and counts.sum() == charged
                and core.same(np.r_[0,counts.cumsum()[:-1]],trace["starts"])
                and np.isfinite(episode["environment_rewards"]).all() and not episode["end_flags"][:-1].any()
                and episode["end_flags"][-1].tolist() == flags[-1,:3].tolist(), "complete_episode_account")
        if resume is not None:
            require(core.same(episode["next_states"][DECISION],resume["packet"])
                    and all(core.same(episode[k][DECISION+1],resume[k]) for k in entry.HISTORY)
                    and entry.north.archive_hold_digest(episode,DECISION,resume["integration"])
                    == trace["digests"][DECISION].tobytes().hex(), "independent_live_hold_digest")
        if context["arm"] == 1:
            original = source["episode"]
            nominal_match = (charged == 17_358 and outcome == "collision"
                             and core.same(trace["digests"],original["hold_hash"])
                             and all(core.same(episode[k],original[k]) for k in (
                                 "states","actions","native_counts","end_flags","final_native_integration")))
    progress = None
    if charged and np.isfinite(poses).all():
        progress = terminal_progress(poses, root["goal"]) | wall_progress(auth, role, poses)
    return dict(job, attempted=True, outcome=outcome, physics=charged, breakdown=breakdown, failure=failure,
                intervention_verified=fork is not None, resume_verified=resume is not None,
                nominal_archive_match=nominal_match if context["arm"] == 1 else None, progress=progress)


def audit_pair(auth, root, contexts, role, logic, guard):
    _, actor, _ = core.load_models(logic, auth)
    arms = [audit_arm(auth, role, root, context, actor, logic.L.torch, guard) for context in contexts]
    charged = sum(row["physics"] for row in arms)
    require(charged <= auth["max_physics"] and sum(row["attempted"] for row in arms) <= auth["max_native"], "pair_budget")
    interpretation = "incomplete_pair"
    if arms[0]["nominal_archive_match"] and arms[1]["outcome"] in ("arrival","collision","timeout"):
        interpretation = "rescued" if arms[1]["outcome"] == "arrival" else "not_rescued"
    return dict(state="NORTH_FIRST_STEER_AUDITED", arms=arms, interpretation=interpretation,
                native_physics_steps=charged, optimizer_steps=0)
