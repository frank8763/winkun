"""Cold reconstruction of both dispatch gates, physical ledger and native outcomes."""

from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_13900_signed_steer_audit as ledger
import memory_weighted_south_rect8_11800_signed_steer as entry
from memory_weighted_south_inner_900_first_steer_audit import terminal_progress

core, cycle, require = entry.core, entry.cycle, entry.require
D, H, CAP = entry.DECISION, entry.HOLD, entry.CAP


def audit_command(proposal, sign):
    drive, steer = map(float, proposal)
    delta = -.03 if sign == "negative" else .03
    return np.asarray([drive, min(1., max(-1., steer + delta))], dtype="<f4")


def audit_commands(trace, context, actor, torch, fork, resume, guard):
    packets, actions, starts, digests = (trace[key] for key in ("packets", "actions", "starts", "digests"))
    count = len(actions)
    require(packets.shape == (count, 120) and packets.dtype == np.float32 and np.isfinite(packets).all()
            and actions.shape == (count, 2) and actions.dtype == np.float32 and np.isfinite(actions).all()
            and (np.abs(actions) <= 1.).all() and core.same(starts, np.arange(count, dtype=np.int64) * H)
            and digests.ndim == 2 and digests.shape[1] == 32 and digests.dtype == np.uint8,
            "cold_trace_shape")
    require(core.same(packets[1:, 117:119], actions[:-1]) and (packets[1:, 119] == np.float32(1.)).all(),
            "cold_actual_previous_history")
    source, policy, sign = (context[key] for key in ("source", "policy", "kind"))
    old = source["trace"]
    for key, limit in (("packets", D + 1), ("actions", D), ("digests", D)):
        actual = trace[key][:limit]
        require(core.same(actual, old[key][:len(actual)]), f"cold_prefix_{key}")
    nominal = old["actions"][D]
    replacement = audit_command(nominal, sign)
    require(nominal.tobytes().hex() == entry.NOMINAL_HEX and replacement.tobytes().hex() == entry.SIGNED_HEX[sign],
            "cold_signed_bytes")
    if fork is not None:
        entry.check_integral(fork, entry.FORK)
        require(len(digests) >= D and core.same(fork["packet"], old["packets"][D])
                and core.same(fork["previous"], old["actions"][D - 1])
                and all(core.same(fork[key], source["episode"][key][D]) for key in entry.HISTORY)
                and entry.north.archive_hold_digest(source["episode"], D - 1, fork["integration"])
                == digests[D - 1].tobytes().hex() == entry.PREFIX_DIGEST,
                "cold_fork_native_state")
        require(core.same(fork["executed_command"], replacement), "cold_fork_command")
    if count > D:
        require(fork is not None and core.same(packets[D], fork["packet"])
                and core.same(actions[D], replacement), "cold_fork_dispatch")
    if resume is not None:
        entry.check_integral(resume, entry.RESUME)
        require(fork is not None and len(digests) > D and resume["previous_count"].item() == H
                and core.same(resume["previous"], replacement)
                and core.same(resume["packet"][117:], np.r_[replacement, np.float32(1.)])
                and core.same(resume["previous_digest"], digests[D]), "cold_resume_previous")
    if count > D + 1:
        require(resume is not None and core.same(packets[D + 1], resume["packet"])
                and core.same(actions[D + 1], resume["autonomous_command"]), "cold_resume_dispatch")

    all_packets = packets
    if count == D and fork is not None:
        all_packets = np.vstack((packets, fork["packet"]))
    if count == D + 1 and resume is not None:
        all_packets = np.vstack((packets, resume["packet"]))
    hidden = None
    with torch.inference_mode():
        for index, packet in enumerate(all_packets):
            guard()
            before = hidden
            command, hidden = entry.direct_proposal(actor, torch, packet, hidden)
            if index == D:
                require(core.same(command, nominal) and core.same(command, fork["original_command"])
                        and core.same(before.numpy(), fork["hidden_before"])
                        and core.same(hidden.numpy(), fork["hidden"])
                        and entry.digest(before.numpy()) == policy["hidden_before_sha256"]
                        and entry.digest(hidden.numpy()) == policy["hidden_after_sha256"], "cold_fork_policy")
                continue
            if index == D + 1:
                require(core.same(command, resume["autonomous_command"])
                        and core.same(before.numpy(), resume["hidden_before"])
                        and core.same(hidden.numpy(), resume["hidden"]), "cold_resume_policy")
            if index < count:
                require(core.same(command, actions[index]), f"cold_policy_command:{index}")


def audit_ledger(account, trace, fork, resume, charged):
    with patch.multiple(ledger, CAP=CAP, HOLD=H, FORK=entry.FORK, RESUME=entry.RESUME):
        return ledger.audit_ledger(account, trace, fork, resume, charged)


def audit_episode(path, root, reset, trace, flags, charged, resume):
    episode = entry.pair.load_npz(path)
    counts = episode["native_counts"].astype(np.int64)
    require(core.same(episode["states"], trace["packets"]) and core.same(episode["actions"], trace["actions"])
            and core.same(episode["next_states"][:-1], episode["states"][1:])
            and entry.digest(episode["initial_native_integration"]) == reset["integration_sha256"]
            and episode["scene"].item() == reset["scene_sha256"] and episode["goal"].tolist() == root["goal"]
            and len(counts) == len(trace["digests"]) and (counts[:-1] == H).all()
            and 0 < counts[-1] <= H and counts.sum() == charged
            and core.same(np.r_[0, counts.cumsum()[:-1]], trace["starts"])
            and np.isfinite(episode["environment_rewards"]).all() and not episode["end_flags"][:-1].any()
            and episode["end_flags"][-1].tolist() == flags[-1, :3].tolist(), "cold_complete_episode")
    if resume is not None:
        require(core.same(episode["next_states"][D], resume["packet"])
                and all(core.same(episode[key][D + 1], resume[key]) for key in entry.HISTORY)
                and entry.north.archive_hold_digest(episode, D, resume["integration"])
                == trace["digests"][D].tobytes().hex(), "cold_live_hold_digest")


def audit_arm(auth, root, context, role, actor, torch, guard):
    job = entry.job(context["arm"])
    folder = entry.RUN / job["id"]
    if not folder.is_dir():
        return dict(job, attempted=False, outcome="missing", physics=0), None
    reset = context["source"]["reset"]
    require(cycle.read(folder / "ATTEMPT.json") == dict(job, policy=actor.phash(), reset=reset), "cold_attempt")
    failed_open = folder / "OPEN_FAILURE.json"
    if failed_open.exists():
        return dict(job, attempted=True, outcome="missing", physics=0, failure=cycle.read(failed_open)), None

    account = cycle.read(folder / "ACCOUNT.json")
    trace, telemetry = (entry.pair.load_npz(folder / name) for name in ("commands.npz", "physics.npz"))
    fork, resume = (entry.pair.load_npz(path) if path.is_file() else None
                    for path in (folder / "fork.npz", folder / "resume.npz"))
    ticks = (folder / "PHYSICS_COUNT.u8").read_bytes()
    require(ticks == b"\x01" * len(ticks), "cold_charged_ticks")
    charged = len(ticks)
    breakdown = audit_ledger(account, trace, fork, resume, charged)
    audit_commands(trace, context, actor, torch, fork, resume, guard)
    poses, flags = telemetry["poses"].T, telemetry["flags"]
    require(poses.shape == (charged, len(entry.endpoint.POSTURE)) and flags.shape == (charged, 4)
            and flags.dtype == np.uint8 and (flags <= 1).all() and not flags[:-1].any(), "cold_telemetry")
    home, height, field = entry.shared.prior.domain(auth, role, root)
    event = None
    for step, (pose, mark) in enumerate(zip(poses, flags, strict=True), 1):
        if step % 128 == 0:
            guard()
        event = entry.endpoint.check_row(np.r_[step, step*.002, pose, mark], home, height, field, role == "audit")
        require(step == charged or not entry.endpoint.inadmissible(event), "cold_first_inadmissible_step")
    require(event == account["last_step"], "cold_last_event")
    outcome = entry.replay.outcome(event)
    complete, failure = folder / "episode.npz", account["failure"]
    if failure is not None:
        require(not complete.exists(), "cold_partial_episode")
        outcome = outcome if failure["kind"] == "AdministrativeStop" else "missing"
    else:
        require(outcome in ("arrival", "collision", "timeout") and (outcome != "timeout" or charged == CAP),
                "cold_native_terminal")
        if outcome == "arrival":
            require(np.linalg.norm(poses[-1, :2] - root["goal"]) <= .2, "cold_arrival_radius")
        audit_episode(complete, root, reset, trace, flags, charged, resume)
    progress = terminal_progress(poses, root["goal"]) if charged and np.isfinite(poses).all() else None
    return dict(job, attempted=True, outcome=outcome, physics=charged, breakdown=breakdown, failure=failure,
                fork_verified=fork is not None, handback_verified=resume is not None,
                terminal_during_intervention=outcome in ("arrival", "collision", "timeout")
                and entry.FORK < charged <= entry.RESUME, progress=progress), fork


def audit_pair(auth, root, contexts, role, logic, guard):
    _, actor, _ = core.load_models(logic, auth)
    arms, forks = zip(*(audit_arm(auth, root, row, role, actor, logic.L.torch, guard) for row in contexts), strict=True)
    if all(fork is not None for fork in forks):
        require(all(core.same(value, forks[1][key]) for key, value in forks[0].items()
                    if key != "executed_command"), "cold_paired_fork")
    charged = sum(arm["physics"] for arm in arms)
    require(charged <= auth["max_physics"] and sum(arm["attempted"] for arm in arms) <= auth["max_native"],
            "cold_pair_budget")
    losses = [arm["kind"] for arm in arms if arm["outcome"] in ("collision", "timeout")]
    complete = all(arm["outcome"] in ("arrival", "collision", "timeout") for arm in arms)
    interpretation = "arrival_lost" if losses else "both_arrived" if complete else "incomplete_pair"
    return dict(state="SOUTH_RECT8_SIGNED_STEER_AUDITED", nominal_archived_arrival_step=entry.NOMINAL_STEPS,
                arms=list(arms), interpretation=interpretation, loss_signs=losses, pair_complete=complete,
                native_physics_steps=charged, optimizer_steps=0)
