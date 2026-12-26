"""Cold reconstruction of all eight steering corrections and the final handback."""

from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_12100_eight_hold as entry
import memory_weighted_east_extension_12100_signed_steer_audit as geometry
import memory_weighted_east_extension_13900_signed_steer_audit as prior

core, cycle, require = entry.core, entry.cycle, entry.require
D, H, FORK, R = entry.DECISION, entry.HOLD, entry.FORK, entry.RESUME_DECISION
base_ledger = prior.audit_ledger


def audit_commands(trace, context, actor, torch, boundaries, first, guard):
    packets, actions, starts, digests = (trace[k] for k in ("packets", "actions", "starts", "digests"))
    count = len(actions)
    require(packets.shape == (count, 120) and packets.dtype == np.float32 and np.isfinite(packets).all()
            and actions.shape == (count, 2) and actions.dtype == np.float32 and np.isfinite(actions).all()
            and np.abs(actions).max(initial=0.) <= 1 and core.same(starts, np.arange(count, dtype=np.int64)*H)
            and digests.ndim == 2 and digests.shape[1] == 32 and digests.dtype == np.uint8, "cold_trace")
    require(core.same(packets[1:, 117:119], actions[:-1]) and (packets[1:, 119] == np.float32(1.)).all(),
            "cold_actual_action_history")
    source, original = context["source"], context["source"]["trace"]
    for key, limit in (("packets", D + 1), ("actions", D), ("digests", D)):
        value = trace[key][:limit]
        require(core.same(value, original[key][:len(value)]), f"cold_prefix:{key}")
    if first is not None:
        require(core.same(first["qpos"], source["first_qpos"]) and core.same(first["flags"], source["first_flags"])
                and len(digests) > D and digests[D].tobytes().hex() == entry.FIRST_DIGEST, "cold_first_hold_physics")
    require(not any(i < D or i > min(count, R) for i in boundaries), "cold_boundary_range")
    require(all(i in boundaries for i in range(D, min(count, R+1))), "cold_dispatched_boundary")
    require(count <= D+1 or first is not None, "cold_first_hold_gate")

    sequence = packets
    if count in boundaries:
        sequence = np.vstack((packets, boundaries[count]["packet"]))
    hidden = None
    with torch.inference_mode():
        for i, packet in enumerate(sequence):
            guard()
            before = hidden
            proposal, hidden = entry.short.direct_proposal(actor, torch, packet, hidden)
            if D <= i <= R:
                state = boundaries[i]
                entry.short.check_integral(state, i*H)
                require(state["decision"].item() == i and state["previous_count"].item() == H
                        and core.same(state["packet"], packet) and core.same(state["hidden_before"], before.numpy())
                        and core.same(state["hidden"], hidden.numpy()) and core.same(state["original_command"], proposal)
                        and core.same(state["previous"], actions[i-1])
                        and core.same(state["previous_digest"], digests[i-1]), f"cold_policy_boundary:{i}")
                if i == D:
                    entry.compare_boundary(state, source["positive_fork"], entry.LIVE+("original_command","hidden"),
                                           "cold_fork_archive")
                    require(entry.digest(state["executed_command"]) == entry.FIRST_COMMAND_SHA, "cold_first_command")
                if i == D+1:
                    require(first is not None, "cold_missing_first_hold")
                    entry.compare_boundary(state, source["positive_resume"], entry.LIVE+("hidden",),
                                           "cold_first_hold_archive")
                    require(core.same(proposal, source["positive_resume"]["autonomous_command"]),
                            "cold_first_hold_proposal")
                command = proposal.copy()
                if i < R:
                    command[1] = np.float32(min(1., max(-1., float(proposal[1]) + .03)))
                else:
                    require(core.same(state["autonomous_command"], command), "cold_unadjusted_handback")
                require(core.same(state["executed_command"], command), f"cold_execution_rule:{i}")
            else:
                command = proposal
            if i < count:
                require(core.same(command, actions[i]), f"cold_actual_dispatch:{i}")


def audit_ledger(account, trace, fork, resume, charged):
    with patch.multiple(prior, FORK=FORK, RESUME=entry.RESUME):
        counts = base_ledger(account, trace, fork, resume, charged)
    counts["intervention"] = min(max(charged-FORK, 0), entry.HOLDS*H)
    require(sum(counts.values()) == charged, "cold_eight_hold_budget")
    return counts


def read_boundaries(folder):
    names = {D:"fork.npz",R:"resume.npz"} | {i:f"hold_{i}.npz" for i in range(D+1,R)}
    return {i: entry.pair.load_npz(folder/name) for i,name in names.items() if (folder/name).exists()}


def audit_pair(auth, root, contexts, role, logic, guard):
    context, = contexts
    folder = entry.RUN / context["id"]
    boundaries = read_boundaries(folder)
    first = entry.pair.load_npz(folder/"first_hold.npz") if (folder/"first_hold.npz").exists() else None
    _, actor, _ = core.load_models(logic, auth)
    torch = logic.L.torch
    def checked_ledger(account, trace, fork, resume):
        return audit_ledger(account, trace, fork, resume, account["physics"])

    def checked_commands(trace, live_context, model, tensor, fork, resume, guard):
        audit_commands(trace, live_context, model, tensor, boundaries, first, guard)

    # The shared outer audit checks the final completed hold at decision 128.
    with patch.multiple(prior, entry=entry, DECISION=R-1, FORK=FORK, RESUME=entry.RESUME,
                        audit_ledger=checked_ledger, audit_commands=checked_commands):
        arm, _ = prior.audit_arm(auth, role, root, context, actor, torch, guard)

    if arm["physics"]:
        trace = entry.pair.load_npz(folder/"commands.npz")
        pose_log = entry.pair.load_npz(folder/"physics.npz")
        wheel_log = np.fromfile(folder/"wheel_qpos.f64", dtype="<f8").reshape(-1, 6)
        sparse = pose_log["poses"].T
        full = np.column_stack((sparse[:, :7], wheel_log, sparse[:, 7:])).astype("<f8", copy=False)
        for index, state in boundaries.items():
            require(core.same(state["integration"][1:21], full[index*H-1]), f"cold_pose_identity:{index}")
        if first is not None:
            require(core.same(first["qpos"],full[FORK:entry.FIRST_END])
                    and core.same(first["flags"],pose_log["flags"][FORK:entry.FIRST_END]), "cold_first_hold_telemetry")
        ep_path = folder/"episode.npz"
        if ep_path.is_file():
            episode = entry.pair.load_npz(ep_path)
            for index,state in boundaries.items():
                require(entry.north.archive_hold_digest(episode,index-1,state["integration"])
                        == trace["digests"][index-1].tobytes().hex(), f"cold_measured_hold:{index}")

    with patch.multiple(geometry, entry=entry, geometry=entry.short_recovery.restored_cylinder_masks):
        arm["post9"] = geometry.audit_geometry(folder, arm, root, guard)
    result = entry.cycle.read(entry.short_recovery.WORK/"main_result.json")
    baseline = next(row["post9"] for row in result["arms"] if row["kind"]=="positive")
    matched_delta = {}
    for y in ("0.3", "0.33"):
        this = arm["post9"].get("stations",{}).get(y)
        control = baseline["stations"][y]
        values = [row["after"]["gap_to_post9_m"][geom] if row else None
                  for row in (this,control) for geom in ("23","27")]
        matched_delta[y] = round(min(values[:2])-min(values[2:]),9) if all(v is not None for v in values) else None
    pass_step = arm["post9"].get("full_vehicle_downstream_step")
    # The native guard stops at the first bad physics tick, so a valid earlier
    # passage can also be reported for a later collision, timeout or censoring.
    safe_pass = pass_step if pass_step is not None and (
        pass_step < arm["physics"] or arm["outcome"] in ("arrival", "timeout")) else None
    outcome = arm["outcome"]
    require(arm["physics"] <= auth["max_physics"], "single_arm_budget")
    status = "rescued" if outcome == "arrival" else "not_rescued" if outcome in ("collision","timeout") else "incomplete"
    return dict(state="EIGHT_HOLD_AUDITED", arms=[arm], interpretation=status,
                first_hold_reproduced=first is not None, matching_clearance_delta_m=matched_delta,
                safe_pass_step=safe_pass, pass_during_intervention=safe_pass is not None and safe_pass <= entry.RESUME,
                arrival_after_handback=outcome == "arrival" and arm["physics"] > entry.RESUME,
                archived_horizontal_clearance=geometry.compare_archives(root),
                native_physics_steps=arm["physics"], optimizer_steps=0)
