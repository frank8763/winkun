"""Independently audit the reduced hold, handback and archived geometry."""

from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_16000_reduced_steer as entry
import memory_weighted_east_extension_12100_signed_steer_audit as geometry
import memory_weighted_east_extension_13900_signed_steer_audit as prior


core, cycle, require = entry.core, entry.cycle, entry.require
D, H, R = entry.DECISION, entry.HOLD, entry.HAND_BACK
archived_geometry = geometry.geometry


def command_for(proposal, index):
    """Independent byte calculation used by the cold role."""
    if index != D and not 121 <= index < 129:
        return proposal.copy()
    drive, steer = map(float, proposal)
    bias = -.03 if index == D else .03
    return np.asarray([drive, min(1., max(-1., steer + bias))], dtype="<f4")


def audit_commands(trace, context, actor, torch, fork, resume, guard):
    packets, actions, starts, digests = (trace[key] for key in ("packets", "actions", "starts", "digests"))
    count = len(actions)
    require(packets.shape == (count, 120) and packets.dtype == np.float32 and np.isfinite(packets).all()
            and actions.shape == (count, 2) and actions.dtype == np.float32 and np.isfinite(actions).all()
            and np.abs(actions).max(initial=0.) <= 1 and core.same(starts, np.arange(count, dtype=np.int64)*H)
            and digests.ndim == 2 and digests.shape[1] == 32 and digests.dtype == np.uint8, "cold_trace")
    require(core.same(packets[1:, 117:119], actions[:-1]) and (packets[1:, 119] == np.float32(1.)).all(),
            "cold_actual_action_history")
    source, old = context["source"], context["source"]["trace"]
    for key, limit in (("packets", D + 1), ("actions", D), ("digests", D)):
        require(core.same(trace[key][:limit], old[key][:min(len(trace[key]), limit)]), f"cold_prefix:{key}")
    for index, state, prev in ((D, fork, old["actions"][D-1]), (R, resume, context["command"])):
        require(count <= index or state is not None, f"cold_dispatched_boundary:{index}")
        if state is None:
            continue
        entry.short.check_integral(state, index * H)
        require(state["decision"].item() == index and state["previous_count"].item() == H
                and count >= index and len(digests) >= index
                and core.same(state["previous"], prev)
                and core.same(state["packet"][117:], np.r_[prev, np.float32(1.)])
                and core.same(state["previous_digest"], digests[index-1]), f"cold_boundary:{index}")
    if fork is not None:
        require(core.same(fork["packet"], old["packets"][D])
                and core.same(fork["integration"][1:21], source["qpos"][entry.FORK-1])
                and all(core.same(fork[k], source["episode"][k][D]) for k in entry.HISTORY)
                and entry.north.archive_hold_digest(source["episode"], D-1, fork["integration"])
                == old["digests"][D-1].tobytes().hex(), "cold_fork_immutable")
    all_packets = np.vstack((packets, fork["packet"])) if count == D and fork is not None else packets
    if count == R and resume is not None:
        all_packets = np.vstack((packets, resume["packet"]))
    hidden = None
    with torch.inference_mode():
        for index, packet in enumerate(all_packets):
            guard()
            before = hidden
            proposal, hidden = entry.short.direct_proposal(actor, torch, packet, hidden)
            command = command_for(proposal, index)
            state = fork if index == D else resume if index == R else None
            if state is not None:
                require(core.same(packet, state["packet"]) and core.same(before.numpy(), state["hidden_before"])
                        and core.same(hidden.numpy(), state["hidden"])
                        and core.same(proposal, state["original_command"])
                        and core.same(command, state["executed_command"]), f"cold_boundary_policy:{index}")
                if index == D:
                    require(entry.digest(before.numpy()) == context["policy"]["hidden_before_sha256"]
                            and entry.digest(hidden.numpy()) == context["policy"]["hidden_after_sha256"]
                            and core.same(proposal, old["actions"][D]) and core.same(command, context["command"]),
                            "cold_locked_fork_policy")
                else:
                    require(core.same(command, state["autonomous_command"]), "cold_unmodified_handback")
            if index < count:
                require(core.same(command, actions[index]), f"cold_actual_dispatch:{index}")


def geometry_for_source(root, source):
    model, data, ids, target = archived_geometry(root)
    for post in root["posts"]:
        model.geom(post["name"]).conaffinity = 3
    require(entry.short.model_receipt(model, ids, root["posts"]) == source["wheel_model"], "archived_wheel_model")
    return model, data, ids, target


def checked_distances(model, data, ids, post, issues=None):
    """Reject invalid closest-point witnesses and violations of a geometric lower bound."""
    gaps = {}
    for gid in ids:
        witness = np.full(6, np.nan)
        distance = float(geometry.mujoco.mj_geomDistance(model, data, gid, post, 6., witness))
        delta = data.geom_xpos[post] - data.geom_xpos[gid]
        radius_bound = np.linalg.norm(delta) - model.geom_rbound[gid] - model.geom_rbound[post]
        reason = None
        if not np.isfinite(distance) or distance > 6.:
            reason = "invalid_distance"
        elif distance == 6.:
            reason = "query_cap"
        elif not abs(float(np.linalg.norm(witness[:3] - witness[3:])) - abs(distance)) < 2e-6:
            reason = "distance_witness_mismatch"
        elif distance < radius_bound - 2e-6:
            reason = "geometry_lower_bound"
        if reason is None and gid in (23, 27):
            angles = np.linspace(-np.pi, np.pi, 256, endpoint=False)
            normals = np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
            dots = normals @ data.geom_xmat[gid].reshape(3, 3)
            radii = model.geom_size[gid]
            if gid == 23:
                support = np.abs(dots) @ radii
            else:
                axis = np.clip(dots[:, 2], -1., 1.)
                support = np.abs(axis) * radii[1] + np.sqrt(1. - axis * axis) * radii[0]
            plane_bound = np.max(normals @ delta - support) - model.geom_size[post, 0]
            if distance < plane_bound - 2e-6:
                reason = "geometry_lower_bound"
        if reason is not None and issues is not None:
            issues[str(gid)] = reason
        gaps[str(gid)] = round(distance, 9) if reason is None else None
    return gaps


def audit_pair(auth, root, contexts, role, logic, guard):
    context, = contexts
    source = context["source"]
    _, actor, _ = core.load_models(logic, auth)
    short = entry.short
    # Reuse the charged-step and terminal audit with explicit argument names.
    with patch.multiple(prior, entry=entry, DECISION=D, FORK=entry.FORK, RESUME=entry.RESUME,
                        audit_commands=audit_commands):
        arm, _ = prior.audit_arm(auth=auth, root=root, context=context, role=role, actor=actor,
                                 torch=logic.L.torch, guard=guard)
    folder = entry.RUN / arm["id"]
    queried = []

    def distances(model, data, ids, post):
        issues = {}
        gaps = checked_distances(model, data, ids, post, issues)
        queried.append(issues)
        return gaps

    with patch.object(geometry, "geometry", lambda root: geometry_for_source(root, source)), patch.object(
            geometry, "distances", distances), patch.multiple(short, FORK=entry.FORK, RESUME=entry.RESUME):
        arm["post9"] = geometry.audit_geometry(folder, arm, root, guard)
    post = arm["post9"]
    samples = [row for row in post.get("checkpoints", {}).values() if row is not None]
    for section in post.get("stations", {}).values():
        if section is not None:
            samples.extend((section["before"], section["after"]))
    for row, issues in zip(samples, queried, strict=True):
        row["gap_query_issues"] = issues
    baseline = source["baseline"]["post9"]
    differences = {}
    for y in ("0.3", "0.33"):
        actual = post.get("stations", {}).get(y)
        reference = baseline["stations"][y]
        actual_gap = actual["after"]["gap_to_post9_m"] if actual else {}
        reference_gap = reference["after"]["gap_to_post9_m"]
        keys = ("23", "27")
        gaps = [actual_gap.get(gid) for gid in keys]
        old = [reference_gap[gid] for gid in keys]
        eligible = all(v is not None for v in [*gaps, *old])
        differences[y] = dict(state="comparable" if eligible else "missing",
                              reason=None if eligible else "section_not_reached" if not actual else "distance_query_failed",
                              per_geometry_issues=actual["after"]["gap_query_issues"] if actual else {},
                              delta_min_m=round(min(gaps)-min(old), 9) if eligible else None,
                              delta_by_geometry_m={gid: round(a-b, 9) if a is not None and b is not None else None
                                                   for gid, a, b in zip(keys, gaps, old, strict=True)})
    downstream = post.get("full_vehicle_downstream_step")
    safe_pass = None
    if downstream is not None and (downstream < arm["physics"] or arm["outcome"] in ("arrival", "timeout")):
        safe_pass = downstream
    require(int(arm["attempted"]) <= auth["max_native"] and arm["physics"] <= auth["max_physics"], "single_arm_budget")
    outcome = arm["outcome"]
    interpretation = "rescued" if outcome == "arrival" else "not_rescued" if outcome in ("collision", "timeout") else "incomplete"
    return dict(state="EAST_16000_AUDITED", arms=[arm], interpretation=interpretation,
                matching_clearance=differences, safe_pass_step=safe_pass,
                pass_during_intervention=safe_pass is not None and safe_pass <= entry.RESUME,
                arrival_after_handback=outcome == "arrival" and arm["physics"] > entry.RESUME,
                native_physics_steps=arm["physics"], optimizer_steps=0)
