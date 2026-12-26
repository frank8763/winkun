"""Cold verification of the late south-rectangle fork and terminal approach."""

from unittest.mock import patch

import numpy as np

import memory_weighted_south_rect8_11800_signed_steer_audit as earlier
import memory_weighted_south_rect8_15300_signed_steer as entry

core, require = entry.core, entry.require
D, H, CAP = entry.DECISION, entry.HOLD, entry.CAP
base_commands = earlier.audit_commands


def audit_commands(trace, context, actor, torch, fork, resume, guard):
    with patch.multiple(earlier, entry=entry, D=D):
        base_commands(trace, context, actor, torch, fork, resume, guard)
    if fork is not None:
        require(core.same(fork["integration"][entry.POSE_IN_INTEGRAL], context["source"]["fork_pose"]),
                "cold_fork_archived_pose")


def audit_ledger(account, trace, fork, resume, charged):
    with patch.multiple(earlier, entry=entry, D=D):
        return earlier.audit_ledger(account, trace, fork, resume, charged)


def approach(poses, goal):
    """Report the agreed late approach measurements from retained per-step poses."""
    relative = np.asarray(goal) - poses[:, :2]
    distance = np.hypot(relative[:, 0], relative[:, 1])
    w, x, y, z = poses[:, 3:7].T
    yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    angle = np.arctan2(relative[:, 1], relative[:, 0]) - yaw
    bearing = np.arctan2(np.sin(angle), np.cos(angle))
    result = {"checkpoints": {}, "inward_crossings": {}}
    for label, step in (("fork", entry.FORK), ("hold_end", entry.RESUME),
                        ("first_autonomous_step", entry.RESUME+1), ("terminal_sample", len(poses))):
        result["checkpoints"][label] = None if step > len(poses) else dict(
            step=step, xy_m=poses[step-1, :2].tolist(), yaw_deg=float(np.rad2deg(yaw[step-1])),
            distance_m=float(distance[step-1]), target_bearing_deg=float(np.rad2deg(bearing[step-1])))
    for radius in (.22, .20):
        indices = np.flatnonzero((distance[:-1] > radius) & (distance[1:] <= radius))
        witness = None
        if len(indices):
            left = int(indices[0])
            drop = distance[left] - distance[left+1]
            fraction = (distance[left] - radius) / drop
            delta = bearing[left+1] - bearing[left]
            value = bearing[left] + fraction * np.arctan2(np.sin(delta), np.cos(delta))
            physical_step = left + 2
            if physical_step <= entry.FORK:
                phase = "prefix"
            elif physical_step <= entry.RESUME:
                phase = "intervention"
            else:
                phase = "autonomous"
            witness = dict(steps=[left+1, physical_step], step=left+1+float(fraction), phase=phase,
                           target_bearing_deg=float(np.rad2deg(np.arctan2(np.sin(value), np.cos(value)))),
                           radial_speed_m_per_s=float(drop/.002))
        result["inward_crossings"][f"{radius:.2f}"] = witness
    return result


def audit_pair(auth, root, contexts, role, logic, guard):
    with patch.multiple(earlier, entry=entry, D=D, audit_commands=audit_commands):
        result = earlier.audit_pair(auth, root, contexts, role, logic, guard)
    if not result["pair_complete"]:
        result["interpretation"] = "incomplete_pair"
    for arm in result["arms"]:
        if not arm["physics"]:
            continue
        folder = entry.RUN / arm["id"]
        poses = entry.pair.load_npz(folder / "physics.npz")["poses"].T
        if np.isfinite(poses).all():
            arm["late_approach"] = approach(poses, root["goal"])
            trace = entry.pair.load_npz(folder / "commands.npz")
            starts = trace["starts"]
            for point in arm["late_approach"]["checkpoints"].values():
                if point is None:
                    continue
                # A boundary sample is the state after the completed physical step.
                # Report the command that governed that step, and the next dispatch if present.
                covering = np.searchsorted(starts, point["step"], side="left") - 1
                if covering >= 0:
                    point["executed_command_hex"] = trace["actions"][covering].tobytes().hex()
                if covering+1 < len(starts) and starts[covering+1] == point["step"]:
                    point["next_command_hex"] = trace["actions"][covering+1].tobytes().hex()
    result["state"] = "SOUTH_RECT8_15300_SIGNED_STEER_AUDITED"
    return result
