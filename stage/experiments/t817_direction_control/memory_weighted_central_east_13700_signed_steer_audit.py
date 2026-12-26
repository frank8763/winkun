"""Cold reconstruction of the central three-box forks, step ledgers and outcomes."""

from unittest.mock import patch

import numpy as np

import memory_weighted_central_east_13700_signed_steer as entry
import memory_weighted_south_rect8_15300_signed_steer_audit as late


def audit_commands(trace, context, actor, torch, fork, resume, guard):
    with patch.multiple(late, entry=entry, D=entry.DECISION):
        late.audit_commands(trace, context, actor, torch, fork, resume, guard)


def audit_ledger(account, trace, fork, resume, charged):
    with patch.multiple(late, entry=entry, D=entry.DECISION):
        return late.audit_ledger(account, trace, fork, resume, charged)


base_approach = late.approach


def approach(poses, goal):
    result = base_approach(poses, goal)
    if len(poses) <= entry.RESUME:
        result["outward_steps_after_handback"] = None
    else:
        relative = np.asarray(goal) - poses[entry.RESUME - 1:, :2]
        distance = np.hypot(relative[:, 0], relative[:, 1])
        outward = np.flatnonzero(np.diff(distance) > 0)
        result["outward_steps_after_handback"] = dict(
            count=len(outward), first_step=entry.RESUME + 1 + int(outward[0]) if len(outward) else None)
    return result


def audit_pair(auth, root, contexts, role, logic, guard):
    for context in contexts:
        folder = entry.RUN / context["id"]
        if folder.is_dir() and not (folder / "OPEN_FAILURE.json").exists():
            entry.require(entry.cycle.file_sha(folder / "CONSTRUCTION.json") == context["source"]["construction_sha256"],
                          "cold_central_construction")
    with patch.multiple(late, entry=entry, D=entry.DECISION, approach=approach):
        result = late.audit_pair(auth, root, contexts, role, logic, guard)
    result["state"] = "CENTRAL_EAST_13700_SIGNED_STEER_AUDITED"
    return result
