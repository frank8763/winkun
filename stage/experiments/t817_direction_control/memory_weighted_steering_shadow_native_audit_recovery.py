"""Reconstruct the audited summary without replaying the two finished trajectories."""

import argparse
from pathlib import Path
from unittest.mock import patch

import memory_weighted_steering_shadow_native as original


DOC = original.DOC.with_name("steering_shadow_native_audit_recovery")
RUN = original.RUN.with_name(DOC.name)
SUPERVISOR = original.SUPERVISOR
VERIFY = original.core.verify_episode


def verify_fixed_fork(record, actor, identity, row, weight):
    assert weight == 1.
    return VERIFY(record, actor, identity, dict(row, fork_decision=0), weight)


def solve(auth):
    original.core.read(original.DOC / "EXECUTION.json")
    original.collect = original.core.forbid
    with patch.object(original.core, "verify_episode", verify_fixed_fork):
        result = original.solve(auth, audit=True)
    assert result["native"] == 2 and result["optimizer_steps"] == 0
    for index, row in enumerate(result["rows"]):
        assert row["file_sha256"] == auth["native_archives"][index]["sha256"]
    result["archived_native_physics_steps"] = result.pop("native_physics_steps")
    result["archived_native"] = result.pop("native")
    result["archived_native_commands"] = result.pop("native_commands")
    return dict(result, native=0, native_physics_steps=0, native_commands=0,
                state="STEERING_SHADOW_NATIVE_ARCHIVES_INDEPENDENTLY_VERIFIED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = original.core.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        original.core.write(RUN / f"{role}_result.json", solve(auth))
