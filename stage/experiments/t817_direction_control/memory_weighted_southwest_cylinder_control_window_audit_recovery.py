"""Reuse the archived main result and independently check the fixed near-cylinder window."""

import argparse
from pathlib import Path
import time

import memory_weighted_southwest_cylinder_control_window as original


core = original.core
DOC = core.DOC / "southwest_cylinder_control_window_audit_recovery"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def prior_main(auth):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    source = original.DOC
    execution = core.read(source/"EXECUTION.json")
    receipt = core.read(source/"BACKUP_READBACK_RECEIPT.json")
    assert execution["error"] == "AUDIT_TIME_LIMIT" and execution["roles"]["main"]["returncode"] == 0
    assert receipt["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    assert core.sha((source/"RESTORE_INDEX.json").read_bytes()) == receipt["restore_index"]["sha256"]
    path = original.RUN/"main_result.json"
    rows = core.read(source/"RESTORE_INDEX.json")["members"]
    matched, = (row for row in rows if row["path"] == str(path.relative_to(core.ROOT)))
    assert core.sha(path.read_bytes()) == matched["sha256"]
    result = core.read(path)
    assert result["state"] == "SOUTHWEST_CYLINDER_CONTROL_WINDOW_MEASURED"
    assert result["native"] == result["native_physics_steps"] == result["model_calls"] == result["optimizer_steps"] == 0
    return dict(result, elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        result = original.verify(auth, True) if args.audit else prior_main(auth)
        core.write(RUN/f"{role}_result.json", result)
