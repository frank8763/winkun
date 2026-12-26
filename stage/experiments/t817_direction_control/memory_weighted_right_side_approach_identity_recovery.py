"""Supply the missing process-ID module for one separately registered zero-step recovery."""

import argparse
import os
from pathlib import Path

import memory_weighted_right_side_approach_identity as original


core = original.core
DOC = original.DOC.with_name("right_side_approach_identity_recovery")
RUN = original.RUN.with_name(DOC.name)
SUPERVISOR = original.SUPERVISOR


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        assert core.read(original.DOC / "EXECUTION.json")["state"] == "INCOMPLETE"
        assert not (original.RUN / "main_result.json").exists()
        assert not (original.RUN / "audit_result.json").exists()
        original.os = os
        original.RUN = RUN
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", original.solve(auth, args.audit))
