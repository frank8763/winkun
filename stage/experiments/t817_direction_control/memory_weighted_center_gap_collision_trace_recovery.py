"""Resume the archived collision diagnostic in a separately bounded service."""

import argparse
from pathlib import Path

import memory_weighted_center_gap_collision_trace as original


LABEL = "center_gap_collision_trace_recovery"
DOC = original.DOC.with_name(LABEL)
RUN = original.RUN.with_name(LABEL)
SUPERVISOR = original.SUPERVISOR


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = original.core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        original.core.write(RUN / f"{role}_result.json", original.solve(auth, args.audit))
