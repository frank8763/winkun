"""Resume the fixed command-support screen following a pre-computation admission failure."""

import argparse
from pathlib import Path

import memory_weighted_command_support as screen


DOC = screen.DOC.with_name("command_support_admission_recovery")
RUN = screen.RUN.with_name(DOC.name)
SUPERVISOR = screen.SUPERVISOR


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = screen.core.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        screen.core.write(RUN / f"{role}_result.json", screen.solve(auth, args.audit))
