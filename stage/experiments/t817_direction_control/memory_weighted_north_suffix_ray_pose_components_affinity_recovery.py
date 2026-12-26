"""Use the unchanged ray comparison after a pre-computation affinity rejection."""

import argparse
import os
from pathlib import Path
import time
from unittest.mock import patch

import memory_weighted_north_suffix_ray_pose_components as original


DOC = original.DOC.with_name(original.DOC.name + "_affinity_recovery")
RUN = original.RUN.with_name(DOC.name)
CORE, SUPERVISOR = original.CORE, original.SUPERVISOR


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    arguments = parser.parse_args()
    auth = CORE.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if arguments.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        with patch.object(SUPERVISOR, "run_once", original.prior.supervise_role):
            SUPERVISOR.main()
    else:
        role = "audit" if arguments.audit else "main"
        progress = CORE.read(RUN / "PROGRESS.json")
        gate = progress["role_isolation"][role]
        assert progress["supervisor_pid"] == os.getppid() and os.sched_getaffinity(0) == {14}
        assert gate["sampled_seconds"] >= 30 and auth["start_epoch"] <= gate["end_epoch"] < auth["stop_epoch"]
        isolated = gate["sampled_seconds"]
        if any(SUPERVISOR.overlapping_pids().values()):
            isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
        CORE.write(RUN / f"{role}_result.json", original.solve(auth, role, isolated))
