"""Recover the archived north-wall comparison with role-specific isolation gates."""

import argparse
import os
from pathlib import Path
import time
from unittest.mock import patch

import memory_weighted_north_suffix_path_alignment as original


DOC = original.DOC.with_name(original.DOC.name + "_resource_recovery")
RUN = original.RUN.with_name(DOC.name)
CORE = original.core
SUPERVISOR = original.SUPERVISOR
run_role = SUPERVISOR.run_once
wait_for_isolation = SUPERVISOR.wait_for_clear_cores


def supervise_role(role, progress, deadline, work_limit, result_file):
    if role == "main":
        seconds = progress["scout_seconds"]
    else:
        latest = min(deadline-work_limit-30, time.time()+120)
        seconds = wait_for_isolation(latest)
    assert seconds >= 30
    progress.setdefault("role_isolation", {})[role] = dict(sampled_seconds=seconds, end_epoch=time.time())
    SUPERVISOR.save("PROGRESS.json", progress)
    return run_role(role, progress, deadline, work_limit, result_file)


def analysis(auth, role):
    progress = CORE.read(RUN / "PROGRESS.json")
    gate = progress["role_isolation"][role]
    assert progress["supervisor_pid"] == os.getppid()
    assert gate["sampled_seconds"] >= 30 and auth["start_epoch"] <= gate["end_epoch"] < auth["stop_epoch"]
    admitted = False

    def checked_isolation(deadline):
        nonlocal admitted
        if admitted:
            return wait_for_isolation(deadline)
        admitted = True
        if any(SUPERVISOR.overlapping_pids().values()):
            return wait_for_isolation(deadline)
        return gate["sampled_seconds"]

    with patch.object(SUPERVISOR, "wait_for_clear_cores", checked_isolation):
        result = original.solve(auth, role == "audit")
    CORE.write(RUN / f"{role}_result.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = CORE.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        with patch.object(SUPERVISOR, "run_once", supervise_role):
            SUPERVISOR.main()
    else:
        analysis(auth, "audit" if args.audit else "main")
