"""Widen audited per-hold counts before adding them to the native clock."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

import memory_weighted_endpoint_progress_timing as original


DOC = original.DOC.with_name(original.DOC.name + "_integer_recovery")
RUN = original.RUN.with_name(DOC.name)
CORE = original.core
SUPERVISOR = original.SUPERVISOR
read_original = original.read_arm


def read_wide_counts(payload, identity, endpoint, weight):
    arm, clock, terminal = read_original(payload, identity, endpoint, weight)
    counts = arm["native_counts"].astype(np.int64)
    assert np.array_equal(counts, arm["native_counts"])
    assert np.array_equal(np.cumsum(counts), clock)
    return dict(arm, native_counts=counts), clock, terminal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = CORE.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        with patch.object(SUPERVISOR, "run_once", original.supervise_role):
            SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        stored = CORE.read(RUN/"PROGRESS.json")
        gate = stored["role_isolation"][role]
        assert stored["supervisor_pid"] == os.getppid()
        assert gate["sampled_seconds"] >= 30 and auth["start_epoch"] <= gate["end_epoch"] < auth["stop_epoch"]
        seconds = gate["sampled_seconds"]
        if any(SUPERVISOR.overlapping_pids().values()):
            seconds = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
        with patch.object(original, "read_arm", read_wide_counts):
            answer = original.solve(auth, role, seconds)
        CORE.write(RUN/f"{role}_result.json", answer)
