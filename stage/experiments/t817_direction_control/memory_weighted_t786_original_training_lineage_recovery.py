"""Read empty historical missing-record lists as zero in the locked audit."""

import argparse
import os
from pathlib import Path
import time
from unittest.mock import patch

import memory_weighted_t786_original_training_lineage as original


DOC = original.DOC.with_name(original.DOC.name + "_recovery")
RUN = original.RUN.with_name(DOC.name)
ROOT, SUPERVISOR, SYNC = original.ROOT, original.supervisor, original.sync


def solve(auth, role, isolated):
    historical_summaries = {ROOT / auth["files"][f"{mode}_{role}"]
                            for mode in ("wide_nominal", "narrow_nominal", "wide_sampled")}
    read = SYNC.read

    def read_summary(path):
        result = read(path)
        if path in historical_summaries:
            assert result["missing"] == []
            return dict(result, missing=0)
        return result

    with patch.object(SYNC, "read", read_summary):
        return original.solve(auth, role, isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    arguments = parser.parse_args()
    auth = SYNC.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if arguments.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        with patch.object(SUPERVISOR, "run_once", original.supervise_role):
            SUPERVISOR.main()
    else:
        role = "audit" if arguments.audit else "main"
        progress = SYNC.read(RUN / "PROGRESS.json")
        gate = progress["role_isolation"][role]
        assert progress["supervisor_pid"] == os.getppid() and os.sched_getaffinity(0) == {14}
        assert gate["sampled_seconds"] >= 30 and auth["start_epoch"] <= gate["end_epoch"] < auth["stop_epoch"]
        isolated = gate["sampled_seconds"]
        if any(SUPERVISOR.overlapping_pids().values()):
            isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
        SYNC.save(RUN / f"{role}_result.json", solve(auth, role, isolated))
