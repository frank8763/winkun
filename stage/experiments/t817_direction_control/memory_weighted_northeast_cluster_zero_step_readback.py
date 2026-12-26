"""Audit the saved zero-step results without repeating native initialization."""

import argparse
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import memory_weighted_northeast_cluster_full_clearance as full


CORE = full.CORE
SUPERVISOR = full.SUPERVISOR
DOC = full.DOC.with_name("northeast_cluster_zero_step_readback")
RUN = full.RUN.with_name(DOC.name)


def solve(auth, role, isolated):
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]) - 5
    guard = full.PRIOR.make_guard(deadline, audit=True)
    sync = full.diagnostic.sync
    files = {key: CORE.ROOT / path for key, path in auth["files"].items()}
    index = full.diagnostic.verified_index(files["index"], files["receipt"])
    for key in ("main", "audit", "execution"):
        path = files[key]
        assert index[str(path.relative_to(CORE.ROOT))] == sync.file_sha(path)
    execution = CORE.read(files["execution"])
    assert execution["error"] == "MAIN_AUDIT_MISMATCH" and execution["registered_identities_exited"]
    assert execution["native_physics_steps"] == execution["optimizer_steps"] == 0
    assert set(execution["roles"]) == {"main", "audit"}
    assert all(row["exited"] and row["returncode"] == 0 for row in execution["roles"].values())
    values = {}
    records = {}
    for key in ("main", "audit"):
        guard()
        result = CORE.read(files[key])
        assert result["native_initializations"] == 1 and result["state"] == "NORTHEAST_CLUSTER_ZERO_STEP_AUDITED"
        assert all(result[k] == 0 for k in ("native", "native_physics_steps", "model_calls", "sampling_calls",
                                             "optimizer_steps", "acceptance"))
        assert result["body"]["minimum_obstacle"] != "arena_boundary"
        for clock in ("elapsed_seconds", "isolation_sampled_seconds"):
            del result[clock]
        value = result["body"]["clearances_m"]["arena_boundary"]
        assert math.isfinite(value)
        values[key] = value
        result["body"]["clearances_m"]["arena_boundary"] = math.floor(value * 1e8) / 1e8
        records[key] = result
    assert abs(values["main"] - values["audit"]) <= 1e-10
    assert records["main"] == records["audit"]
    guard()
    return dict(state="NORTHEAST_ZERO_STEP_READBACK_AUDITED", original=records[role],
                original_arena_bound_m=values, prior_native_initializations=2, native_initializations=0, native=0,
                native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    arguments = parser.parse_args()
    auth = CORE.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if arguments.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        with patch.object(SUPERVISOR, "run_once", full.PRIOR.supervise_role):
            SUPERVISOR.main()
    else:
        role = "audit" if arguments.audit else "main"
        progress = CORE.read(RUN/"PROGRESS.json")
        gate = progress["role_isolation"][role]
        assert progress["supervisor_pid"] == os.getppid() and os.sched_getaffinity(0) == {14}
        assert gate["sampled_seconds"] >= 30 and auth["start_epoch"] <= gate["end_epoch"] < auth["stop_epoch"]
        isolated = gate["sampled_seconds"]
        if any(SUPERVISOR.overlapping_pids().values()):
            isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
        CORE.write(RUN/f"{role}_result.json", solve(auth, role, isolated))
