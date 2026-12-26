"""Reconcile the already-audited northwest T501/T786 endpoint gap."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import memory_weighted_vehicle_envelope as runner

core = runner.core
DOC = runner.DOC.with_name("northwest_gap_reconcile")
RUN = runner.RUN.with_name(DOC.name)


def solve(auth, role):
    status = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == status["supervisor_pid"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    guard = runner.front.make_guard(status["roles_deadline_epoch"] - 4, audit=True)
    source = core.read(core.ROOT / auth["source_result"])
    donor = core.read(core.ROOT / auth["source_authorization"])
    execution = core.read(core.ROOT / auth["source_execution"])
    guard()
    assert source["state"] == "NORTHWEST_TRAINING_ROOT_WHOLE_EPISODE_ENDPOINT"
    assert source["task"] == donor["task"] == "train_weight_new_northwest"
    assert source["archived_t786"]["safe"] and source["archived_t786"]["reached"]
    assert source["t501"]["safe"] and source["t501"]["reached"]
    assert not source["reverse_qualification"]
    assert source["native_physics_steps"] == source["t501"]["physics"]
    assert source["optimizer_steps"] == 0 and execution["state"] == "INDEPENDENT_AUDIT_PASS"
    guard()
    return dict(
        state="STAGE_NORTHWEST_GAP_RECONCILED",
        task=source["task"],
        t786=source["archived_t786"],
        t501=source["t501"],
        first_change=source["first_change"],
        changed_rows=source["changed_rows"],
        reverse_qualification=False,
        source_execution_state=execution["state"],
        native_initializations=0, native=0, native_physics_steps=0,
        model_calls=0, sampling_calls=0, optimizer_steps=0, acceptance=0,
    )


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
