"""Audit only the two records saved before the T879 collection was censored."""

import argparse
import fcntl
import os
from pathlib import Path
import resource
import signal
import time
from unittest.mock import patch

import t879_exact_time_center_panel_admission_recovery as archived
from three_arm_backup import RECEIPT_STATE, sync


DOC = archived.DOC.with_name("t880_censored_center_archive_audit")
RUN = archived.RUN.with_name(DOC.name)
original = archived.original
supervisor = original.supervisor


def audit(auth):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    end = min(auth["stop_epoch"], time.time() + auth["audit_limit_s"])

    def guard():
        original.panel.prior.guarded(end)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("The censored archive audit cannot start native or optimization work")

    wrapper = original.panel
    prior = wrapper.prior
    assert sync.read(archived.DOC/"BACKUP_READBACK_RECEIPT.json")["state"] == RECEIPT_STATE
    execution = sync.read(archived.DOC/"EXECUTION.json")
    assert not execution["audit_pass"] and "audit" not in execution["roles"]
    assert execution["error"] == "No continuously isolated 30-second resource window"
    receipt = sync.read(archived.DOC/"RESTORE_INDEX.json")
    for row in receipt["members"]:
        assert sync.file_sha(prior.ROOT/row["path"]) == row["sha256"]
    contract = sync.read(archived.RUN/"INPUT_CONTRACT.json")
    collection = sync.read(archived.RUN/"COLLECTION.json")
    assert collection["reset_checks"] == collection["reset_attempted"] == list(wrapper.TASKS)
    assert collection["attempted"] == [0, 1, 2]
    assert sorted(path.name for path in archived.RUN.glob("episode_*.npz")) == ["episode_00.npz", "episode_01.npz"]
    assert not list(archived.RUN.glob("partial_*.npz"))
    panel, logic, _, factory = prior.study.modules()
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    assert factory.install(logic) == sync.read(archived.RUN/"RUNTIME_CONTRACT.json")
    torch = logic.L.torch
    logic.Native.start = logic.Native.collect = torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = forbid
    proposal = sync.read(original.finite.RUN/"main_result.json")
    with patch.multiple(wrapper.finite,RUN=original.finite.RUN):
        with patch.multiple(wrapper, RUN=archived.RUN, ARMS=("nominal",), REQUESTS=original.REQUESTS):
            actors, identity = wrapper.load_candidates(logic.L, auth, proposal, True)
            rows, missing, physics, _ = wrapper.read_panel(panel, logic, actors, contract, collection, guard)
    assert [row["task"] for row in rows] == list(wrapper.TASKS[:2])
    for row in missing:
        cap = contract["tasks"][row["task"]]["job"]["case"]["step_cap"]
        row["physical_steps_upper_bound"] = cap if row["attempted"] else 0
        row["terminal"] = "CENSORED_DURING_ATTEMPT" if row["attempted"] else "NOT_STARTED"
        if row["attempted"] and row["raw_sha256"] is None:
            row["charged_partial_steps"] = None
    upper = physics + sum(row["physical_steps_upper_bound"] for row in missing)
    for row in receipt["members"]:
        assert sync.file_sha(prior.ROOT/row["path"]) == row["sha256"]
    guard()
    return dict(state="CENSORED_CENTER_ARCHIVE_AUDITED", rows=rows, missing=missing, candidate=identity,
                joint_decision=None, historical_physics_lower=physics, historical_physics_upper=upper,
                native_physics_steps=0,optimizer_steps=0,
                duration_contract=dict(native=0,physics=0,commands=0,archived_records=len(rows)),
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


def supervise(auth):
    supervisor.DOC,supervisor.RUN,supervisor.ENTRY = DOC,RUN,Path(__file__).resolve()
    supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
    supervisor.PAUSE_ON_OVERLAP = True
    with (RUN.parent/"dinner_model.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        RUN.mkdir()
        progress = dict(state="ADMISSION",supervisor_pid=os.getpid(),roles={},
                        native_physics_steps=0,optimizer_steps=0)
        signal.signal(signal.SIGTERM,supervisor.on_stop)
        try:
            cap = auth["max_file_bytes"]
            resource.setrlimit(resource.RLIMIT_FSIZE,(cap,cap))
            progress["runs_bytes_before"] = supervisor.verify_admission(auth)
            supervisor.save("PROGRESS.json",progress)
            progress["scout_seconds"] = supervisor.scout()
            outcome = supervisor.run_once("audit",progress,auth["stop_epoch"],auth["audit_limit_s"],
                                          "audit_result.json")
            assert outcome["elapsed_seconds"] <= auth["audit_limit_s"]
            progress.update(state="INDEPENDENT_AUDIT_PASS",scientific_state=outcome["state"])
        except BaseException as exc:
            progress.update(state="INCOMPLETE",error=str(exc))
            raise
        finally:
            progress["exit_epoch"] = time.time()
            supervisor.save("PROGRESS.json",progress)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--supervise",action="store_true")
    modes.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervise(auth)
    else:
        sync.save(RUN/"audit_result.json",audit(auth))
