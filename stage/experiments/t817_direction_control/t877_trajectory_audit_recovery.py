"""Independently reproduce the archived T876 figure after its censored audit."""

import argparse
import fcntl
import os
from pathlib import Path
import resource
import signal
import time

import t876_trajectory_title_layout_repair as original
from three_arm_backup import RECEIPT_STATE, sync


DOC = original.DOC.with_name("t877_trajectory_audit_recovery")
RUN = original.RUN.with_name(DOC.name)
supervisor = original.supervisor


def compare(auth):
    assert sync.read(original.DOC / "BACKUP_READBACK_RECEIPT.json")["state"] == RECEIPT_STATE
    failure = sync.read(original.RUN / "PROGRESS.json")
    assert failure["state"] == "INCOMPLETE"
    assert failure["roles"]["main"]["returncode"] == 0
    assert failure["roles"]["audit"]["resource_pauses"]
    assert not (original.RUN / "audit_result.json").exists()
    original_run = original.RUN
    expected = sync.read(original_run / "main_result.json")

    original.RUN = RUN
    result = original.solve(auth, audit=True)
    timing_keys = {"elapsed_seconds", "isolation_sampled_seconds"}
    assert {k: v for k, v in result.items() if k not in timing_keys} == {
        k: v for k, v in expected.items() if k not in timing_keys
    }
    for extension, metadata in result["files"].items():
        saved = original_run / f"main_trajectories.{extension}"
        audited = RUN / f"audit_trajectories.{extension}"
        assert saved.read_bytes() == audited.read_bytes()
        assert sync.file_sha(saved) == metadata["sha256"]
    assert sync.file_sha(original.original.RUN / "main_separation.png") == auth["separation_png_sha256"]
    return dict(result, byte_identical=True)


def supervise(auth):
    supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
    supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
    supervisor.PAUSE_ON_OVERLAP = True
    with (RUN.parent / "dinner_model.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        RUN.mkdir()
        progress = dict(state="ADMISSION", roles={}, supervisor_pid=os.getpid(),
                        native_physics_steps=0, optimizer_steps=0)
        signal.signal(signal.SIGTERM, supervisor.on_stop)
        try:
            cap = auth["max_file_bytes"]
            resource.setrlimit(resource.RLIMIT_FSIZE, (cap, cap))
            progress["runs_bytes_before"] = supervisor.verify_admission(auth)
            supervisor.save("PROGRESS.json", progress)
            progress["scout_seconds"] = supervisor.scout()
            audited = supervisor.run_once("audit", progress, auth["stop_epoch"],
                                          auth["audit_limit_s"], "audit_result.json")
            assert audited["byte_identical"] and audited["elapsed_seconds"] <= auth["audit_limit_s"]
            progress.update(state="INDEPENDENT_AUDIT_PASS", scientific_state=audited["state"])
        except BaseException as exc:
            progress.update(state="INCOMPLETE", error=str(exc))
            raise
        finally:
            progress["exit_epoch"] = time.time()
            supervisor.save("PROGRESS.json", progress)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    role = parser.add_mutually_exclusive_group(required=True)
    role.add_argument("--supervise", action="store_true")
    role.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        supervise(auth)
    else:
        sync.save(RUN / "audit_result.json", compare(auth))
