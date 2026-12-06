"""Independently audit the T885 read-only result after a resource cutoff."""

import argparse
import fcntl
import os
from pathlib import Path
import resource
import signal
import time

from three_arm_backup import RECEIPT_STATE, sync
import t885_off_axis_training_trace_comparison as original


DOC = original.DOC.with_name("t885_off_axis_training_trace_audit_recovery")
RUN = original.RUN.with_name(DOC.name)
supervisor = original.supervisor


def solve(auth):
    failure = sync.read(original.RUN/"PROGRESS.json")
    assert failure["state"] == "INCOMPLETE"
    assert failure["roles"]["main"]["returncode"] == 0
    assert failure["roles"]["audit"]["resource_pauses"]
    assert not (original.RUN/"audit_result.json").exists()
    assert sync.read(original.DOC/"BACKUP_READBACK_RECEIPT.json")["state"] == RECEIPT_STATE
    main = sync.read(original.RUN/"main_result.json")
    result = original.solve(auth)
    timing = {"elapsed_seconds","isolation_sampled_seconds"}
    assert {key:value for key,value in result.items() if key not in timing} == {
        key:value for key,value in main.items() if key not in timing
    }
    return dict(result,reproduced_original_main=True)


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
            result = supervisor.run_once("audit",progress,auth["stop_epoch"],auth["audit_limit_s"],
                                         "audit_result.json")
            assert result["elapsed_seconds"] <= auth["audit_limit_s"]
            assert result["reproduced_original_main"]
            progress.update(state="INDEPENDENT_AUDIT_PASS",scientific_state=result["state"])
        except BaseException as exc:
            progress.update(state="INCOMPLETE",error=str(exc))
            raise
        finally:
            progress["exit_epoch"] = time.time()
            supervisor.save("PROGRESS.json",progress)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervise(auth)
    else:
        sync.save(RUN/"audit_result.json",solve(auth))
