"""Cold recheck only of the existing T824 main result after a resource pause."""

import argparse
import fcntl
import os
from pathlib import Path
import sys
import time

import supervise_model_validation as supervisor
import three_arm_driver as driver
from three_arm_backup import RECEIPT_STATE, sync
from t824_training_new_command_constraint import DOC, LABEL as ORIGINAL, ROOT, RUN, solve


LABEL = "t824-audit-recovery"
UNIT = "stage-t824-audit-recovery.service"
ENTRY = Path(__file__).resolve()


def paths(label):
    assert label == LABEL
    return DOC / label, RUN / label


def supervise(auth, doc, run):
    supervisor.DOC, supervisor.RUN, supervisor.ENTRY = doc, run, ENTRY
    supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
    supervisor.PAUSE_ON_OVERLAP = True
    with (RUN / "dinner_model.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.mkdir()
        progress = dict(state="ADMISSION", roles={}, supervisor_pid=os.getpid(),
                        native_physics_steps=0, optimizer_steps=0)
        try:
            assert os.sched_getaffinity(0) == {14}
            for path, expected in auth["inputs_sha256"].items():
                assert sync.file_sha(ROOT / path) == expected, path
            supervisor.save("PROGRESS.json", progress)
            progress["scout_seconds"] = supervisor.scout()
            result = supervisor.run_once("audit", progress, auth["stop_epoch"], auth["audit_limit_s"], "audit_result.json")
            main = sync.read(RUN / ORIGINAL / "main_result.json")
            timing = {"elapsed_seconds", "isolation_sampled_seconds"}
            assert {k:v for k,v in result.items() if k not in timing} == {k:v for k,v in main.items() if k not in timing}
            assert result["elapsed_seconds"] <= auth["audit_limit_s"]
            progress.update(state="INDEPENDENT_AUDIT_PASS", scientific_state=result["state"])
        except BaseException as exc:
            progress.update(state="INCOMPLETE", error=str(exc))
            raise
        finally:
            progress["exit_epoch"] = time.time()
            supervisor.save("PROGRESS.json", progress)


def drive(auth, doc, run):
    driver.paths = paths
    assert sync.read(DOC / ORIGINAL / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    assert sync.read(RUN / ORIGINAL / "PROGRESS.json")["state"] == "INCOMPLETE"
    assert sync.read(RUN / ORIGINAL / "main_result.json")["native_physics_steps"] == 0
    with (RUN / "driver.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not run.exists() and not (doc / "LAUNCH_INTENT.json").exists()
        remaining = int(auth["stop_epoch"] - time.time())
        assert remaining > 80
        sync.save(doc / "LAUNCH_INTENT.json", dict(unit=UNIT, epoch=time.time()))
        driver.call(["systemd-run", "--user", f"--unit={UNIT}", "-p", f"WorkingDirectory={ROOT}",
                     "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", "-p", "CPUQuota=100%",
                     "-p", "AllowedCPUs=14", "-p", "Nice=19", f"--property=RuntimeMaxSec={remaining}",
                     "/usr/bin/env", *driver.ENV, "taskset", "-c", "14", sys.executable, str(ENTRY), "--supervise"],
                    auth["outer_stop"], limit=15)
        passed = driver.closeout(LABEL, dict(all_stop=auth["outer_stop"]), auth)
        result = sync.read(RUN / ORIGINAL / "main_result.json") if passed else dict(state="INCOMPLETE")
        result["recovery_audit_pass"] = passed
        sync.save(DOC / "RESULTS.json", result)
        driver.git_publish([DOC / "RESULTS.json"], "Publish T824 cold recheck after resource pause", auth["outer_stop"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("drive", "supervise", "audit"):
        mode.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    doc, run = paths(LABEL)
    auth = sync.read(doc / "AUTHORIZATION.json")
    if args.drive:
        drive(auth, doc, run)
    elif args.supervise:
        supervise(auth, doc, run)
    else:
        sync.save(run / "audit_result.json", solve(auth, True))
