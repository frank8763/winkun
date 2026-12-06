"""Cold-audit only the complete T821 records from the interrupted pair."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

import supervise_model_validation as supervisor
import three_arm_driver as driver
from three_arm_backup import RECEIPT_STATE, sync
from t821_replay_history_closed_loop import ARMS, DOC, HISTORY_DOC, HISTORY_LABEL, HISTORY_RUN
from t821_replay_history_closed_loop import ORDER, ROOT, RUN, SOURCE, TASKS, guarded, load_source, study


ENTRY = Path(__file__).resolve()
LABEL = "t821-completed-traces-audit"
UNIT = "stage-t821-completed-traces-audit.service"
RECOVERY = "t821-history-entry-recovery"
ORIGINAL = "t821-history-closed-loop"


def paths(label):
    assert label == LABEL
    return DOC / label, RUN / label


def audit(auth):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s"])
    panel, logic, _, factory = study.modules()
    p, learner, torch = panel.P, logic.L, logic.L.torch
    from outcome_margin import copy_vector

    def forbid(*_args, **_kwargs):
        raise RuntimeError("The completed-trace audit cannot start native work or update parameters")

    logic.Native.start = logic.Native.collect = torch.Tensor.backward = torch.optim.Adam.step = forbid
    candidates = p.read(HISTORY_DOC / "RESULTS.json")["candidate"]
    actors = {}
    for arm in ARMS:
        _, actor, _ = load_source(learner, p, "block-3")
        entry = candidates[arm]
        file = p.checked(dict(path=str(HISTORY_RUN / HISTORY_LABEL / f"{arm}.npy"), sha256=entry["vector_sha256"]))
        copy_vector(torch, tuple(learner.M.L.variables(actor)), torch.from_numpy(np.load(file, allow_pickle=False)))
        assert actor.phash() == entry["policy_sha256"]
        actors[arm] = actor.requires_grad_(False)

    run = RUN / RECOVERY
    contract = p.read(SOURCE / "block-3/INPUT_CONTRACT.json")
    assert p.read(run / "INPUT_CONTRACT.json") == contract
    assert p.read(run / "RUNTIME_CONTRACT.json") == factory.install(logic)
    expected = [(task, arm) for task, arms in zip(TASKS, ORDER, strict=True) for arm in arms]
    complete = auth["completed_indices"]
    assert len(complete) == len(list(run.glob("completed_*.json")))
    rows = []
    for i in complete:
        guarded(deadline)
        task, arm = expected[i]
        actor = actors[arm]
        row = panel.read_episode(logic, actor, run / f"episode_{i:02d}.npz", task,
                                 contract["tasks"][task]["job"], record_slot=study.SLOT)
        row.update(arm=arm, policy_sha256=actor.phash())
        assert row == p.read(run / f"completed_{i:02d}.json")
        rows.append(row)
    missing = [dict(task=task, arm=arm) for i, (task, arm) in enumerate(expected) if i not in complete]
    return dict(state="COMPLETED_PREFIX_CAUSALLY_VERIFIED", rows=rows, missing=missing,
                recorded_physics=sum(row["physics"] for row in rows), native_physics_steps=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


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
            progress["runs_bytes_before"] = supervisor.verify_admission(auth)
            supervisor.save("PROGRESS.json", progress)
            progress["scout_seconds"] = supervisor.scout()
            result = supervisor.run_once("audit", progress, auth["stop_epoch"], auth["audit_limit_s"], "audit_result.json")
            assert len(result["rows"]) == len(auth["completed_indices"])
            assert result["elapsed_seconds"] <= auth["audit_limit_s"]
            progress.update(state="INDEPENDENT_AUDIT_PASS", scientific_state=result["state"])
        except BaseException as exc:
            progress.update(state="INCOMPLETE", error=str(exc))
            raise
        finally:
            progress["exit_epoch"] = time.time()
            supervisor.save("PROGRESS.json", progress)


def drive(auth, doc, run):
    from three_arm_backup import archive

    driver.paths = paths
    result = sync.read(DOC / "RESULTS.json")
    assert result["execution_label"] == RECOVERY and result["missing"]
    assert sync.read(DOC / RECOVERY / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    with (RUN / "driver.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not run.exists() and not (doc / "LAUNCH_INTENT.json").exists()
        remaining = int(auth["stop_epoch"]-time.time())
        assert remaining > auth["audit_limit_s"]+103
        sync.save(doc / "LAUNCH_INTENT.json", dict(unit=UNIT, epoch=time.time()))
        driver.call(["systemd-run", "--user", f"--unit={UNIT}", "-p", f"WorkingDirectory={ROOT}",
                     "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", "-p", "CPUQuota=100%",
                     "-p", "AllowedCPUs=14", "-p", "Nice=19", f"--property=RuntimeMaxSec={remaining}",
                     "/usr/bin/env", *driver.ENV, "taskset", "-c", "14", sys.executable, str(ENTRY), "--supervise"],
                    auth["outer_stop"], limit=15)
        elapsed = dict(all_stop=auth["outer_stop"])
        passed = driver.closeout(LABEL, elapsed, auth)
        result["partial_audit_pass"] = passed
        if passed:
            audited = sync.read(run / "audit_result.json")
            assert result["completed_rows"] == audited["rows"] and result["missing"] == audited["missing"]
            result["recorded_physics"] = audited["recorded_physics"]
        first = DOC / ORIGINAL
        deadline = min(auth["outer_stop"], time.time()+auth["transport_limit_s"])
        archive("t821-zero-consumption-entry-failure", first, list((RUN / ORIGINAL).iterdir()), 1048576, deadline)
        commit = driver.git_publish(list(first.glob("*.json")), "Verify and publish the original T821 entry failure", deadline)
        sync.save(first / "REMOTE_HEAD.json", dict(remote_main_verified=commit, backup=RECEIPT_STATE, epoch=time.time()))
        sync.save(DOC / "RESULTS.json", result)
        driver.git_publish([first / "REMOTE_HEAD.json", DOC / "RESULTS.json"],
                           "Publish the cold-audited T821 completed traces and missing rows", deadline)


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
        result = audit(auth)
        with (run / "audit_result.json").open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
