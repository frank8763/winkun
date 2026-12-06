"""Evaluate the matched T820 candidates on the fixed, evaluation-only panel."""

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
import three_arm_overnight as study
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded
from t818_recovery_memory import SOURCE, TASKS, load_source
from t820_replay_history import ARMS, DOC as HISTORY_DOC, LABEL as HISTORY_LABEL, RUN as HISTORY_RUN


ROOT = study.ROOT
DOC = ROOT / "stage/docs/day_20261206/t821_replay_history_closed_loop"
RUN = ROOT / "stage/runs/t817_direction_control/t821_replay_history_closed_loop"
ENTRY = Path(__file__).resolve()
LABEL = "t821-history-closed-loop"
UNIT = "stage-t821-replay-history-closed-loop.service"
RECOVERY = False
ORDER = (ARMS, ARMS[::-1], ARMS[::-1])


def paths(label):
    assert label == LABEL
    return DOC / label, RUN / label


def solve(auth, run, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    panel, logic, _, factory = study.modules()
    p, learner, torch = panel.P, logic.L, logic.L.torch
    from outcome_margin import copy_vector

    def forbid(*_args, **_kwargs):
        raise RuntimeError("The matched history candidates are frozen")

    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
    candidates = sync.read(HISTORY_DOC / "RESULTS.json")
    assert candidates["gate_pass"]
    actors = {}
    for name in ARMS:
        _, actor, _ = load_source(learner, p, "block-3")
        entry = candidates["candidate"][name]
        path = HISTORY_RUN / HISTORY_LABEL / f"{name}.npy"
        assert sync.file_sha(path) == entry["vector_sha256"]
        copy_vector(torch, tuple(learner.M.L.variables(actor)), torch.from_numpy(np.load(path, allow_pickle=False)))
        assert actor.phash() == entry["policy_sha256"]
        actors[name] = actor.requires_grad_(False)

    contract = p.read(SOURCE / "block-3/INPUT_CONTRACT.json")
    jobs = contract["tasks"]
    assert tuple(jobs) == TASKS
    for spec in jobs.values():
        p.checked(dict(path=spec["job"]["exact_snapshot"], sha256=spec["reset_snapshot_sha256"]))
    panel.OUT = logic.C.OUT = logic.C.DOC = run
    runtime = factory.install(logic)
    if audit:
        assert p.read(run / "INPUT_CONTRACT.json") == contract
        assert p.read(run / "RUNTIME_CONTRACT.json") == runtime
        logic.Native.start = logic.Native.collect = forbid
    else:
        p.save(run / "INPUT_CONTRACT.json", contract)
        p.save(run / "RUNTIME_CONTRACT.json", runtime)
        logic.Native.start(study.CPU-8, deadline)

    rows = []
    try:
        for task, arms in zip(TASKS, ORDER, strict=True):
            guard()
            job = jobs[task]["job"]
            if not audit:
                reset = panel.collect(logic, actors[arms[0]], task, job, 0, deadline,
                                      cancel=True, check_resources=guard, record_slot=study.SLOT)
                assert reset == "ZERO_STEP_PASS"
            for arm in arms:
                i, actor = len(rows), actors[arm]
                if not audit:
                    panel.collect(logic, actor, task, job, i, deadline, check_resources=guard, record_slot=study.SLOT)
                row = panel.read_episode(logic, actor, run / f"episode_{i:02d}.npz", task, job, record_slot=study.SLOT)
                rows.append(dict(row, arm=arm, policy_sha256=actor.phash()))
                if not audit:
                    p.save(run / f"completed_{i:02d}.json", rows[-1])
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()

    physics = sum(row["physics"] for row in rows)
    commands = len(rows) + len(TASKS) + 2
    assert len(rows) == auth["max_native"] and physics <= auth["max_physics"] and commands <= auth["max_commands"]
    outcomes = {}
    for arm in ARMS:
        arm_rows = [row for row in rows if row["arm"] == arm]
        outcomes[arm] = dict(old_lost=[row["task"] for row in arm_rows[:2] if not row["safe"]],
                             new_safe=arm_rows[2]["safe"])
    archived, current = (outcomes[name] for name in ARMS)
    current_pass = not current["old_lost"] and current["new_safe"]
    archive_pass = not archived["old_lost"] and archived["new_safe"]
    contrast = current_pass and bool(archived["old_lost"])
    guard()
    return dict(state="CLOSED_LOOP_PAIR_COMPLETE", gate_pass=contrast, both_joint_pass=current_pass and archive_pass,
                outcomes=outcomes, rows=rows, native_physics_steps=physics, optimizer_steps=0,
                duration_contract=dict(native=len(rows), physics=physics, commands=commands),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


def drive():
    doc, run = paths(LABEL)
    driver.paths = paths
    root = sync.read(DOC / "AUTHORIZATION.json")
    auth = sync.read(doc / "AUTHORIZATION.json")
    assert sync.read(HISTORY_DOC / "RESULTS.json")["gate_pass"]
    assert sync.read(HISTORY_DOC / HISTORY_LABEL / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    with (RUN / "driver.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not run.exists() and not (doc / "LAUNCH_INTENT.json").exists()
        remaining = int(auth["stop_epoch"]-time.time())
        assert remaining > auth["main_limit_s"] + auth["audit_limit_s"] + 103
        sync.save(doc / "LAUNCH_INTENT.json", dict(unit=UNIT, epoch=time.time()))
        driver.call(["systemd-run", "--user", f"--unit={UNIT}", "-p", f"WorkingDirectory={ROOT}",
                     "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", "-p", "CPUQuota=100%",
                     "-p", "AllowedCPUs=14", "-p", "Nice=19", f"--property=RuntimeMaxSec={remaining}",
                     "/usr/bin/env", *driver.ENV, "taskset", "-c", "14", sys.executable, str(ENTRY), "--supervise", *(("--recovery",) if RECOVERY else ())],
                    auth["outer_stop"], limit=15)
        ok = driver.closeout(LABEL, root, auth)
        if ok:
            result = sync.read(run / "main_result.json")
        else:
            rows = [sync.read(path) for path in sorted(run.glob("completed_*.json"))]
            observed = {(row["task"], row["arm"]) for row in rows}
            missing = [dict(task=task, arm=arm) for task, arms in zip(TASKS, ORDER, strict=True)
                       for arm in arms if (task, arm) not in observed]
            result = dict(state="INCOMPLETE", gate_pass=False, audit_pass=False, completed_rows=rows, missing=missing)
        result["execution_label"] = LABEL
        sync.save(DOC / "RESULTS.json", result)
        driver.git_publish([DOC / "RESULTS.json"], "Publish the T821 matched closed-loop outcome", root["all_stop"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("drive", "supervise", "audit"):
        mode.add_argument(f"--{flag}", action="store_true")
    parser.add_argument("--recovery", action="store_true")
    args = parser.parse_args()
    if args.recovery:
        LABEL = "t821-history-entry-recovery"
        UNIT = "stage-t821-replay-history-entry-recovery.service"
        RECOVERY = True
    doc, run = paths(LABEL)
    auth = sync.read(doc / "AUTHORIZATION.json")
    if args.drive:
        drive()
    elif args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = doc, run, ENTRY
        supervisor.ENTRY_ARGS = ("--recovery",) if RECOVERY else ()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth, run, args.audit)
        with (run / ("audit_result.json" if args.audit else "main_result.json")).open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
