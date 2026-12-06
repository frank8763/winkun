"""Qualify the two prospective T827 roots with the frozen pre/post U pair."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import time

import supervise_model_validation as supervisor
import three_arm_driver as driver
from three_arm_backup import sync
from t821_replay_history_closed_loop import ROOT, SOURCE, guarded, load_source, study


DOC = ROOT / "stage/docs/day_20261206/t828_frozen_new_baseline"
RUN = ROOT / "stage/runs/t817_direction_control/t828_frozen_new_baseline"
PRIOR = DOC.with_name("t827_prospective_resets")
LOCK = PRIOR / "VERIFIED_RESET_INPUTS.json"
ENTRY = Path(__file__).resolve()
LABEL = "t828-frozen-new-baseline"
UNIT = f"stage-{LABEL}.service"
ARMS = {"before": "block-2", "after": "block-3"}
TASKS = ("t827_field_northeast", "t827_field_southwest")
TRAINING_TASK = "t502_field_sector0_offset1"


def inputs():
    verified = sync.read(LOCK)
    assert verified["state"] == "RESET_IDENTITY_INDEPENDENTLY_VERIFIED"
    assert tuple(verified["tasks"]) == TASKS
    assert sync.read(PRIOR / "audit_recovery/EXECUTION.json")["audit_pass"]
    jobs = {name: spec["job"] for name, spec in verified["tasks"].items()}
    evaluation = [job[key][:2] for job in jobs.values() for key in ("fullfield_start_pose", "fullfield_goal_xy")]
    minimum_distances = {}
    for block in ("block-1", "block-2", "block-3"):
        training = sync.read(SOURCE / block / "INPUT_CONTRACT.json")["tasks"][TRAINING_TASK]["job"]
        endpoints = [training[key][:2] for key in ("fullfield_start_pose", "fullfield_goal_xy")]
        distance = min(math.dist(eval_point, train_point) for eval_point in evaluation for train_point in endpoints)
        assert distance > 2.6
        minimum_distances[block] = distance
    return dict(tasks=verified["tasks"], min_distance_to_training_endpoints_m=minimum_distances)


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time() + limit)

    def guard():
        guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("T828 permits only frozen policy evaluation")

    guard()
    contract = inputs()
    panel, logic, _, factory = study.modules()
    p, learner, torch = panel.P, logic.L, logic.L.torch
    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
    actors = {}
    for arm, label in ARMS.items():
        _, actor, _ = load_source(learner, p, label)
        assert actor.phash() == auth["policy_sha256"][arm]
        actors[arm] = actor.requires_grad_(False)

    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    if audit:
        assert sync.read(RUN / "INPUT_CONTRACT.json") == contract
        assert sync.read(RUN / "RUNTIME_CONTRACT.json") == runtime
        logic.Native.start = logic.Native.collect = forbid
    else:
        p.save(RUN / "INPUT_CONTRACT.json", contract)
        p.save(RUN / "RUNTIME_CONTRACT.json", runtime)
        logic.Native.start(study.CPU - 8, deadline)

    rows = []
    try:
        for task in TASKS:
            job = contract["tasks"][task]["job"]
            assert job["case"]["step_cap"] == 34697
            for arm, actor in actors.items():
                guard()
                index = len(rows)
                if not audit:
                    preflight = panel.collect(logic, actor, task, job, index, deadline, cancel=True,
                                              check_resources=guard, record_slot=study.SLOT)
                    assert preflight == "ZERO_STEP_PASS"
                    panel.collect(logic, actor, task, job, index, deadline, check_resources=guard,
                                  record_slot=study.SLOT)
                row = panel.read_episode(logic, actor, RUN / f"episode_{index:02d}.npz", task, job,
                                         record_slot=study.SLOT)
                rows.append(dict(row, arm=arm, policy_sha256=actor.phash()))
                if not audit:
                    p.save(RUN / f"completed_{index:02d}.json", rows[-1])
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()

    physics = sum(row["physics"] for row in rows)
    commands = 2 * len(rows) + 2
    assert len(rows) == auth["max_native"] and physics <= auth["max_physics"]
    assert commands == auth["max_commands"]
    qualified = [parent["task"] for parent, after in zip(rows[::2], rows[1::2], strict=True)
                 if not parent["safe"] and after["safe"]]
    guard()
    return dict(state="COMPLETE_FROZEN_NEW_BASELINE", gate_pass=len(qualified) == len(TASKS),
                qualified_resets=qualified, rows=rows, native_physics_steps=physics, optimizer_steps=0,
                duration_contract=dict(native=len(rows), physics=physics, commands=commands),
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolation)


def drive(auth):
    driver.paths = lambda _: (DOC, RUN)
    with (RUN.parent / "t828_frozen_baseline_driver.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        intent = DOC / "LAUNCH_INTENT.json"
        if not intent.exists():
            assert not RUN.exists()
            assert not driver.call(["systemctl", "--user", "list-units", "stage-*.service",
                                    "--state=active,activating,deactivating,reloading",
                                    "--no-legend", "--no-pager"], auth["stop_epoch"])
            remaining = int(auth["stop_epoch"] - time.time())
            assert remaining > 100 + auth["main_limit_s"] + auth["audit_limit_s"]
            sync.save(intent, dict(unit=UNIT, epoch=time.time()))
            driver.call(["systemd-run", "--user", f"--unit={UNIT}", "-p", f"WorkingDirectory={ROOT}",
                         "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", "-p", "CPUQuota=100%",
                         "-p", "AllowedCPUs=14", "-p", "Nice=19", f"-p", f"RuntimeMaxSec={remaining}",
                         "/usr/bin/env", *driver.ENV, "taskset", "-c", "14", sys.executable, str(ENTRY),
                         "--supervise"], auth["outer_stop"], limit=15)
        passed = driver.closeout(LABEL, dict(all_stop=auth["outer_stop"]), auth)
        if passed:
            summary = sync.read(RUN / "main_result.json")
        else:
            completed = [sync.read(path) for path in sorted(RUN.glob("completed_*.json"))]
            seen = {(row["task"], row["arm"]) for row in completed}
            summary = dict(state="INCOMPLETE", completed_rows=completed,
                           missing=[dict(task=task, arm=arm) for task in TASKS for arm in ARMS
                                    if (task, arm) not in seen])
        sync.save(DOC / "RESULTS.json", summary)
        driver.git_publish([DOC / "RESULTS.json"], "Publish T828 frozen new-goal qualification", auth["outer_stop"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("inputs", "drive", "supervise", "audit"):
        mode.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    if args.inputs:
        print(json.dumps(inputs(), indent=2, allow_nan=False))
    else:
        auth = sync.read(DOC / "AUTHORIZATION.json")
        if args.drive:
            drive(auth)
        elif args.supervise:
            supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, ENTRY
            supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
            supervisor.PAUSE_ON_OVERLAP = True
            supervisor.main()
        else:
            result = solve(auth, args.audit)
            role = "audit" if args.audit else "main"
            with (RUN / f"{role}_result.json").open("x") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
