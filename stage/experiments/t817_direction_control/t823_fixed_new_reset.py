"""Evaluate two frozen corrections on one fixed neighbouring new-goal reset."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

import supervise_model_validation as supervisor
import three_arm_driver as driver
from three_arm_backup import RECEIPT_STATE, sync
from t821_replay_history_closed_loop import ARMS, HISTORY_DOC, HISTORY_LABEL, HISTORY_RUN
from t821_replay_history_closed_loop import ROOT, SOURCE, guarded, load_source, study
from t822_new_command_identity import DOC as IDENTITY_DOC
from t822_new_command_identity import LABEL as IDENTITY_LABEL


DOC = ROOT / "stage/docs/day_20261206/t823_fixed_new_reset"
RUN = ROOT / "stage/runs/t817_direction_control/t823_fixed_new_reset"
ENTRY = Path(__file__).resolve()
LABEL = "t823-fixed-new-reset"
UNIT = "stage-t823-fixed-new-reset.service"
SOURCE_TASK = "t502_field_sector0_offset1"
TASK = "t823_sector0_yaw_plus_half_degree"
ORDER = ("baseline", "current", "archive")


def paths(label):
    assert label == LABEL
    return DOC / label, RUN / label


def fixed_job(p):
    source = p.read(SOURCE / "block-3/INPUT_CONTRACT.json")["tasks"][SOURCE_TASK]
    job = source["job"].copy()
    existing = job.pop("initial_contract")
    pose = job["fullfield_start_pose"].copy()
    pose[2] += math.radians(.5)
    job.update(id=TASK, fullfield_start_pose=pose)
    p.checked(dict(path=job["exact_snapshot"], sha256=source["reset_snapshot_sha256"]))
    assert job["case"]["step_cap"] == 34697
    return job, existing


def reset_identity(logic, p, actor, job, guard, forbid):
    worker = logic.Native.worker
    worker["module"].ACTIVE = dict(worker["original"])
    worker["module"].ACTIVE["circle_shift_x_m"] = job["circle_shift_x_m"]
    session = worker["owner"].Session(job, worker["native"], worker["create"],
                                      worker["wrapper"], lambda *_: guard(), forbid, actor)
    try:
        assert session.steps == 0 and not session.rows
        return dict(scene_sha256=session.scene, initial120_sha256=p.sha(session.packet().tobytes()),
                    integration_sha256=p.sha(session.initial.tobytes()), goal_xy=session.goal.tolist())
    finally:
        session.close()


def solve(auth, run, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time() + limit)

    def guard():
        guarded(deadline)

    panel, logic, _, factory = study.modules()
    p, learner, torch = panel.P, logic.L, logic.L.torch
    from outcome_margin import copy_vector

    def forbid(*_args, **_kwargs):
        raise RuntimeError("This frozen experiment cannot update its Actors or step during reset measurement")

    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
    source, base, _ = load_source(learner, p, "block-3")
    assert source["rows"][18]["safe"] and base.phash() == source["rows"][18]["policy_sha256"]
    actors = {"baseline": base.requires_grad_(False)}
    candidates = p.read(HISTORY_DOC / "RESULTS.json")
    assert candidates["gate_pass"]
    for arm in ARMS:
        _, actor, _ = load_source(learner, p, "block-3")
        entry = candidates["candidate"][arm]
        file = HISTORY_RUN / HISTORY_LABEL / f"{arm}.npy"
        assert sync.file_sha(file) == entry["vector_sha256"]
        copy_vector(torch, tuple(learner.M.L.variables(actor)), torch.from_numpy(np.load(file, allow_pickle=False)))
        assert actor.phash() == entry["policy_sha256"]
        actors[arm] = actor.requires_grad_(False)

    job, old_reset = fixed_job(p)
    panel.OUT = logic.C.OUT = logic.C.DOC = run
    runtime = factory.install(logic)
    if audit:
        assert p.read(run / "RUNTIME_CONTRACT.json") == runtime
        provisional = p.read(run / "PROVISIONAL_INPUT_CONTRACT.json")["tasks"][TASK]["job"]
        assert provisional == job
        lock = p.read(run / "INPUT_CONTRACT.json")["tasks"][TASK]["job"]
        assert {k: v for k, v in lock.items() if k != "initial_contract"} == job
        job = lock
        logic.Native.start = logic.Native.collect = forbid
    else:
        provisional = dict(tasks={TASK: dict(job=job)})
        p.save(run / "PROVISIONAL_INPUT_CONTRACT.json", provisional)
        p.save(run / "INPUT_CONTRACT.json", provisional)
        p.save(run / "RUNTIME_CONTRACT.json", runtime)
        logic.Native.start(study.CPU-8, deadline)

    rows = []
    try:
        if not audit:
            guard()
            initial = reset_identity(logic, p, base, job, guard, forbid)
            job = dict(job, initial_contract=initial)
            sync.save(run / "INPUT_CONTRACT.json", dict(tasks={TASK: dict(job=job)}))
            assert panel.collect(logic, base, TASK, job, 0, deadline, cancel=True,
                                 check_resources=guard, record_slot=study.SLOT) == "ZERO_STEP_PASS"
        initial = job["initial_contract"]
        assert initial["scene_sha256"] == old_reset["scene_sha256"]
        assert initial["goal_xy"] == old_reset["goal_xy"]
        assert initial["integration_sha256"] != old_reset["integration_sha256"]
        assert initial["initial120_sha256"] != old_reset["initial120_sha256"]
        for index, arm in enumerate(ORDER):
            guard()
            actor = actors[arm]
            if not audit:
                panel.collect(logic, actor, TASK, job, index, deadline, check_resources=guard, record_slot=study.SLOT)
            path = run / f"episode_{index:02d}.npz"
            row = panel.read_episode(logic, actor, path, TASK, job, record_slot=study.SLOT)
            record = logic.load(path)
            assert np.max(np.abs(record["poses"][0, :3] - job["fullfield_start_pose"])) < 1e-10
            rows.append(dict(row, arm=arm, policy_sha256=actor.phash()))
            if not audit:
                p.save(run / f"completed_{index:02d}.json", rows[-1])
            if index == 0 and not row["safe"]:
                break
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()

    physics = sum(row["physics"] for row in rows)
    commands = len(rows) + 4
    assert len(rows) <= auth["max_native"] and physics <= auth["max_physics"] and commands <= auth["max_commands"]
    guard()
    state = "MATCHED_NEW_RESET_COMPLETE" if len(rows) == 3 else "BASELINE_DID_NOT_QUALIFY_RESET"
    return dict(state=state, rows=rows, initial_contract=initial, native_physics_steps=physics, optimizer_steps=0,
                duration_contract=dict(native=len(rows), physics=physics, commands=commands),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


def drive(auth, doc, run):
    driver.paths = paths
    comparison = sync.read(IDENTITY_DOC / "RESULTS.json")
    assert all(not result["all_equal"] for result in comparison["arms"].values())
    assert sync.read(IDENTITY_DOC / IDENTITY_LABEL / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    with (RUN / "driver.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not run.exists() and not (doc / "LAUNCH_INTENT.json").exists()
        remaining = int(auth["stop_epoch"] - time.time())
        assert remaining > auth["main_limit_s"] + auth["audit_limit_s"] + 103
        sync.save(doc / "LAUNCH_INTENT.json", dict(unit=UNIT, epoch=time.time()))
        driver.call(["systemd-run", "--user", f"--unit={UNIT}", "-p", f"WorkingDirectory={ROOT}",
                     "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", "-p", "CPUQuota=100%",
                     "-p", "AllowedCPUs=14", "-p", "Nice=19", f"--property=RuntimeMaxSec={remaining}",
                     "/usr/bin/env", *driver.ENV, "taskset", "-c", "14", sys.executable, str(ENTRY), "--supervise"],
                    auth["outer_stop"], limit=15)
        passed = driver.closeout(LABEL, dict(all_stop=auth["outer_stop"]), auth)
        if passed:
            result = sync.read(run / "main_result.json")
        else:
            complete = [sync.read(path) for path in sorted(run.glob("completed_*.json"))]
            seen = {row["arm"] for row in complete}
            result = dict(state="INCOMPLETE", completed_rows=complete, missing=[arm for arm in ORDER if arm not in seen])
        sync.save(DOC / "RESULTS.json", result)
        driver.git_publish([DOC / "RESULTS.json"], "Publish T823 independent fixed-reset result", auth["outer_stop"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("drive", "supervise", "audit"):
        mode.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    doc, run = paths(LABEL)
    auth = sync.read(doc / "AUTHORIZATION.json")
    if args.drive:
        drive(auth, doc, run)
    elif args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = doc, run, ENTRY
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth, run, args.audit)
        with (run / ("audit_result.json" if args.audit else "main_result.json")).open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
