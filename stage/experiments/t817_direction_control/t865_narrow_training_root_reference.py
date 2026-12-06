"""Match the two fixed wide-layout training roots at the original geometry."""

import argparse
import json
import os
from pathlib import Path
import time

from three_arm_backup import RECEIPT_STATE, sync
import t860_wide_t786_baseline as wide
import t864_wide_training_root_qualification as wide_training


DOC = wide_training.DOC.with_name("t865_narrow_training_root_reference")
RUN = wide_training.RUN.with_name("t865_narrow_training_root_reference")
TASKS = wide_training.TASKS
supervisor = wide.supervisor


def narrow_contract(auth):
    expected = wide.geometry.original.jobs(sync.read(wide.geometry.DOC/"AUTHORIZATION.json"))
    qualified = sync.read(wide.geometry.RUN/"main_result.json")
    entries = {}
    for task in TASKS:
        item = expected[task]
        initial = item["original_identity"]
        job = dict(item["job"], initial_contract=initial)
        shifted = qualified["rows"][task]
        assert job["circle_shift_x_m"] == 0.0
        assert initial["scene_sha256"] == auth["narrow_scene_sha256"]
        assert shifted["integration_sha256"] == initial["integration_sha256"]
        assert shifted["goal_xy"] == initial["goal_xy"]
        assert shifted["cap"] == job["case"]["step_cap"]
        entries[task] = {"job": job}
    assert sum(item["job"]["case"]["step_cap"] for item in entries.values()) == auth["max_physics"]
    return {"tasks": entries}


def collect(panel, logic, actor, contract, deadline):
    cutoff = deadline - 25

    def collect_guard():
        if time.time() >= cutoff:
            raise TimeoutError("Fixed narrow-layout collection cutoff")
        wide.prior.guarded(cutoff)

    file = RUN/"COLLECTION.json"
    progress = dict(reset_attempted=[], reset_checks=[], attempted=[], cutoff=None)
    sync.save(file, progress)
    logic.Native.start(wide.prior.study.CPU-8, cutoff)
    try:
        for task in TASKS:
            collect_guard()
            progress["reset_attempted"].append(task)
            sync.save(file, progress)
            job = contract["tasks"][task]["job"]
            assert panel.collect(logic, actor, task, job, 0, deadline, cancel=True,
                                 check_resources=collect_guard, record_slot=wide.SLOT) == "ZERO_STEP_PASS"
            progress["reset_checks"].append(task)
            sync.save(file, progress)
        for index, task in enumerate(TASKS):
            collect_guard()
            progress["attempted"].append(index)
            sync.save(file, progress)
            panel.collect(logic, actor, task, contract["tasks"][task]["job"], index, deadline,
                          check_resources=collect_guard, record_slot=wide.SLOT)
    except TimeoutError as exc:
        progress["cutoff"] = str(exc)
        sync.save(file, progress)
    finally:
        assert logic.Native.close() == os.getpid()
    return progress


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time()+limit)

    def guard():
        wide.prior.guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Frozen reference forbids this operation")

    for folder in (wide.geometry.DOC, wide_training.DOC):
        assert sync.read(folder/"EXECUTION.json")["audit_pass"]
        assert sync.read(folder/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    assert auth["training_root_order"] == list(TASKS) and set(TASKS).isdisjoint(wide.TASKS)
    previous = sync.read(wide_training.RUN/"main_result.json")
    assert previous["policy_sha256"] == auth["t786"]["policy_sha256"]
    assert previous["scene_sha256"] == auth["wide_scene_sha256"] and not previous["missing"]
    assert [row["task"] for row in previous["rows"]] == list(TASKS)
    assert all(row["timeout"] and not row["safe"] for row in previous["rows"])
    contract = narrow_contract(auth)

    panel, logic, _, factory = wide.prior.study.modules()
    learner, torch = logic.L, logic.L.torch
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = forbid
    actor, _ = wide.prior.load_actor(learner, wide.prior.PARENT, auth["t786"])
    actor.requires_grad_(False)
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    wide.SLOT = auth["record_slot_bytes"]
    runtime = factory.install(logic)
    if audit:
        assert sync.read(RUN/"INPUT_CONTRACT.json") == contract
        assert sync.read(RUN/"RUNTIME_CONTRACT.json") == runtime
        logic.Native.start = logic.Native.collect = forbid
        progress = sync.read(RUN/"COLLECTION.json")
    else:
        sync.save(RUN/"INPUT_CONTRACT.json", contract)
        sync.save(RUN/"RUNTIME_CONTRACT.json", runtime)
        progress = collect(panel, logic, actor, contract, deadline)
    rows, missing, physics, commands = wide.read_panel(panel, logic, actor, TASKS, contract, progress, guard, RUN)
    assert physics <= auth["max_physics"] and len(rows) <= auth["max_native"] and commands <= auth["max_commands"]
    assert actor.phash() == auth["t786"]["policy_sha256"]
    return dict(state="MATCHED_NARROW_TRAINING_ROOTS_MEASURED", policy_sha256=actor.phash(),
                scene_sha256=auth["narrow_scene_sha256"], rows=rows, missing=missing, collection=progress,
                wide_rows=previous["rows"], qualified=not missing and all(row["safe"] for row in rows),
                native_physics_steps=physics, optimizer_steps=0,
                duration_contract=dict(native=len(rows), physics=physics, commands=commands, missing=len(missing),
                                       attempted=len(progress["attempted"])),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth, args.audit)
        role = "audit" if args.audit else "main"
        with (RUN/f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
