"""Qualify two fixed training roots for the wide-layout coverage ablation."""

import argparse
import json
from pathlib import Path
import time

from three_arm_backup import RECEIPT_STATE, sync
import t860_wide_t786_baseline as wide
import t863_frozen_wide_transfer as transfer


ROOT = wide.ROOT
DOC = wide.DOC.with_name("t864_wide_training_root_qualification")
RUN = wide.RUN.with_name("t864_wide_training_root_qualification")
supervisor = wide.supervisor
TASKS = wide.geometry.original.TRAIN


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time()+auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        wide.prior.guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Training root qualification uses a frozen policy")

    for folder in (wide.geometry.DOC, transfer.DOC):
        assert sync.read(folder/"EXECUTION.json")["audit_pass"]
        assert sync.read(folder/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    assert auth["training_root_order"] == list(TASKS) and set(TASKS).isdisjoint(wide.TASKS)
    contract, narrow = wide.contracts(TASKS, auth)
    assert sum(row["job"]["case"]["step_cap"] for row in contract["tasks"].values()) == auth["max_physics"]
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
        progress = wide.collect(panel, logic, actor, TASKS, contract, narrow, auth, deadline, RUN)
    rows, missing, physics, commands = wide.read_panel(panel, logic, actor, TASKS, contract, progress, guard, RUN)
    assert physics <= auth["max_physics"] and len(rows) <= auth["max_native"] and commands <= auth["max_commands"]
    assert actor.phash() == auth["t786"]["policy_sha256"]
    return dict(state="FIXED_WIDE_TRAINING_ROOTS_MEASURED", policy_sha256=actor.phash(),
                scene_sha256=auth["wide_scene_sha256"], rows=rows, missing=missing, collection=progress,
                qualified=not missing and all(row["safe"] for row in rows),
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
