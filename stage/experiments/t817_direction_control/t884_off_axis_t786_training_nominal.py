"""Measure the locked T786 nominal behavior on two fixed training roots."""

import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

from three_arm_backup import RECEIPT_STATE, sync
import t882_off_axis_parent_old_baseline as parent
import t883_off_axis_replay_roots_identity as identity


ROOT = identity.ROOT
DOC = identity.DOC.with_name("t884_off_axis_t786_training_nominal")
RUN = identity.RUN.with_name(DOC.name)
TASKS = identity.TASKS
supervisor, wide = identity.supervisor, parent.wide


def contracts(auth):
    assert sync.read(identity.DOC/"EXECUTION.json")["audit_pass"]
    assert sync.read(identity.DOC/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    resets = sync.read(identity.RUN/"main_result.json")
    assert resets["qualified"] and resets["qualified_count"] == 2
    assert resets["scene_sha256"] == auth["scene_sha256"]
    assert resets["delta_xy_m"] == auth["delta_xy_m"]
    assert resets["shared_goal_roles"] == auth["shared_goal_roles"]
    pinned = identity.contracts(sync.read(identity.DOC/"AUTHORIZATION.json"))
    jobs, narrow = {}, {}
    for task in TASKS:
        approved = resets["rows"][task]
        ref = pinned[task]["original_identity"]
        job = pinned[task]["job"]
        assert approved["integration_sha256"] == ref["integration_sha256"]
        assert approved["goal_xy"] == ref["goal_xy"]
        assert approved["scene_sha256"] == auth["scene_sha256"]
        assert approved["step_cap"] == job["case"]["step_cap"]
        jobs[task] = dict(job=dict(job,initial_contract={key:approved[key] for key in wide.RESET_FIELDS}))
        narrow[task] = ref
    return dict(tasks=jobs),narrow


def solve(auth,audit):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"],time.time()+limit)

    def guard():
        wide.prior.guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Training qualification uses a frozen Actor and no audit physics")

    assert auth["tasks"] == list(TASKS)
    contract,narrow = contracts(auth)
    assert sum(item["job"]["case"]["step_cap"] for item in contract["tasks"].values()) == auth["max_physics"]
    panel,logic,_,factory = wide.prior.study.modules()
    learner,torch = logic.L,logic.L.torch
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = forbid
    actor,_ = wide.prior.load_actor(learner,wide.prior.PARENT,auth["t786"])
    actor.requires_grad_(False)
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    with patch.multiple(wide,SLOT=auth["record_slot_bytes"],install_explicit_reset=parent.install_reset):
        if audit:
            assert sync.read(RUN/"INPUT_CONTRACT.json") == contract
            assert sync.read(RUN/"RUNTIME_CONTRACT.json") == runtime
            logic.Native.start = logic.Native.collect = forbid
            progress = sync.read(RUN/"COLLECTION.json")
        else:
            sync.save(RUN/"INPUT_CONTRACT.json",contract)
            sync.save(RUN/"RUNTIME_CONTRACT.json",runtime)
            progress = wide.collect(panel,logic,actor,TASKS,contract,narrow,auth,deadline,RUN)
        rows,missing,physics,commands = wide.read_panel(panel,logic,actor,TASKS,contract,progress,guard,RUN)
    physics_upper = physics
    for row in missing:
        if row["attempted"] and row["raw_sha256"] is None:
            row["partial_steps"] = None
            physics_upper += contract["tasks"][row["task"]]["job"]["case"]["step_cap"]
    assert 0 <= physics <= physics_upper <= auth["max_physics"]
    assert len(rows) <= auth["max_native"] and commands <= auth["max_commands"]
    assert actor.phash() == auth["t786"]["policy_sha256"]
    return dict(state="OFF_AXIS_NOMINAL_TRAINING_ROOTS_MEASURED",policy_sha256=actor.phash(),
                scene_sha256=auth["scene_sha256"],rows=rows,missing=missing,collection=progress,
                qualified=len(rows)==len(TASKS) and all(row["safe"] for row in rows),
                native_physics_steps=physics,native_physics_upper_bound=physics_upper,optimizer_steps=0,
                duration_contract=dict(native=len(rows),physics=physics,commands=commands,
                                       missing=len(missing),attempted=len(progress["attempted"])),
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC,supervisor.RUN,supervisor.ENTRY = DOC,RUN,Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth,args.audit)
        role = "audit" if args.audit else "main"
        with (RUN/f"{role}_result.json").open("x") as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write("\n")
