"""Test the post-PPO Actor once on the fixed, training-only midpoint goal."""

import argparse
import json
import os
from pathlib import Path
import time

import supervise_model_validation as supervisor
import t846_t786_prospective_pressure as pressure
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded


DOC = pressure.DOC.with_name("t848_t846_midpoint_deterministic")
RUN = pressure.RUN.with_name("t848_t846_midpoint_deterministic")
TASK = pressure.bridge.TASK


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Frozen midpoint follow-up cannot update a policy")

    guard()
    for folder in (pressure.DOC, pressure.bridge.DOC):
        assert sync.read(folder / "EXECUTION.json")["audit_pass"]
        assert sync.read(folder / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    previous = sync.read(pressure.bridge.RUN / "main_result.json")["rows"][1]
    assert previous["task"] == TASK and previous["arm"] == "T786" and previous["timeout"] and not previous["safe"]
    updated = sync.read(pressure.RUN / "main_result.json")
    assert updated["optimizer_steps"] == 4 and len(updated["evaluations"]) == 4
    checkpoint = updated["checkpoint"]
    file = pressure.RUN / "ordinary.pt"
    assert sync.file_sha(file) == auth["checkpoint_sha256"] == checkpoint["file_sha256"]
    spec = sync.read(pressure.RUN / "INPUT_CONTRACT.json")["tasks"][TASK]
    job = spec["job"]
    assert job["id"] == TASK and job["case"]["step_cap"] == auth["max_physics"] == 34697
    assert job["initial_contract"] == sync.read(pressure.bridge.RUN / "RESET_IDENTITY.json")
    contract = dict(tasks={TASK: spec})

    study = pressure.ppo.study
    panel, logic, _, factory = study.modules()
    learner = logic.L
    torch = learner.torch
    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
    saved = torch.load(file, map_location="cpu", weights_only=True)
    assert learner.M.digest(saved) == checkpoint["state_sha256"]
    actor = learner.make_actor()
    learner.set_adapters(actor, saved["adapters"])
    actor.requires_grad_(False)
    assert actor.phash() == checkpoint["policy_sha256"] == auth["policy_sha256"]
    assert actor.phash() != sync.read(pressure.DOC / "AUTHORIZATION.json")["parent_policy_sha256"]
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    if audit:
        assert sync.read(RUN / "INPUT_CONTRACT.json") == contract
        assert sync.read(RUN / "RUNTIME_CONTRACT.json") == runtime
        logic.Native.start = logic.Native.collect = forbid
    else:
        panel.P.save(RUN / "INPUT_CONTRACT.json", contract)
        panel.P.save(RUN / "RUNTIME_CONTRACT.json", runtime)
        logic.Native.start(study.CPU - 8, deadline)
    try:
        if not audit:
            assert panel.collect(logic, actor, TASK, job, 0, deadline, cancel=True,
                                 check_resources=guard, record_slot=study.SLOT) == "ZERO_STEP_PASS"
            panel.collect(logic, actor, TASK, job, 0, deadline, check_resources=guard, record_slot=study.SLOT)
        row = panel.read_episode(logic, actor, RUN / "episode_00.npz", TASK, job, record_slot=study.SLOT)
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()

    return dict(state="T846_MIDPOINT_DETERMINISTIC_COMPLETE", row=row, policy_sha256=actor.phash(),
                training_goal_acquired=row["safe"], native_physics_steps=row["physics"],
                optimizer_steps=0, duration_contract=dict(native=1, physics=row["physics"], commands=4),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth, args.audit)
        role = "audit" if args.audit else "main"
        with (RUN / f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
