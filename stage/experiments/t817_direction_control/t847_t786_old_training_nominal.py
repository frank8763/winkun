"""Qualify the one unperturbed T786 control on the original old training root."""

import argparse
import json
import os
from pathlib import Path
import time

import supervise_model_validation as supervisor
import t819_training_coverage as coverage
import t837_deterministic_donor_goal as donor_pin
import t846_t786_prospective_pressure as pressure
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded


DOC = pressure.DOC.with_name("t847_t786_old_training_nominal")
RUN = pressure.RUN.with_name("t847_t786_old_training_nominal")
PRIOR_DOC, PRIOR_RUN = coverage.paths(coverage.LABEL)
TASK = coverage.TASK


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Old training nominal qualification permits only a frozen Actor")

    guard()
    for folder in (pressure.DOC, PRIOR_DOC):
        assert sync.read(folder / "EXECUTION.json")["audit_pass"]
        assert sync.read(folder / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    contract = sync.read(PRIOR_RUN / "INPUT_CONTRACT.json")
    assert tuple(contract["tasks"]) == (TASK,)
    job = contract["tasks"][TASK]["job"]
    assert job["id"] == TASK and job["case"]["step_cap"] == auth["max_physics"] == 23334
    assert sync.file_sha(Path(job["exact_snapshot"])) == auth["snapshot_sha256"]

    study = coverage.study
    panel, logic, _, factory = study.modules()
    learner = logic.L
    torch = learner.torch
    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
    path = donor_pin.donor.DONOR
    assert sync.file_sha(path) == auth["checkpoint_sha256"]
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert learner.M.digest(saved) == auth["checkpoint_state_sha256"]
    actor = learner.make_actor()
    learner.set_adapters(actor, saved["adapters"])
    actor.requires_grad_(False)
    assert actor.phash() == auth["policy_sha256"] == saved["policy_hash"]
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

    return dict(state="T786_OLD_TRAINING_NOMINAL_COMPLETE", row=row, policy_sha256=actor.phash(),
                same_actor_training_control_qualified=row["safe"], native_physics_steps=row["physics"],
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
