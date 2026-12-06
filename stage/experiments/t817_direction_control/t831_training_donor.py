"""Qualify one frozen donor on the training-only alternate reset."""

import argparse
import json
import os
from pathlib import Path
import time

import supervise_model_validation as supervisor
import three_arm_overnight as study
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded
from t829_training_coverage_resets import ADDED


ROOT = study.ROOT
DOC = ROOT / "stage/docs/day_20261206/t831_training_donor_qualification"
RUN = ROOT / "stage/runs/t817_direction_control/t831_training_donor_qualification"
TRAINING = DOC.with_name("t829_training_coverage_resets") / "VERIFIED_TRAINING_INPUTS.json"
DONOR = ROOT / "stage/runs/t786_ppo_retention_baseline/after_batch_4.pt"


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    guard()
    prior = DOC.with_name("t830_training_coverage_pair") / "captured_training_recovery"
    assert sync.read(prior / "EXECUTION.json")["audit_pass"]
    assert sync.read(prior / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    verified = sync.read(TRAINING)
    assert verified["state"] == "TRAINING_RESET_IDENTITIES_INDEPENDENTLY_VERIFIED"
    contract = dict(tasks={ADDED: verified["tasks"][ADDED]})
    job = contract["tasks"][ADDED]["job"]
    assert job["case"]["step_cap"] == auth["max_physics"] == 34697
    panel, logic, _, factory = study.modules()
    p, learner, torch = panel.P, logic.L, logic.L.torch

    def forbid(*_args, **_kwargs):
        raise RuntimeError("The training donor is frozen")

    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
    checkpoint = p.checked(dict(path=str(DONOR), sha256=auth["donor_checkpoint_sha256"]))
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert learner.M.digest(saved) == auth["donor_full_state_sha256"]
    actor = study.clone_state(learner, saved)[0].requires_grad_(False)
    assert actor.phash() == saved["policy_hash"]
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
    try:
        if not audit:
            assert panel.collect(logic, actor, ADDED, job, 0, deadline, cancel=True,
                                 check_resources=guard, record_slot=study.SLOT) == "ZERO_STEP_PASS"
            panel.collect(logic, actor, ADDED, job, 0, deadline, check_resources=guard, record_slot=study.SLOT)
        row = panel.read_episode(logic, actor, RUN / "episode_00.npz", ADDED, job, record_slot=study.SLOT)
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()
    return dict(state="DONOR_QUALIFICATION_COMPLETE", training_label_eligible=row["safe"], row=row,
                policy_sha256=actor.phash(), native_physics_steps=row["physics"], optimizer_steps=0,
                duration_contract=dict(native=1, physics=row["physics"], commands=4),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--supervise", action="store_true")
    group.add_argument("--audit", action="store_true")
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
