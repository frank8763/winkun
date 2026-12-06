"""Evaluate the nominated frozen T786 on the fixed Northeast reset once."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import supervise_model_validation as supervisor
import t838_common_u_entry_recovery as training
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded


donor = training.original.prior.donor
DOC = donor.DOC.with_name("t839_frozen_northeast_reference")
RUN = donor.RUN.with_name("t839_frozen_northeast_reference")
RESET = DOC.with_name("t827_prospective_resets")
T786 = donor.ROOT / "stage/docs/day_20261130/t786"
TASK = "t827_field_northeast"
ENDPOINTS = ("fullfield_start_pose", "fullfield_goal_xy")


def locked_job():
    verified = sync.read(RESET / "VERIFIED_RESET_INPUTS.json")
    assert verified["state"] == "RESET_IDENTITY_INDEPENDENTLY_VERIFIED"
    spec = verified["tasks"][TASK]
    job = spec["job"]
    assert job["id"] == job["source_reset_id"] == TASK
    training_input = sync.read(T786 / "INPUT_CONTRACT.json")
    assert TASK not in training_input["tasks"]
    names = {name for name, seed in training_input["ordered_requests"] if seed is not None}
    assert names == {"t502_field_sector0_offset1", "t502_field_sector7_offset2"}
    distance = min(math.dist(job[endpoint][:2], training_input["tasks"][name]["job"][source][:2])
                   for name in names for endpoint in ENDPOINTS for source in ENDPOINTS)
    assert distance > 2.6
    return spec, distance


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("A frozen reference evaluation cannot update its policy")

    guard()
    for path in (training.DOC, RESET / "audit_recovery"):
        assert sync.read(path / "EXECUTION.json")["audit_pass"]
        assert sync.read(path / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    assert sync.read(training.RUN / "main_result.json")["row"]["safe"]
    spec, distance = locked_job()
    job = spec["job"]
    assert job["case"]["step_cap"] == auth["max_physics"] == 34697
    contract = {"tasks": {TASK: spec}}
    panel, logic, _, factory = donor.study.modules()
    learner = logic.L
    torch = learner.torch
    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
    assert sync.file_sha(donor.DONOR) == auth["donor_checkpoint_sha256"]
    saved = torch.load(donor.DONOR, map_location="cpu", weights_only=True)
    assert learner.M.digest(saved) == auth["donor_full_state_sha256"]
    actor = learner.make_actor()
    learner.set_adapters(actor, saved["adapters"])
    actor.requires_grad_(False)
    assert actor.phash() == saved["policy_hash"] == auth["source_policy_sha256"]
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    if audit:
        assert sync.read(RUN / "INPUT_CONTRACT.json") == contract
        assert sync.read(RUN / "RUNTIME_CONTRACT.json") == runtime
        logic.Native.start = logic.Native.collect = forbid
    else:
        panel.P.save(RUN / "INPUT_CONTRACT.json", contract)
        panel.P.save(RUN / "RUNTIME_CONTRACT.json", runtime)
        logic.Native.start(donor.study.CPU - 8, deadline)
    try:
        if not audit:
            assert panel.collect(logic, actor, TASK, job, 0, deadline, cancel=True,
                                 check_resources=guard, record_slot=donor.study.SLOT) == "ZERO_STEP_PASS"
            panel.collect(logic, actor, TASK, job, 0, deadline, check_resources=guard,
                          record_slot=donor.study.SLOT)
        row = panel.read_episode(logic, actor, RUN / "episode_00.npz", TASK, job, record_slot=donor.study.SLOT)
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()
    return dict(state="NORTHEAST_FROZEN_REFERENCE_COMPLETE", row=row, policy_sha256=actor.phash(),
                min_training_endpoint_distance_m=distance,
                native_physics_steps=row["physics"], optimizer_steps=0,
                duration_contract=dict(native=1, physics=row["physics"], commands=4),
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolation)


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
