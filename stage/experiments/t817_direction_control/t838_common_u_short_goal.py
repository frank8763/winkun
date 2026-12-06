"""Qualify the fixed common U on the deterministic donor's training goal."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

import supervise_model_validation as supervisor
import t837_deterministic_donor_goal as prior
from t822_new_command_identity import commands
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded


DOC = prior.DOC.with_name("t838_common_u_short_goal")
RUN = prior.RUN.with_name("t838_common_u_short_goal")


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Frozen U qualification prohibits updates")

    guard()
    assert sync.read(prior.DOC / "EXECUTION.json")["audit_pass"]
    assert sync.read(prior.DOC / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    control = sync.read(prior.RUN / "main_result.json")["row"]
    assert control["safe"] and control["decisions"] == 132 and control["task"] == prior.TASK
    source = prior.RUN / "episode_00.npz"
    assert sync.file_sha(source) == control["raw_sha256"]
    job = sync.read(prior.RUN / "INPUT_CONTRACT.json")
    assert job["case"]["step_cap"] == auth["max_physics"]
    panel, logic, _, factory = prior.study.modules()
    learner = logic.L
    torch = learner.torch
    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid

    def load_actor(path, policy):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        actor = learner.make_actor()
        learner.set_adapters(actor, saved["adapters"])
        assert actor.phash() == policy
        return actor.requires_grad_(False)

    donor = load_actor(prior.donor.DONOR, auth["donor_policy_sha256"])
    candidate = load_actor(prior.pairing.PARENT / "U.pt", auth["u_policy_sha256"])
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    assert factory.install(logic) == sync.read(prior.RUN / "RUNTIME_CONTRACT.json")
    with np.load(source, allow_pickle=False) as record:
        states = record["states"]
        labels = record["actions"]
    assert commands(donor, torch, states).tobytes() == labels.tobytes()
    comparison = prior.diagnosis.metrics(commands(candidate, torch, states), labels)
    if audit:
        logic.Native.start = logic.Native.collect = forbid
    if comparison["different_rows"]:
        if not audit:
            logic.Native.start(prior.study.CPU - 8, deadline)
        try:
            if not audit:
                assert panel.collect(logic, candidate, prior.TASK, job, 0, deadline, cancel=True,
                                     check_resources=guard, record_slot=prior.study.SLOT) == "ZERO_STEP_PASS"
                panel.collect(logic, candidate, prior.TASK, job, 0, deadline, check_resources=guard,
                              record_slot=prior.study.SLOT)
            outcome = panel.read_episode(logic, candidate, RUN / "episode_00.npz", prior.TASK, job,
                                         record_slot=prior.study.SLOT)
        finally:
            if not audit:
                assert logic.Native.close() == os.getpid()
        state, native, physics, cost = "U_NATIVE_BASELINE_COMPLETE", 1, outcome["physics"], 4
    else:
        state, native, physics, cost = "U_COMMAND_EQUIVALENCE_WITNESS", 0, 0, 0
        outcome = None
    return dict(state=state, command_check=comparison, row=outcome,
                native_physics_steps=physics, optimizer_steps=0,
                duration_contract=dict(native=native, physics=physics, commands=cost),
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
