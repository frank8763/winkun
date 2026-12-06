"""Test one safe-prefix goal using its own deterministic source actor."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

import supervise_model_validation as supervisor
import t835_prefix_conditioning_pair as pairing
import t836_prefix_command_diagnosis as diagnosis
from t822_new_command_identity import commands
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded


prefix = pairing.prefix
donor = prefix.donor
study = donor.study
DOC = pairing.DOC.with_name("t837_deterministic_donor_goal")
RUN = pairing.RUN.with_name("t837_deterministic_donor_goal")
TASK = "t834_training_prefix_3"
CAP = 34697


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    guard()
    assert sync.read(diagnosis.DOC / "EXECUTION.json")["audit_pass"]
    assert sync.read(diagnosis.DOC / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    row = sync.read(diagnosis.RUN / "main_result.json")["recorded"][2]
    assert row["task"] == TASK and row["source_mode_vs_executed_label"]["different_rows"] == 0
    assert row["source_policy"] == auth["source_policy_sha256"]
    planned = sync.read(prefix.RUN / "INPUT_CONTRACT.json")["tasks"][TASK]["job"]
    with np.load(donor.RUN / "episode_00.npz", allow_pickle=False) as original, np.load(
            prefix.RUN / "prefix_02.npz", allow_pickle=False) as replay:
        observed = replay["states"]
        n = len(observed)
        assert n == 142 and np.array_equal(original["actions"][:n], replay["actions"])
        assert np.array_equal(original["initial_native_integration"], replay["initial_native_integration"])
        relabel = original["states"][:n].copy()
        assert np.array_equal(relabel[:, pairing.KEEP], observed[:, pairing.KEEP])
        relabel[:, pairing.GOALS] = observed[:, pairing.GOALS]
        job = dict(planned, case=dict(planned["case"], step_cap=CAP), initial_contract=dict(
            initial120_sha256=pairing.sha(relabel[0]), integration_sha256=pairing.sha(replay["initial_native_integration"]),
            scene_sha256=replay["scene"].item(), goal_xy=replay["task_goal_xy"].tolist()))
        label = replay["actions"]
        original_history = original["states"][:n].copy()

    panel, logic, _, factory = study.modules()
    learner = logic.L
    torch = learner.torch

    def forbid(*_args, **_kwargs):
        raise RuntimeError("The deterministic donor must remain frozen")

    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
    assert sync.file_sha(donor.DONOR) == auth["donor_checkpoint_sha256"]
    saved = torch.load(donor.DONOR, map_location="cpu", weights_only=True)
    assert learner.M.digest(saved) == auth["donor_full_state_sha256"]
    actor = learner.make_actor()
    learner.set_adapters(actor, saved["adapters"])
    actor.requires_grad_(False)
    assert actor.phash() == auth["source_policy_sha256"] == saved["policy_hash"]
    assert commands(actor, torch, original_history).tobytes() == label.tobytes()
    fixed_history = diagnosis.metrics(commands(actor, torch, relabel), label)
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    if audit:
        assert sync.read(RUN / "INPUT_CONTRACT.json") == job
        assert sync.read(RUN / "RUNTIME_CONTRACT.json") == runtime
        logic.Native.start = logic.Native.collect = forbid
    else:
        panel.P.save(RUN / "INPUT_CONTRACT.json", job)
        panel.P.save(RUN / "RUNTIME_CONTRACT.json", runtime)
        logic.Native.start(study.CPU - 8, deadline)
    try:
        if not audit:
            assert panel.collect(logic, actor, TASK, job, 0, deadline, cancel=True,
                                 check_resources=guard, record_slot=study.SLOT) == "ZERO_STEP_PASS"
            panel.collect(logic, actor, TASK, job, 0, deadline, check_resources=guard, record_slot=study.SLOT)
        outcome = panel.read_episode(logic, actor, RUN / "episode_00.npz", TASK, job, record_slot=study.SLOT)
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()
    return dict(state="DETERMINISTIC_DONOR_SHORT_GOAL_COMPLETE", fixed_history=fixed_history,
                row=outcome, training_label_eligible=outcome["safe"], native_physics_steps=outcome["physics"],
                optimizer_steps=0, duration_contract=dict(native=1, physics=outcome["physics"], commands=4),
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
