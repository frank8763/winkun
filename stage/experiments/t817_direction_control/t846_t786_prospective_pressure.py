"""Run one ordinary on-policy block and check the four archived-safe baselines."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

import supervise_model_validation as supervisor
import t830_training_coverage_pair as ppo
import t842_training_goal_bridge as bridge
import t845_t786_baseline_provenance as baseline
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded


DOC = baseline.DOC.with_name("t846_t786_prospective_pressure")
RUN = baseline.RUN.with_name("t846_t786_prospective_pressure")
EVALUATIONS = baseline.OLD + baseline.NEW
SHORT = bridge.short.original.prior.TASK
TRAINING = (SHORT, bridge.TASK)
SEEDS = (202612068460, 202612068461, 202612068462, 202612068463)
REQUESTS = ((SHORT, SEEDS[0]), (bridge.TASK, SEEDS[1]), (SHORT, SEEDS[2]), (bridge.TASK, SEEDS[3]))


def inputs():
    for folder in (baseline.DOC, bridge.DOC, bridge.short.DOC):
        assert sync.read(folder / "EXECUTION.json")["audit_pass"]
        assert sync.read(folder / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    historical = sync.read(baseline.RUN / "main_result.json")
    assert historical["independent_new_witnesses"] == 2 and historical["old_losses_in_historical_comparison"] == 0
    assert all(pair["after"]["safe"] for pair in historical["paired"])
    assert tuple(pair["after"]["task"] for pair in historical["paired"]) == EVALUATIONS
    short_job = sync.read(bridge.short.RUN / "INPUT_CONTRACT.json")
    mid = sync.read(bridge.RUN / "INPUT_CONTRACT.json")["tasks"][bridge.TASK]["job"]
    mid_job = dict(mid, initial_contract=sync.read(bridge.RUN / "RESET_IDENTITY.json"))
    assert short_job["id"] == SHORT and mid_job["id"] == bridge.TASK
    assert short_job["initial_contract"]["integration_sha256"] == mid_job["initial_contract"]["integration_sha256"]
    assert short_job["initial_contract"]["goal_xy"] != mid_job["initial_contract"]["goal_xy"]
    assert set(TRAINING).isdisjoint(EVALUATIONS)
    old_contract = sync.read(baseline.T786 / "INPUT_CONTRACT.json")["tasks"]
    contract = {SHORT: dict(job=short_job), bridge.TASK: dict(job=mid_job)}
    contract.update({task: old_contract[task] for task in EVALUATIONS})
    return dict(tasks=contract, requests=[list(row) for row in REQUESTS], evaluation_order=list(EVALUATIONS)), historical


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    guard()
    assert auth["seeds"] == list(SEEDS)
    contract, historical = inputs()
    panel, logic, _, factory = ppo.study.modules()
    learner = logic.L
    torch = learner.torch
    path = baseline.NATIVE / "after_batch_4.pt"
    assert sync.file_sha(path) == auth["parent_checkpoint_sha256"]
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert learner.M.digest(saved) == auth["parent_state_sha256"]
    before = ppo.study.clone_state(learner, saved)[0].requires_grad_(False)
    assert before.phash() == auth["parent_policy_sha256"] == historical["after_policy_sha256"]
    panel.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    ppo.RUN = RUN
    if audit:
        def forbid_native(*_args, **_kwargs):
            raise RuntimeError("Independent audit only reads the saved native records")

        logic.Native.start = logic.Native.collect = forbid_native
        assert sync.read(RUN / "INPUT_CONTRACT.json") == contract
        assert sync.read(RUN / "RUNTIME_CONTRACT.json") == runtime
    else:
        panel.P.save(RUN / "INPUT_CONTRACT.json", contract)
        panel.P.save(RUN / "RUNTIME_CONTRACT.json", runtime)

    @contextmanager
    def worker(name):
        if audit:
            yield
            return
        directory = RUN / name
        directory.mkdir()
        previous_output = logic.C.OUT
        logic.C.OUT = directory
        backward, step = torch.Tensor.backward, torch.optim.Adam.step
        try:
            logic.Native.start(ppo.study.CPU - 8, deadline)
            try:
                yield
            finally:
                assert logic.Native.close() == os.getpid()
        finally:
            torch.Tensor.backward, torch.optim.Adam.step = backward, step
            logic.C.OUT = previous_output

    def check_reset(task, actor):
        guard()
        if not audit:
            job = contract["tasks"][task]["job"]
            assert panel.collect(logic, actor, task, job, 0, deadline, cancel=True,
                                 check_resources=guard, record_slot=ppo.study.SLOT) == "ZERO_STEP_PASS"

    def collect(task, actor, index, seed=None):
        guard()
        job = contract["tasks"][task]["job"]
        if not audit:
            panel.collect(logic, actor, task, job, index, deadline, check_resources=guard,
                          record_slot=ppo.study.SLOT, policy_seed=seed)
        file = RUN / f"episode_{index:02d}.npz"
        row = panel.read_episode(logic, actor, file, task, job, record_slot=ppo.study.SLOT, policy_seed=seed)
        if not audit:
            panel.P.save(RUN / f"completed_{index:02d}.json", dict(row, seed=seed))
        return row, file

    training, records = [], []
    with worker("training_worker"):
        for task in TRAINING:
            check_reset(task, before)
        for index, (task, seed) in enumerate(REQUESTS):
            row, file = collect(task, before, index, seed)
            training.append(dict(row, seed=seed))
            records.append(panel.restore_record(logic, logic.load(file)))

    arm = ppo.study.clone_state(learner, saved)
    checkpoint = ppo.frozen_value_ppo(panel, logic, arm, "ordinary", training, records, audit, guard)
    reloaded_path = panel.P.checked(dict(path=str(RUN / "ordinary.pt"), sha256=checkpoint["file_sha256"]))
    reloaded = torch.load(reloaded_path, map_location="cpu", weights_only=True)
    assert learner.M.digest(reloaded) == checkpoint["state_sha256"]
    updated = ppo.study.clone_state(learner, reloaded)[0].requires_grad_(False)
    assert updated.phash() == checkpoint["policy_sha256"]
    evaluations = []
    if updated.phash() != before.phash():
        with worker("evaluation_worker"):
            for index, task in enumerate(EVALUATIONS, start=len(training)):
                check_reset(task, updated)
                row, _ = collect(task, updated, index)
                evaluations.append(row)

    physics = sum(row["physics"] for row in (*training, *evaluations))
    commands = len(training) + len(TRAINING) + 2 + (2 * len(evaluations) + 2 if evaluations else 0)
    assert physics <= auth["max_physics"] and commands <= auth["max_commands"]
    return dict(state="ORDINARY_T786_PRESSURE_COMPLETE" if evaluations else "UNCHANGED_POLICY_NO_NEW_EVALUATION",
                training=training, evaluations=evaluations, checkpoint=checkpoint,
                old_losses=[row["task"] for row in evaluations if row["task"] in baseline.OLD and not row["safe"]],
                new_retained=[row["task"] for row in evaluations if row["task"] in baseline.NEW and row["safe"]],
                native_physics_steps=physics, optimizer_steps=4,
                duration_contract=dict(native=len(training) + len(evaluations), physics=physics, commands=commands),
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
