"""Fit and evaluate the T830 pair from the six backed-up training captures."""

import argparse
import json
import os
from pathlib import Path
import time

import supervise_model_validation as supervisor
import t830_training_coverage_pair as experiment
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded


CAPTURE = experiment.RUN
DOC = experiment.DOC / "captured_training_recovery"
RUN = CAPTURE.with_name("t830_training_coverage_recovery")


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    guard()
    assert sync.read(experiment.DOC / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    contract = json.loads(json.dumps(experiment.load_inputs()))
    assert sync.read(CAPTURE / "INPUT_CONTRACT.json") == contract
    panel, logic, _, factory = experiment.study.modules()
    p, learner = panel.P, logic.L
    parent = p.read(experiment.PARENT / "main_result.json")["checkpoints"]["U"]
    checkpoint = p.checked(dict(path=str(experiment.PARENT / "U.pt"), sha256=parent["file_sha256"]))
    saved = learner.torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert learner.M.digest(saved) == parent["state_sha256"]
    before = experiment.study.clone_state(learner, saved)[0]
    assert before.phash() == parent["policy_sha256"] == auth["parent_policy_sha256"]
    before.requires_grad_(False)

    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    assert sync.read(CAPTURE / "RUNTIME_CONTRACT.json") == runtime
    if audit:
        assert sync.read(RUN / "INPUT_CONTRACT.json") == contract
        assert sync.read(RUN / "RUNTIME_CONTRACT.json") == runtime
    else:
        p.save(RUN / "INPUT_CONTRACT.json", contract)
        p.save(RUN / "RUNTIME_CONTRACT.json", runtime)

    training_rows, records = [], []
    for index, (task, seed) in enumerate(experiment.TRAIN_REQUESTS):
        guard()
        path = CAPTURE / f"episode_{index:02d}.npz"
        job = contract["tasks"][task]["job"]
        row = panel.read_episode(logic, before, path, task, job, record_slot=experiment.study.SLOT,
                                 policy_seed=seed)
        assert dict(row, seed=seed) == sync.read(CAPTURE / f"training_{index:02d}.json")
        training_rows.append(dict(row, seed=seed))
        records.append(panel.restore_record(logic, logic.load(path)))

    experiment.RUN = RUN
    actors, checkpoints = {}, {}
    for name, slots in experiment.SLOTS.items():
        arm = experiment.study.clone_state(learner, saved)
        checkpoints[name] = experiment.frozen_value_ppo(
            panel, logic, arm, name, [training_rows[i] for i in slots], [records[i] for i in slots], audit, guard)
        entry = checkpoints[name]
        path = p.checked(dict(path=str(RUN / f"{name}.pt"), sha256=entry["file_sha256"]))
        persisted = learner.torch.load(path, map_location="cpu", weights_only=True)
        assert learner.M.digest(persisted) == entry["state_sha256"]
        actor = experiment.study.clone_state(learner, persisted)[0]
        assert actor.phash() == entry["policy_sha256"]
        actors[name] = actor.requires_grad_(False)

    if not audit:
        logic.Native.start(experiment.study.CPU - 8, deadline)
    evaluations = []
    try:
        for task in (*experiment.OLD, *experiment.NEW):
            for name, actor in actors.items():
                guard()
                index = len(evaluations)
                job = contract["tasks"][task]["job"]
                if not audit:
                    panel.collect(logic, actor, task, job, index, deadline, check_resources=guard,
                                  record_slot=experiment.study.SLOT)
                row = panel.read_episode(logic, actor, RUN / f"episode_{index:02d}.npz", task, job,
                                         record_slot=experiment.study.SLOT)
                evaluations.append(dict(row, arm=name, policy_sha256=actor.phash()))
                if not audit:
                    p.save(RUN / f"completed_{index:02d}.json", evaluations[-1])
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()
    physics = sum(row["physics"] for row in evaluations)
    training_physics = sum(row["physics"] for row in training_rows)
    assert len(evaluations) == auth["max_native"] and physics <= auth["max_physics"]
    assert len(evaluations) + 2 <= auth["max_commands"]
    passes = {arm: all(row["safe"] for row in evaluations if row["arm"] == arm) for arm in experiment.ARMS}
    return dict(state="MATCHED_COVERAGE_COMPLETE", gate_pass=passes["coverage"],
                coverage_only_pass=passes["coverage"] and not passes["nominal"], training_rows=training_rows,
                rows=evaluations, checkpoints=checkpoints, captured_training_physics_steps=training_physics,
                native_physics_steps=physics, optimizer_steps=8,
                duration_contract=dict(native=len(evaluations), physics=physics, commands=len(evaluations) + 2),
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
