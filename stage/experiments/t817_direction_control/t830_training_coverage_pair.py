"""Compare a fixed two-reset PPO batch with a matched nominal-reset batch."""

import argparse
import json
from pathlib import Path
import time

import supervise_model_validation as supervisor
from new_skill_round_journal import Journal
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded
import three_arm_overnight as study
from t821_replay_history_closed_loop import ROOT, SOURCE
from t829_training_coverage_resets import ADDED, ORIGIN


DOC = ROOT / "stage/docs/day_20261206/t830_training_coverage_pair"
RUN = ROOT / "stage/runs/t817_direction_control/t830_training_coverage_pair"
TRAINING = DOC.with_name("t829_training_coverage_resets")
RESET_EVAL = DOC.with_name("t827_prospective_resets") / "VERIFIED_RESET_INPUTS.json"
PARENT = SOURCE / "block-2"
ARMS = ("nominal", "coverage")
OLD = ("dev_task6_21", "hold_task6_06")
NEW = ("t827_field_northeast", "t827_field_southwest")
SEEDS = (202612068301, 202612068302, 202612068303, 202612068304)
SLOTS = {"nominal": (0, 1, 2, 3), "coverage": (0, 4, 2, 5)}
TRAIN_REQUESTS = tuple((ORIGIN, seed) for seed in SEEDS) + ((ADDED, SEEDS[1]), (ADDED, SEEDS[3]))


def load_inputs():
    assert sync.read(TRAINING / "EXECUTION.json")["audit_pass"]
    assert sync.read(TRAINING / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    training = sync.read(TRAINING / "VERIFIED_TRAINING_INPUTS.json")
    assert training["state"] == "TRAINING_RESET_IDENTITIES_INDEPENDENTLY_VERIFIED"
    assert tuple(training["tasks"]) == (ORIGIN, ADDED)
    old = sync.read(PARENT / "INPUT_CONTRACT.json")["tasks"]
    new = sync.read(RESET_EVAL)["tasks"]
    assert tuple(new) == NEW
    evaluation = {task: old[task] for task in OLD} | new
    assert set(training["tasks"]).isdisjoint(evaluation)
    jobs = training["tasks"] | evaluation
    return dict(tasks=jobs, eval_order=[*OLD, *NEW], training_requests=TRAIN_REQUESTS,
                training_slots={arm: list(slots) for arm, slots in SLOTS.items()})


def frozen_value_ppo(panel, logic, arm, name, rows, records, audit, guard):
    learner, torch = logic.L, logic.L.torch
    actor, value, adam, value_adam = arm
    params = tuple(learner.M.L.variables(actor))
    fixed = learner.M.L.fixed_hash(actor)
    value_hash = learner.M.digest(value.state_dict())
    value_adam_hash = learner.M.digest(value_adam.state_dict())
    before = {int(state["step"]) for state in adam.state.values()}
    assert len(before) == 1
    groups = panel.E.common_batch(learner, actor, value, records, rows)
    journal = Journal(RUN, name, audit, torch)
    lengths = [group[-1].numel() for group in groups]
    advantages = journal.tensor("advantages", 0, torch.cat([group[-1] for group in groups]))
    groups = [(*group[:-1], advantage) for group, advantage in zip(groups, advantages.split(lengths), strict=True)]
    for step in range(4):
        guard()
        adam.zero_grad(set_to_none=True)
        losses = []
        for features, raw, old_density, _, advantage in groups:
            ratio = (learner.density(learner.M.location(actor, features), raw) - old_density).exp()
            if step == 0:
                assert float((ratio.detach() - 1).abs().max()) < 1e-10
            losses.append(-torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage).sum() / 512)
        loss = torch.stack(losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        journal.gradients("actor_gradient", step, params)
        adam.step()
        vector = torch.nn.utils.parameters_to_vector(params).detach()
        journal.tensor("actor_vector", step, vector, exact=True)
    assert {int(state["step"]) for state in adam.state.values()} == {next(iter(before)) + 4}
    assert learner.M.L.fixed_hash(actor) == fixed
    assert learner.M.digest(value.state_dict()) == value_hash
    assert learner.M.digest(value_adam.state_dict()) == value_adam_hash
    return study.save_checkpoint(panel.P, learner, RUN, name, arm, audit)


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time() + limit)

    def guard():
        guarded(deadline)

    guard()
    raw = load_inputs()
    contract = json.loads(json.dumps(raw))
    assert auth["seeds"] == list(SEEDS)
    panel, logic, _, factory = study.modules()
    p, learner = panel.P, logic.L
    parent = p.read(PARENT / "main_result.json")["checkpoints"]["U"]
    checkpoint = p.checked(dict(path=str(PARENT / "U.pt"), sha256=parent["file_sha256"]))
    saved = learner.torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert learner.M.digest(saved) == parent["state_sha256"]
    before = study.clone_state(learner, saved)[0]
    assert before.phash() == parent["policy_sha256"] == auth["parent_policy_sha256"]
    before.requires_grad_(False)

    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    if audit:
        assert sync.read(RUN / "INPUT_CONTRACT.json") == contract
        assert sync.read(RUN / "RUNTIME_CONTRACT.json") == runtime
    else:
        p.save(RUN / "INPUT_CONTRACT.json", contract)
        p.save(RUN / "RUNTIME_CONTRACT.json", runtime)
        logic.Native.start(study.CPU - 8, deadline)

    def check_reset(task, actor):
        guard()
        if not audit:
            job = contract["tasks"][task]["job"]
            assert panel.collect(logic, actor, task, job, 0, deadline, cancel=True,
                                 check_resources=guard, record_slot=study.SLOT) == "ZERO_STEP_PASS"

    def collect(task, actor, index, seed=None):
        guard()
        job = contract["tasks"][task]["job"]
        if not audit:
            panel.collect(logic, actor, task, job, index, deadline, check_resources=guard,
                          record_slot=study.SLOT, policy_seed=seed)
        path = RUN / f"episode_{index:02d}.npz"
        row = panel.read_episode(logic, actor, path, task, job, record_slot=study.SLOT, policy_seed=seed)
        return path, row

    training_rows, records, evaluations, checkpoints = [], [], [], {}
    try:
        for task in (ORIGIN, ADDED):
            check_reset(task, before)
        for index, (task, seed) in enumerate(TRAIN_REQUESTS):
            path, row = collect(task, before, index, seed)
            training_rows.append(dict(row, seed=seed))
            records.append(panel.restore_record(logic, logic.load(path)))
            if not audit:
                p.save(RUN / f"training_{index:02d}.json", training_rows[-1])
        actors = {}
        for name, slots in SLOTS.items():
            arm = study.clone_state(learner, saved)
            checkpoints[name] = frozen_value_ppo(panel, logic, arm, name, [training_rows[i] for i in slots],
                                                 [records[i] for i in slots], audit, guard)
            entry = checkpoints[name]
            path = p.checked(dict(path=str(RUN / f"{name}.pt"), sha256=entry["file_sha256"]))
            persisted = learner.torch.load(path, map_location="cpu", weights_only=True)
            assert learner.M.digest(persisted) == entry["state_sha256"]
            actor = study.clone_state(learner, persisted)[0]
            assert actor.phash() == entry["policy_sha256"]
            actors[name] = actor.requires_grad_(False)
        for task in (*OLD, *NEW):
            check_reset(task, actors["nominal"])
            for name, actor in actors.items():
                index = len(training_rows) + len(evaluations)
                _, row = collect(task, actor, index)
                evaluations.append(dict(row, arm=name, policy_sha256=actor.phash()))
                if not audit:
                    p.save(RUN / f"completed_{index:02d}.json", evaluations[-1])
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()
    physics = sum(row["physics"] for row in (*training_rows, *evaluations))
    commands = len(training_rows) + len(evaluations) + len(contract["tasks"]) + 2
    assert physics <= auth["max_physics"] and commands == auth["max_commands"]
    assert len(training_rows) + len(evaluations) == auth["max_native"]
    passes = {arm: all(row["safe"] for row in evaluations if row["arm"] == arm) for arm in ARMS}
    return dict(state="MATCHED_COVERAGE_COMPLETE", gate_pass=passes["coverage"],
                coverage_only_pass=passes["coverage"] and not passes["nominal"],
                training_rows=training_rows, rows=evaluations, checkpoints=checkpoints,
                native_physics_steps=physics, optimizer_steps=8,
                duration_contract=dict(native=14, physics=physics, commands=commands),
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
