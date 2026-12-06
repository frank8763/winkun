"""Compare original and achieved goal conditioning on identical safe action prefixes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import supervise_model_validation as supervisor
import t834_safe_prefix_qualification as prefix
from new_skill_round_journal import Journal
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded
from t830_training_coverage_pair import PARENT, OLD, NEW, RESET_EVAL


ROOT = prefix.ROOT
DOC = prefix.DOC.with_name("t835_prefix_conditioning_pair")
RUN = prefix.RUN.with_name("t835_prefix_conditioning_pair")
GOALS = np.array([48, 49, 50, 51, 52, 72, 73, 84, 85, 96, 97, 108, 109])
CLOCK = 112
KEEP = np.setdiff1d(np.arange(120), np.r_[GOALS, CLOCK])
ARMS = ("original_goal", "achieved_goal")
SHORT = "t834_training_prefix_1"
STEPS = 4


def inputs():
    assert sync.read(prefix.DOC / "EXECUTION.json")["audit_pass"]
    assert sync.read(prefix.DOC / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    r = sync.read(prefix.RUN / "main_result.json")
    assert len(r["rows"]) == 3 and all(row["safe"] for row in r["rows"])
    training_jobs = sync.read(prefix.RUN / "INPUT_CONTRACT.json")["tasks"]
    data = {arm: [] for arm in ARMS}
    short_job = None
    for i, ((source, _), row) in enumerate(zip(prefix.SOURCES, r["rows"], strict=True)):
        with np.load(source, allow_pickle=False) as original, np.load(
                prefix.RUN / f"prefix_{i:02d}.npz", allow_pickle=False) as replay:
            n = len(replay["states"])
            before, relabel = original["states"][:n], replay["states"]
            raw = original["raw_actions"][:n]
            assert np.array_equal(before[:, KEEP], relabel[:, KEEP])
            assert np.array_equal(raw.clip(-1, 1).astype("f4"), replay["actions"])
            steps = np.r_[0, replay["native_counts"].cumsum()[:-1]]
            assert np.array_equal(before[:, CLOCK], (1 - steps/34697).astype("f4"))
            assert np.array_equal(relabel[:, CLOCK], (1 - steps/15000).astype("f4"))
            after = before.copy()
            after[:, GOALS] = relabel[:, GOALS]
            assert not np.array_equal(before[:, GOALS], after[:, GOALS])
            for arm, states in zip(ARMS, (before, after), strict=True):
                data[arm].append(dict(task=row["task"], states=states, actions=replay["actions"], raw=raw))
            if row["task"] == SHORT:
                planned = training_jobs[SHORT]["job"]
                short_job = dict(planned, case=dict(planned["case"], step_cap=34697), initial_contract=dict(
                    initial120_sha256=sha(relabel[0]),
                    integration_sha256=sha(replay["initial_native_integration"]),
                    scene_sha256=replay["scene"].item(), goal_xy=replay["task_goal_xy"].tolist()))
    assert short_job is not None
    assert sum(len(row["states"]) for row in data[ARMS[0]]) == 427
    old = sync.read(PARENT / "INPUT_CONTRACT.json")["tasks"]
    jobs = {SHORT: dict(job=short_job)} | {task: old[task] for task in OLD} | sync.read(RESET_EVAL)["tasks"]
    return data, dict(tasks=jobs)


def sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def fit(panel, logic, saved, name, data, audit, guard):
    learner, torch = logic.L, logic.L.torch
    arm = prefix.donor.study.clone_state(learner, saved)
    actor, value, adam, value_adam = arm
    params = tuple(learner.M.L.variables(actor))
    fixed = learner.M.L.fixed_hash(actor)
    value_hash = learner.M.digest(value.state_dict())
    value_adam_hash = learner.M.digest(value_adam.state_dict())
    before_count = {int(state["step"]) for state in adam.state.values()}
    assert len(before_count) == 1
    before = torch.nn.utils.parameters_to_vector(params).detach().clone()
    batches = [(learner.M.features(actor, item, item["task"], sha(item["states"])),
                torch.from_numpy(item["raw"])) for item in data]
    journal = Journal(RUN, name, audit, torch)

    def loss():
        return -torch.stack([learner.density(learner.M.location(actor, features), raw).mean()
                             for features, raw in batches]).mean()

    with torch.no_grad():
        initial_loss = float(loss())
    for i in range(STEPS):
        guard()
        adam.zero_grad(set_to_none=True)
        loss().backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        journal.gradients("actor_gradient", i, params)
        adam.step()
        journal.tensor("actor_vector", i, torch.nn.utils.parameters_to_vector(params).detach(), exact=True)
    assert {int(state["step"]) for state in adam.state.values()} == {next(iter(before_count)) + STEPS}
    assert learner.M.L.fixed_hash(actor) == fixed
    assert learner.M.digest(value.state_dict()) == value_hash
    assert learner.M.digest(value_adam.state_dict()) == value_adam_hash
    with torch.no_grad():
        report = dict(initial_nll=initial_loss, final_nll=float(loss()),
                      actor_delta_l2=float((torch.nn.utils.parameters_to_vector(params) - before).norm()))
    path = RUN / f"{name}_FIT.json"
    if audit:
        reference = sync.read(path)
        assert all(np.isclose(value, reference[key], rtol=1e-12, atol=1e-12) for key, value in report.items())
        report = reference
    else:
        panel.P.save(path, report)
    checkpoint = prefix.donor.study.save_checkpoint(panel.P, learner, RUN, name, arm, audit)
    return checkpoint, report


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    guard()
    data, contract = inputs()
    panel, logic, _, factory = prefix.donor.study.modules()
    p, learner = panel.P, logic.L
    parent = sync.read(PARENT / "main_result.json")["checkpoints"]["U"]
    file = p.checked(dict(path=str(PARENT / "U.pt"), sha256=parent["file_sha256"]))
    saved = learner.torch.load(file, map_location="cpu", weights_only=True)
    assert learner.M.digest(saved) == parent["state_sha256"]
    base = prefix.donor.study.clone_state(learner, saved)[0].requires_grad_(False)
    assert base.phash() == auth["parent_policy_sha256"] == parent["policy_sha256"]
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    if audit:
        assert sync.read(RUN / "INPUT_CONTRACT.json") == contract
        assert sync.read(RUN / "RUNTIME_CONTRACT.json") == runtime
    else:
        p.save(RUN / "INPUT_CONTRACT.json", contract)
        p.save(RUN / "RUNTIME_CONTRACT.json", runtime)

    actors = {"parent": base}
    checkpoints, fits = {}, {}
    for name in ARMS:
        checkpoint, fits[name] = fit(panel, logic, saved, name, data[name], audit, guard)
        checkpoints[name] = checkpoint
        path = p.checked(dict(path=str(RUN / f"{name}.pt"), sha256=checkpoint["file_sha256"]))
        stored = learner.torch.load(path, map_location="cpu", weights_only=True)
        assert learner.M.digest(stored) == checkpoint["state_sha256"]
        actor = prefix.donor.study.clone_state(learner, stored)[0]
        assert actor.phash() == checkpoint["policy_sha256"]
        actors[name] = actor.requires_grad_(False)

    if not audit:
        logic.Native.start(prefix.donor.study.CPU - 8, deadline)
    rows = []
    order = [(SHORT, name) for name in ("parent", *ARMS)]
    order += [(task, name) for task in (*OLD, *NEW) for name in ARMS]
    try:
        for i, (task, name) in enumerate(order):
            guard()
            actor = actors[name]
            job = contract["tasks"][task]["job"]
            path = RUN / f"episode_{i:02d}.npz"
            if not audit:
                panel.collect(logic, actor, task, job, i, deadline, check_resources=guard,
                              record_slot=prefix.donor.study.SLOT)
            row = panel.read_episode(logic, actor, path, task, job, record_slot=prefix.donor.study.SLOT)
            rows.append(dict(row, arm=name, policy_sha256=actor.phash()))
            if not audit:
                p.save(RUN / f"completed_{i:02d}.json", rows[-1])
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()
    physics = sum(row["physics"] for row in rows)
    assert len(rows) == auth["max_native"] and physics <= auth["max_physics"]
    commands = len(rows) + 2
    assert commands == auth["max_commands"]
    short_pass = {row["arm"]: row["safe"] for row in rows if row["task"] == SHORT}
    panel_pass = {name: all(row["safe"] for row in rows if row["arm"] == name and row["task"] != SHORT)
                  for name in ARMS}
    return dict(state="MATCHED_PREFIX_CONDITIONING_COMPLETE", short_goal_pass=short_pass,
                independent_panel_pass=panel_pass, gate_pass=panel_pass["achieved_goal"],
                achieved_only_pass=panel_pass["achieved_goal"] and not panel_pass["original_goal"],
                training_rows=427, fits=fits, checkpoints=checkpoints, rows=rows,
                native_physics_steps=physics, optimizer_steps=len(ARMS)*STEPS,
                duration_contract=dict(native=len(rows), physics=physics, commands=commands),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("supervise", "audit"):
        mode.add_argument(f"--{flag}", action="store_true")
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
