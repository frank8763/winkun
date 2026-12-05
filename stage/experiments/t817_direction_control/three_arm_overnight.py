"""Run one bounded matched U/K/C PPO block or the archived qualification."""

import argparse
import copy
import io
import json
import os
import time

import numpy as np

from calibrate_three_arm_kl import means, measure
from command_box import closest_point, linearized_old_bounds
from g_seed0_pressure import CPU, PRIOR, ROOT, SOURCE, check_resources as isolated, modules
from independent_stress_batch import checkpoint, evidence
from new_skill_continual_round import checkpoint_differences
from new_skill_pair_panel import OLD, QUAL_DOC, QUAL_RUN
from new_skill_round_journal import Journal
from new_skill_shared_batch import DOC as SHARED_DOC, RUN as SHARED_RUN, SEEDS as SHARED_SEEDS
from new_skill_update_preflight import primitive
from supervise_model_validation import wait_for_clear_cores


DOC = ROOT / "stage/docs/day_20261205/t817_direction_control/three_arm_protocol"
OUTPUT = ROOT / "stage/runs/t817_direction_control/three_arm_overnight"
ARMS = ("U", "K", "C")
SLOT = 768 * 1024


def paths(label):
    return DOC / "overnight" / label, OUTPUT / label


def unchanged_parent(learner, p, logic, original, contract):
    expected = contract["inputs"]
    p.checked(dict(path=str(SOURCE/"rescue_parameters.npy"), sha256=expected["reference_vector_file_sha256"]))
    p.checked(dict(path=str(ROOT/"stage/runs/t792_fixed_batch_gate/after_W_prime.pt"),
                   sha256=expected["warm_checkpoint_file_sha256"]))
    warm = checkpoint(logic, evidence(p), p)
    assert learner.M.digest(warm) == expected["warm_checkpoint_state_sha256"]
    actor, value, adam, v_adam = learner.make()
    vector = np.load(SOURCE/"rescue_parameters.npy", allow_pickle=False)
    original.copy_vector(learner.torch, learner.M.L.variables(actor), learner.torch.from_numpy(vector))
    assert actor.phash() == expected["reference_actor_sha256"]
    value.load_state_dict(warm["value"])
    adam.load_state_dict(warm["actor_opt"])
    v_adam.load_state_dict(warm["value_opt"])
    return actor, value, adam, v_adam


def clone_state(learner, state):
    actor, value, adam, v_adam = learner.make()
    learner.set_adapters(actor, state["adapters"])
    value.load_state_dict(state["value"])
    adam.load_state_dict(copy.deepcopy(state["actor_opt"]))
    v_adam.load_state_dict(copy.deepcopy(state["value_opt"]))
    assert learner.M.digest(learner.checkpoint((actor, value, adam, v_adam))) == learner.M.digest(state)
    return actor, value, adam, v_adam


def metric(logic, original, actor, groups, anchor_states, reference):
    return dict(measure(reference, means(logic.L, actor, anchor_states)),
                ppo=original.projection.ppo_objective(logic.L, actor, groups))


def project(logic, original, actor, params, proposal, groups, anchor, floor, name, auth, guard):
    learner, torch = logic.L, logic.L.torch
    vector = torch.nn.utils.parameters_to_vector
    states, features, reference, commands = anchor
    limit = auth["kl_mean_limit"] if name == "K" else auth["executed_max_limit"]
    field = "kl_mean" if name == "K" else "max_executed_delta"
    radius = auth["shared_projection_radius"]
    trace = []
    for attempt in range(auth["shared_max_linear_proposals"]+1):
        guard()
        offset = (vector(params).detach()-proposal).numpy()
        measured = metric(logic, original, actor, groups, states, reference)
        accepted = bool(measured[field] <= limit and measured["ppo"] >= floor and np.linalg.norm(offset) <= radius)
        trace.append(dict(measured, accepted=accepted, correction_norm=float(np.linalg.norm(offset))))
        if accepted or attempt == auth["shared_max_linear_proposals"]:
            return accepted, trace
        raw = learner.M.location(actor, features)
        if name == "K":
            kl = (raw-torch.from_numpy(reference)).square().sum(-1).mean()/(2*auth["sigma"]**2)
            gradient = vector(torch.autograd.grad(kl, params)).detach().numpy()
            rows = -gradient[None, :]
            bounds = np.array([measured["kl_mean"]-limit-gradient @ offset])
        else:
            jac = []
            for i, component in enumerate(raw.flatten()):
                if i % 32 == 0:
                    guard()
                value = torch.autograd.grad(component, params, retain_graph=i < raw.numel()-1)
                jac.append(vector(value).detach().numpy())
            rows, bounds = linearized_old_bounds(np.stack(jac), raw.detach().numpy().flatten(),
                                                 commands.flatten(), offset, limit)
        gradient = original.ppo_gradient(learner, actor, groups, params).numpy()
        ppo_rhs = float(gradient @ offset + floor-measured["ppo"]+64*np.finfo(np.float64).eps)
        delta, notes = closest_point(np.vstack((gradient, rows)), np.concatenate(([ppo_rhs], bounds)),
                                     radius, working_set_polish=True)
        trace[-1]["linearized"] = notes
        if delta is None:
            return False, trace
        original.copy_vector(torch, params, proposal + torch.from_numpy(delta))
    raise AssertionError("Projection budget exhausted")


def learn(panel, logic, original, arm, name, data, results, replay, anchor, auth, run, audit, value_steps, guard):
    learner, torch = logic.L, logic.L.torch
    actor, value, adam, v_adam = arm
    params = tuple(learner.M.L.variables(actor))
    vector = torch.nn.utils.parameters_to_vector
    groups = panel.E.common_batch(learner, actor, value, data, results)
    journal = Journal(run, name, audit, torch)
    lengths = [group[-1].numel() for group in groups]
    advantage = journal.tensor("advantages", 0, torch.cat([group[-1] for group in groups]))
    groups = [(*group[:-1], a) for group, a in zip(groups, advantage.split(lengths), strict=True)]
    trace = dict(advantages_sha256=learner.M.digest([group[-1] for group in groups]),
                 actor=[], value=[], accepted=True)
    fixed = learner.M.L.fixed_hash(actor)
    for index in range(4):
        guard()
        before = vector(params).detach().clone()
        state = copy.deepcopy(adam.state_dict())
        previous = original.projection.ppo_objective(learner, actor, groups)
        adam.zero_grad(set_to_none=True)
        loss = panel.E.actor_objective(learner, actor, groups, replay, (1, 1), initial_step=index == 0)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        journal.gradients("actor_gradient", index, params)
        gradient_hash = learner.M.digest([param.grad for param in params])
        adam.step()
        proposal = vector(params).detach().clone()
        journal.tensor("actor_proposal", index, proposal, exact=True)
        raw = metric(logic, original, actor, groups, anchor[0], anchor[2])
        raw["hold_max"] = raw["max_executed_delta"]
        floor = max(previous, raw["ppo"])
        moment_candidate = learner.M.digest(adam.state_dict())
        accepted, detail = True, []
        if name != "U":
            accepted, detail = project(logic, original, actor, params, proposal, groups,
                                       anchor, floor, name, auth, guard)
        accepted = bool(accepted and float((vector(params).detach()-before).norm()) > 0)
        if not accepted:
            original.copy_vector(torch, params, before)
            adam.load_state_dict(state)
        current = journal.tensor("actor_accepted", index, vector(params).detach())
        if audit:
            original.copy_vector(torch, params, current)
        final = metric(logic, original, actor, groups, anchor[0], anchor[2])
        if accepted and name != "U":
            field = "kl_mean" if name == "K" else "max_executed_delta"
            limit = auth["kl_mean_limit"] if name == "K" else auth["executed_max_limit"]
            assert final[field] <= limit
            assert final["ppo"] >= floor-(1e-12 if audit else 0)
            assert float((current-proposal).norm()) <= auth["shared_projection_radius"]+(1e-12 if audit else 0)
        if not accepted:
            assert torch.equal(current, before)
            assert learner.M.digest(adam.state_dict()) == learner.M.digest(state)
        trace["actor"].append(dict(accepted=accepted, loss=float(loss.detach()),
            clipped_grad_sha256=gradient_hash, pre_clip_gradient_norm=float(norm),
            raw_adam_state_sha256=moment_candidate, raw_proposal_vector_sha256=panel.P.sha(proposal.numpy().tobytes()),
            step_norm=float((current-before).norm()), proposal=raw, final=final,
            policy_sha256=actor.phash(), adam_sha256=learner.M.digest(adam.state_dict()), iterations=detail))
    v_params = tuple(value.parameters())
    for index in range(value_steps):
        guard()
        v_adam.zero_grad(set_to_none=True)
        loss = torch.stack([(value(g[0]["f"])-g[3]).square().mean() for g in groups]).mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(v_params, 1., error_if_nonfinite=True)
        journal.gradients("value_gradient", index, v_params)
        v_adam.step()
        trace["value"].append(dict(loss=float(loss.detach()), pre_clip_gradient_norm=float(norm),
            value_sha256=learner.M.digest(value.state_dict()), adam_sha256=learner.M.digest(v_adam.state_dict())))
    assert learner.M.L.fixed_hash(actor) == fixed
    assert all(torch.isfinite(param).all().item() for param in (*params, *v_params))
    return journal.finish(trace)


def save_checkpoint(p, learner, run, name, arm, audit):
    found = learner.checkpoint(arm)
    path = run / f"{name}.pt"
    if audit:
        original = learner.torch.load(path, map_location="cpu", weights_only=True)
        assert not checkpoint_differences(learner.torch, found, original)
        assert learner.M.digest(found) == learner.M.digest(original)
    else:
        stream = io.BytesIO()
        learner.torch.save(found, stream)
        with path.open("xb") as f:
            f.write(stream.getvalue())
    return dict(policy_sha256=arm[0].phash(), state_sha256=learner.M.digest(found),
                file_sha256=p.sha(path.read_bytes()))


def solve(label, audit):
    doc, run = paths(label)
    with (doc/"AUTHORIZATION.json").open() as f:
        auth = json.load(f)

    def guard():
        assert time.time() < auth["stop_epoch"]
        try:
            isolated()
        except RuntimeError:
            wait_for_clear_cores(auth["stop_epoch"])
            isolated()

    isolation = time.monotonic()
    while time.monotonic()-isolation < 30:
        guard()
        time.sleep(0.5)
    started = time.monotonic()
    panel, logic, _, factory = modules()
    import outcome_margin as original

    p, learner = panel.P, logic.L
    torch = learner.torch
    contract = p.read(DOC/"DRAFT_CONTRACT.json")
    protection = contract["protection"]
    assert all(auth[key] == protection[key] for key in (
        "sigma", "kl_mean_limit", "executed_max_limit", "shared_projection_radius", "shared_max_linear_proposals"))
    parent = unchanged_parent(learner, p, logic, original, contract)
    history = p.checked(dict(path=str(PRIOR/"episode_03.npz"), sha256=contract["inputs"]["anchor_record_sha256"]))
    old = panel.restore_record(logic, logic.load(history))
    reference = means(learner, parent[0], old["states"])
    assert np.array_equal(reference, old["locations"]) and len(reference) == contract["inputs"]["anchor_rows"]
    features = learner.M.features(parent[0], old, contract["inputs"]["anchor_task"], contract["inputs"]["anchor_record_sha256"])
    anchor = (old["states"], features, reference, old["actions"].astype(np.float64))
    _, replay_base, _, _, _ = original.experiment.load_start(logic)
    replay = panel.E.check.replay_features(logic, replay_base)
    previous = auth.get("previous_label")
    if previous is None:
        state = learner.checkpoint(parent)
        arms = {name: clone_state(learner, state) for name in ARMS}
    else:
        previous_doc, previous_run = paths(previous)
        assert p.read(previous_run/"PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
        assert p.read(previous_doc/"BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
        prior = p.read(previous_run/"main_result.json")
        arms = {}
        for name in ARMS:
            row = prior["checkpoints"][name]
            file = p.checked(dict(path=str(previous_run/f"{name}.pt"), sha256=row["file_sha256"]))
            state = torch.load(file, map_location="cpu", weights_only=True)
            assert learner.M.digest(state) == row["state_sha256"]
            arms[name] = clone_state(learner, state)
    starting = {name: arm[0].phash() for name, arm in arms.items()}
    assert starting == auth["initial_policy_sha256"]
    preflight = bool(auth["preflight"])
    shared = bool(auth["shared"])
    seeds = tuple(auth["seeds"])
    assert len(seeds) == 4
    jobs = panel.contract()
    new = contract["evaluation"]["order"][-1]
    jobs["tasks"][new] = p.read(QUAL_RUN/"INPUT_CONTRACT.json")["tasks"][new]
    jobs = {"tasks": {task: jobs["tasks"][task] for task in contract["evaluation"]["order"]}}
    assert [entry["job"]["case"]["step_cap"] for entry in jobs["tasks"].values()] == contract["evaluation"]["caps"]
    for item in jobs["tasks"].values():
        p.checked(dict(path=item["job"]["exact_snapshot"], sha256=item["reset_snapshot_sha256"]))
    panel.OUT = logic.C.OUT = logic.C.DOC = run
    witnessed = dict(initial_policy_sha256=starting, seeds=list(seeds), anchor_sha256=contract["inputs"]["anchor_record_sha256"],
                     runtime=factory.install(logic), slot_bytes=SLOT, can_start_native=not preflight)
    if audit:
        assert p.read(run/"INPUT_CONTRACT.json") == jobs and p.read(run/"PREFLIGHT.json") == witnessed
    else:
        p.save(run/"INPUT_CONTRACT.json", jobs)
        p.save(run/"PREFLIGHT.json", witnessed)
    deadline = min(auth["stop_epoch"], time.time()+max(0, auth["audit_limit_s" if audit else "main_limit_s"]-(time.monotonic()-started)))
    native = not (audit or preflight)
    if native:
        backward, step = torch.Tensor.backward, torch.optim.Adam.step
        logic.Native.start(CPU-8, deadline)
        torch.Tensor.backward, torch.optim.Adam.step = backward, step
    rows, resets, training, final, verdicts = [], [], {}, {}, {}

    def evaluate(name, task, seed=None, prior_file=None):
        guard()
        actor = arms["U" if name == "shared" else name][0]
        job = jobs["tasks"][task]["job"]
        i = len(rows)
        path = prior_file if preflight else run/f"episode_{i:02d}.npz"
        if native:
            panel.collect(logic, actor, task, job, i, deadline, check_resources=guard,
                          record_slot=SLOT, policy_seed=seed)
        row = panel.read_episode(logic, actor, path, task, job, record_slot=SLOT, policy_seed=seed)
        rows.append(dict(row, arm=name, seed=seed, policy_sha256=actor.phash()))
        if not audit:
            p.save(run/f"completed_{i:02d}.json", rows[-1])
        return panel.restore_record(logic, logic.load(path)) if seed is not None else None

    def reset(task):
        if native:
            assert panel.collect(logic, arms["U"][0], task, jobs["tasks"][task]["job"], 0, deadline,
                                 cancel=True, check_resources=guard, record_slot=SLOT) == "ZERO_STEP_PASS"
        resets.append(task)

    try:
        if not preflight:
            reset(new)
        data, observed = None, None
        if shared:
            if preflight:
                assert seeds == SHARED_SEEDS
                assert p.read(SHARED_DOC/"BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
            data = [evaluate("shared", new, seed, SHARED_RUN/f"episode_{i:02d}.npz") for i, seed in enumerate(seeds)]
            observed = rows[-4:]
        for name in ARMS:
            if not shared:
                data = [evaluate(name, new, seed) for seed in seeds]
                observed = rows[-4:]
            training[name] = learn(panel, logic, original, arms[name], name, data, observed, replay, anchor,
                                   auth, run, audit, auth["value_steps_per_arm"], guard)
            final[name] = save_checkpoint(p, learner, run, name, arms[name], audit)
        if shared:
            fields = ("clipped_grad_sha256", "raw_adam_state_sha256", "raw_proposal_vector_sha256")
            assert len({tuple(training[name]["actor"][0][field] for field in fields) for name in ARMS}) == 1
        if not preflight:
            for task in jobs["tasks"]:
                if task not in resets:
                    reset(task)
                for name in ARMS:
                    evaluate(name, task)
            for name in ARMS:
                evaluated = [row for row in rows if row["arm"] == name and row["seed"] is None]
                old = [row for row in evaluated if row["task"] in OLD]
                verdicts[name] = dict(old_lost=[row["task"] for row in old if not row["safe"]],
                    new_safe=next(row["safe"] for row in evaluated if row["task"] == new),
                    accepted_updates=sum(row["accepted"] for row in training[name]["actor"]))
    finally:
        if native:
            assert logic.Native.close() == os.getpid()
    if audit:
        assert p.read(run/"RESET_CHECKS.json") == resets
    else:
        p.save(run/"RESET_CHECKS.json", resets)
    physics = 0 if preflight else sum(row["physics"] for row in rows)
    count = 0 if preflight else len(rows)
    commands = 0 if preflight else len(rows)+len(resets)+2
    assert count == auth["max_native"] and physics <= auth["max_physics"] and commands <= auth["max_commands"]
    guard()
    first = [training[name]["actor"][0]["raw_proposal_vector_sha256"] for name in ARMS]
    return dict(state="ARCHIVED_THREE_ARM_PREFLIGHT_COMPLETE" if preflight else "THREE_ARM_BLOCK_COMPLETE",
        duration_contract=dict(native=count, physics=physics, commands=commands), rows=rows, verdicts=verdicts,
        checkpoints=final, traces=training, first_raw_proposals_equal=len(set(first))==1,
        native_runs=count, native_physics_steps=physics, optimizer_steps=3*(4+auth["value_steps_per_arm"]),
        elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=started-isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    result = solve(args.label, args.audit)
    with (paths(args.label)[1]/("audit_result.json" if args.audit else "main_result.json")).open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False, default=primitive)
        f.write("\n")
