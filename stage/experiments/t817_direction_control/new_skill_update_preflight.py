"""Check matched first-batch PPO proposals on the audited live batch."""

import argparse
import json
import time

import numpy as np

from command_box import closest_point, linearized_old_bounds
from continual_two_batches import MAX_PROPOSALS, actor_start, measurement, project
from g_seed0_pressure import PRIOR, SOURCE, check_resources, modules
from independent_stress_batch import checkpoint, evidence
from new_skill_shared_batch import DOC as BATCH_DOC, RUN as BATCH_RUN, SEEDS, SLOT, TASK
from preflight import COMMAND_MARGIN, HOLD_TASK


DOC = BATCH_DOC.with_name("new_skill_update_preflight")
RUN = BATCH_RUN.with_name("new_skill_update_preflight")
ARMS = ("U", "command_only", "consequence")


def protect_commands(logic, original, actor, params, proposal, groups, recovery, history, floor, radius):
    torch = logic.L.torch
    vector = torch.nn.utils.parameters_to_vector
    states, features, commands = history
    trace = []
    for attempt in range(MAX_PROPOSALS + 1):
        check_resources()
        offset = (vector(params).detach() - proposal).numpy()
        result = measurement(logic, original, actor, groups, recovery, states, commands)
        result["correction_norm"] = float(np.linalg.norm(offset))
        passed = (result["hold_max"] <= COMMAND_MARGIN and result["ppo"] >= floor
                  and result["correction_norm"] <= radius)
        trace.append(dict(result, all_gates=bool(passed)))
        if passed or attempt == MAX_PROPOSALS:
            return bool(passed), trace
        raw = logic.L.M.location(actor, features).flatten()
        jacobian = []
        for i, component in enumerate(raw):
            if i % 32 == 0:
                check_resources()
            grad = torch.autograd.grad(component, params, retain_graph=i < raw.numel()-1)
            jacobian.append(vector(grad).detach().numpy())
        rows, bounds = linearized_old_bounds(np.stack(jacobian), raw.detach().numpy(),
                                             commands.numpy().flatten(), offset, COMMAND_MARGIN)
        gradient = original.ppo_gradient(logic.L, actor, groups, params).numpy()
        rhs = float(gradient @ offset + (floor - result["ppo"]) + 64*np.finfo(np.float64).eps)
        next_offset, notes = closest_point(np.vstack((gradient, rows)), np.concatenate(([rhs], bounds)),
                                           radius, working_set_polish=True)
        trace[-1]["linearized"] = notes
        if next_offset is None:
            return False, trace
        original.copy_vector(torch, params, proposal + torch.from_numpy(next_offset))
    raise AssertionError("Fixed proposal count exhausted")


def primitive(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported result type {type(value).__name__}")


def solve(audit, *, selected_arms=ARMS, authorization_dir=DOC, capture=None, capture_adam=None):
    isolation = time.monotonic()
    while time.monotonic() - isolation < 30:
        check_resources()
        time.sleep(0.5)
    started = time.monotonic()
    panel, logic, _, _ = modules()
    import outcome_margin as original
    from seed2_qualified_label import load as load_recovery

    def no_native(*_args, **_kwargs):
        raise RuntimeError("The update preflight cannot perform native interaction")

    logic.Native.start = logic.Native.collect = no_native
    p, learner = panel.P, logic.L
    torch = learner.torch
    vector = torch.nn.utils.parameters_to_vector
    auth = p.read(authorization_dir / "AUTHORIZATION.json")
    batch = p.read(BATCH_RUN / "main_result.json")
    assert batch["state"] == "SHARED_BATCH_HAS_SAFE_EXPERIENCE"
    assert p.read(BATCH_RUN / "PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert p.read(BATCH_DOC / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    prior = p.read(SOURCE / "main.json")
    parent_hash = prior["rescue"]["policy_sha256"]
    parameters = np.load(SOURCE / "rescue_parameters.npy", allow_pickle=False)
    assert p.sha(parameters.tobytes()) == prior["rescue_parameters_sha256"]
    state = checkpoint(logic, evidence(p), p)
    _, replay_base, value, _, _ = original.experiment.load_start(logic)
    value.load_state_dict(state["value"])
    value.requires_grad_(False)
    arms = {name: actor_start(learner, state, parameters, parent_hash) for name in selected_arms}
    parent = arms["U"][0]
    anchor = p.read(PRIOR / "main_result.json")["rows"][3]
    assert anchor["task"] == HOLD_TASK and anchor["safe"] and anchor["policy_sha256"] == parent_hash
    hold_job = p.read(PRIOR / "INPUT_CONTRACT.json")["tasks"][HOLD_TASK]["job"]
    hold = p.checked(dict(path=str(PRIOR / "episode_03.npz"), sha256=anchor["raw_sha256"]))
    assert panel.read_episode(logic, parent, hold, HOLD_TASK, hold_job)["safe"]
    held = panel.restore_record(logic, logic.load(hold))
    history = (held["states"], learner.M.features(parent, held, HOLD_TASK, anchor["raw_sha256"]),
               torch.from_numpy(held["actions"]).double())
    job = p.read(BATCH_RUN / "INPUT_CONTRACT.json")["tasks"][TASK]["job"]
    records = []
    for i, seed in enumerate(SEEDS):
        row = batch["rows"][i]
        assert row["seed"] == seed and row["policy_sha256"] == parent_hash
        path = p.checked(dict(path=str(BATCH_RUN / f"episode_{i:02d}.npz"), sha256=row["raw_sha256"]))
        verified = panel.read_episode(logic, parent, path, TASK, job, record_slot=SLOT, policy_seed=seed)
        assert all(row[k] == v for k, v in verified.items())
        records.append(panel.restore_record(logic, logic.load(path)))
    groups = panel.E.common_batch(learner, parent, value, records, batch["rows"])
    assert learner.M.digest([row[-1] for row in groups]) == batch["advantages_sha256"]
    replay = original.experiment.check.replay_features(logic, replay_base)
    recovery = load_recovery(logic, replay_base, original)
    radius = prior["maximum_added_parameter_norm"]
    trace, counts, first, failures = [], dict.fromkeys(selected_arms, 0), {}, []
    solvers = {"command_only": protect_commands, "consequence": project}
    for step in range(4):
        for name, (actor, params, adam) in arms.items():
            check_resources()
            assert time.time() < auth["stop_epoch"]
            before = vector(params).detach().clone()
            previous = measurement(logic, original, actor, groups, recovery, history[0], history[2])
            adam.zero_grad(set_to_none=True)
            loss = original.experiment.actor_objective(learner, actor, groups, replay, (1, 1), initial_step=step == 0)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            gradient = learner.M.digest([param.grad for param in params])
            adam.step()
            proposal = vector(params).detach().clone()
            proposed_hash = actor.phash()
            if step == 0:
                first[name] = (proposed_hash, gradient, learner.M.digest(adam.state_dict()))
            proposed = measurement(logic, original, actor, groups, recovery, history[0], history[2])
            floor = max(previous["ppo"], proposed["ppo"])
            keep, iterations = True, []
            if name in solvers:
                keep, iterations = solvers[name](logic, original, actor, params, proposal, groups, recovery,
                                                  history, floor, radius)
            step_norm = float((vector(params).detach() - before).norm())
            keep = bool(keep and step_norm > 0)
            trace.append(dict(arm=name, step=step+1, accepted=keep, before=previous, raw_proposal=proposed,
                              proposal_policy_sha256=proposed_hash, post_gate_policy_sha256=actor.phash(),
                              step_norm=step_norm, loss=float(loss.detach()), gradient_norm=float(norm),
                              iterations=iterations))
            if keep:
                counts[name] += 1
            else:
                failures.append(name)
        if failures:
            break
    assert len(set(first.values())) == 1
    final = {name: arm[0].phash() for name, arm in arms.items()}
    if failures:
        verdict = "NONZERO_PROTECTED_UPDATE_NOT_QUALIFIED"
    elif len(set(final.values())) < len(selected_arms):
        verdict = "MATCHED_ARMS_ALIAS_AFTER_FOUR_STEPS"
    else:
        verdict = ("THREE_DISTINCT_NONZERO_ACTOR_UPDATES" if selected_arms == ARMS
                   else "TWO_DISTINCT_NONZERO_ACTOR_UPDATES")
    if verdict == "TWO_DISTINCT_NONZERO_ACTOR_UPDATES":
        for name, (_, params, adam) in arms.items():
            if capture is not None:
                capture(name, vector(params).detach().numpy())
            if capture_adam is not None:
                capture_adam(name, adam.state_dict())
    return dict(state=verdict, accepted=counts, failure_arms=failures, final_policy_sha256=final,
                first_raw_proposal_identical=True, behavior_advantages_sha256=batch["advantages_sha256"],
                trace=trace, native_physics_steps=0, optimizer_steps=len(trace), value_optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=started-isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    audit = parser.parse_args().audit
    result = solve(audit)
    with (RUN / ("audit_result.json" if audit else "main_result.json")).open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False, default=primitive)
        f.write("\n")
