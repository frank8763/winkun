"""Compare matched continued PPO updates with and without command / outcome projection."""

import argparse
import copy
import hashlib
import json
import os
import time

import numpy as np

from command_box import closest_point, linearized_old_bounds
from preflight import COMMAND_MARGIN, CPU, HOLD_TASK, ROOT
import resource_isolation


RUN = ROOT / "stage/runs/t817_direction_control/continual_two_batches"
DOC = ROOT / "stage/docs/day_20261205/t817_direction_control/continual_two_batches"
PREVIOUS = RUN.with_name("independent_stress_polished")
PREVIOUS_PANEL = RUN.with_name("independent_stress_panel")
T792 = ROOT / "stage/docs/day_20261201/t792"
SOURCES = (
    ("third_batch", "t792_third_batch", 2026120105, "UPDATE_TRACE.json"),
    ("fresh_retention_batch/batch_3", "t792_fresh_retention_batch/batch_3", 2026120209, "SHARED_UPDATE.json"),
)
ARMS = ("ordinary", "protected")
MAX_PROPOSALS = 6
STEPS_PER_BATCH = 4


def check_resources():
    resource_isolation.require_available()
    assert os.sched_getaffinity(0) == {CPU}


def forbid_native(*_args, **_kwargs):
    raise AssertionError("The archived PPO comparison permits no native training steps")


def read_groups(logic, panel, base, value, inputs):
    p, learner = panel.P, logic.L
    batches = []
    for doc_name, run_name, first_seed, trace_name in SOURCES:
        doc, folder = T792 / doc_name, p.RUNS / run_name
        audited = p.read(doc / "RESULTS.json")
        assert audited.get("independent_audit", audited.get("audit_pass"))
        assert p.read(doc / "EVIDENCE_REMOTE_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
        rows = p.read(folder / "main.json")["rows"][:4]
        assert [r["seed"] for r in rows] == list(range(first_seed, first_seed+4))
        assert [r["task"] for r in rows] == ["t502_field_sector0_offset1"]*2 + ["t502_field_sector7_offset2"]*2
        records = []
        for i, row in enumerate(rows):
            assert row["record"] == f"episode_{i:02d}.npz" and row["stage"] == "shared"
            path = p.checked(dict(path=str(folder / row["record"]), sha256=row["raw_sha256"]))
            result = panel.read_episode(logic, base, path, row["task"], inputs[row["task"]]["job"],
                                        record_slot=2**20, policy_seed=row["seed"])
            assert all(row[k] == value for k, value in result.items())
            records.append(panel.restore_record(logic, logic.load(path)))
        groups = panel.E.common_batch(learner, base, value, records, rows)
        expected = p.read(folder / trace_name)
        expected = expected["advantages"] if trace_name == "UPDATE_TRACE.json" else expected["ppo_gate"]["actual_advantage_sha256"]
        assert learner.M.digest([item[-1] for item in groups]) == expected
        batches.append((groups, dict(seeds=[r["seed"] for r in rows], advantages_sha256=expected,
                                     paths=[r["raw_sha256"] for r in rows])))
    return batches


def actor_start(learner, saved, candidate, state):
    torch = learner.torch
    actor = learner.make_actor()
    learner.set_adapters(actor, saved["adapters"])
    params = tuple(learner.M.L.variables(actor))
    assert candidate.shape == (11906,)
    from outcome_margin import copy_vector

    copy_vector(torch, params, torch.from_numpy(candidate.copy()))
    assert actor.phash() == state
    actor.drive_adapter.requires_grad_(True)
    actor.steer_adapter.requires_grad_(True)
    adam = torch.optim.Adam(params, lr=3e-5, foreach=False, fused=False)
    adam.load_state_dict(copy.deepcopy(saved["actor_opt"]))
    return actor, params, adam


def measurement(logic, original, actor, groups, recovery, states, old_commands):
    projection = original.projection
    noise = logic.L.torch.zeros((len(states), 2), dtype=logic.L.torch.float64)
    hold = projection.single_row_commands(logic, actor, states, noise)
    return dict(ppo=projection.ppo_objective(logic.L, actor, groups),
                hold_max=float((hold.double()-old_commands).abs().max()),
                recovery=original.commands(logic, actor, recovery))


def project(logic, original, actor, params, proposal, groups, recovery, history, ppo_floor, radius):
    learner = logic.L
    torch = learner.torch
    vector = torch.nn.utils.parameters_to_vector
    states, hold_features, old_commands = history
    features, _, innovation, cut, _, target, direction, _, _ = recovery
    selected = {k: features[k][cut:cut+1] for k in ("f", "logits")}
    command_guard = np.finfo(np.float32).eps * float(direction.abs().sum())
    ppo_guard = 64 * np.finfo(np.float64).eps
    iterations = []
    for attempt in range(MAX_PROPOSALS + 1):
        check_resources()
        offset = (vector(params).detach()-proposal).numpy()
        output = measurement(logic, original, actor, groups, recovery, states, old_commands)
        output["correction_norm"] = float(np.linalg.norm(offset))
        passed = (output["recovery"]["endpoint_reached"] and output["hold_max"] <= COMMAND_MARGIN
                  and output["ppo"] >= ppo_floor and output["correction_norm"] <= radius)
        iterations.append(dict(output, all_gates=passed))
        if passed or attempt == MAX_PROPOSALS:
            return passed, iterations

        old_raw = learner.M.location(actor, hold_features).flatten()
        jac = []
        for i, scalar in enumerate(old_raw):
            if i % 32 == 0:
                check_resources()
            jac.append(vector(torch.autograd.grad(scalar, params, retain_graph=i < old_raw.numel()-1)).detach().numpy())
        rows, bounds = linearized_old_bounds(np.stack(jac), old_raw.detach().numpy(),
                                            old_commands.numpy().flatten(), offset, COMMAND_MARGIN)
        raw = learner.M.location(actor, selected)[0] + .05 * innovation[cut]
        progress = (raw.clamp(-1, 1)-target) @ direction
        end_grad = vector(torch.autograd.grad(progress, params)).detach().numpy()
        ppo_grad = original.ppo_gradient(learner, actor, groups, params).numpy()
        extra = np.stack((end_grad, ppo_grad))
        rhs = extra @ offset - np.array([float(progress.detach())-command_guard,
                                          output["ppo"]-ppo_floor-ppo_guard])
        next_offset, notes = closest_point(np.vstack((extra, rows)), np.concatenate((rhs, bounds)),
                                           radius, working_set_polish=True)
        iterations[-1]["linearized"] = notes
        if next_offset is None:
            return False, iterations
        original.copy_vector(torch, params, proposal + torch.from_numpy(next_offset))
    raise AssertionError("Unreachable projection count")


def solve(audit):
    check_resources()
    isolation_start = time.monotonic()
    while time.monotonic()-isolation_start < 30:
        time.sleep(1)
        check_resources()
    started = time.monotonic()
    import autonomous_margin_panel as panel
    import independent_stress_batch as stress
    import outcome_margin as original
    from seed2_qualified_label import load

    p = panel.P
    prior = p.read(PREVIOUS_PANEL / "main_result.json")
    prior_status = p.read(PREVIOUS_PANEL / "PROGRESS.json")
    box = p.read(PREVIOUS / "main.json")
    assert prior_status["state"] == "INDEPENDENT_AUDIT_PASS"
    starting_policy = box["rescue"]["policy_sha256"]
    assert prior["arms"]["rescue"]["old_safe"] == prior["arms"]["rescue"]["recent_safe"] == 2
    assert all(row["policy_sha256"] == starting_policy for row in prior["rows"] if row["arm"] == "rescue")
    vec = np.load(PREVIOUS / "rescue_parameters.npy", allow_pickle=False)
    assert hashlib.sha256(vec.tobytes()).hexdigest() == box["rescue_parameters_sha256"]
    radius = box["maximum_added_parameter_norm"]
    logic = original.experiment.R.load_logic()
    learner, torch = logic.L, logic.L.torch
    logic.Native.start = forbid_native
    vector = torch.nn.utils.parameters_to_vector
    _, base, value, _, _ = original.experiment.load_start(logic)
    saved = stress.checkpoint(logic, stress.evidence(p), p)
    assert all(int(z["step"]) == 20 for z in saved["actor_opt"]["state"].values())
    actors = {arm: actor_start(learner, saved, vec, starting_policy) for arm in ARMS}
    jobs = p.read(panel.E.T786_DOC / "INPUT_CONTRACT.json")["tasks"]
    batches = read_groups(logic, panel, base, value, jobs)
    replay = original.experiment.check.replay_features(logic, base)
    recovery = load(logic, base, original)
    hold_path = p.checked(dict(path=str((PREVIOUS_PANEL / "episode_03.npz").relative_to(ROOT)),
                               sha256=prior["rows"][3]["raw_sha256"]))
    assert prior["rows"][3]["task"] == HOLD_TASK and prior["rows"][3]["arm"] == "rescue"
    held = panel.restore_record(logic, logic.load(hold_path))
    anchor = actors["protected"][0]
    assert panel.read_episode(logic, anchor, hold_path, HOLD_TASK, jobs[HOLD_TASK]["job"])["safe"]
    old_commands = torch.from_numpy(held["actions"]).double()
    assert len(old_commands) == 207
    history = (held["states"], learner.M.features(anchor, held, HOLD_TASK, prior["rows"][3]["raw_sha256"]), old_commands)

    out = dict(state="TWO_BATCHES_QUALIFIED", starting_policy_sha256=starting_policy,
               common_adam_sha256=learner.M.digest(saved["actor_opt"]), batches=[summary for _, summary in batches],
               native_physics_steps=0, optimizer_steps=0, proposals_executed=0,
               accepted={arm: 0 for arm in ARMS}, trace=[])
    for batch, (groups, _) in enumerate(batches, 1):
        for arm in ARMS:
            actor, params, adam = actors[arm]
            fixed = learner.M.L.fixed_hash(actor)
            for k in range(STEPS_PER_BATCH):
                check_resources()
                before = vector(params).detach().clone()
                before_measure = measurement(logic, original, actor, groups, recovery, history[0], old_commands)
                adam.zero_grad(set_to_none=True)
                loss = original.experiment.actor_objective(learner, actor, groups, replay, (2, 1), initial_step=False)
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                gradient_hash = learner.M.digest([param.grad for param in params])
                adam.step()
                out["proposals_executed"] += 1
                proposal = vector(params).detach().clone()
                proposed = measurement(logic, original, actor, groups, recovery, history[0], old_commands)
                ppo_floor = max(before_measure["ppo"], proposed["ppo"])
                keep, trace = True, []
                if arm == "protected":
                    keep, trace = project(logic, original, actor, params, proposal, groups, recovery, history, ppo_floor, radius)
                step = float((vector(params).detach()-before).norm())
                keep = keep and step > 0
                assert learner.M.L.fixed_hash(actor) == fixed
                row = dict(batch=batch, arm=arm, step=k+1, gradient_sha256=gradient_hash,
                           gradient_norm=float(gradient_norm), original_loss=float(loss.detach()),
                           before=before_measure, adam_proposal=proposed, joint_ppo_floor=ppo_floor,
                           accepted=keep, actual_step_norm=step, projection=trace, policy_sha256=actor.phash(),
                           adam_sha256=learner.M.digest(adam.state_dict()))
                out["trace"].append(row)
                if not keep:
                    # This proposal is charged but yields no deployable policy.
                    out["state"] = "STOPPED_WITH_UNQUALIFIED_ACTUAL_UPDATE"
                    out["optimizer_steps"] = out["proposals_executed"]
                    suffix = "_audit" if audit else ""
                    with (RUN / f"failed_proposal{suffix}.npy").open("xb") as f:
                        np.save(f, proposal.numpy(), allow_pickle=False)
                    out["failed_proposal_sha256"] = hashlib.sha256(proposal.numpy().tobytes()).hexdigest()
                    return out, started, isolation_start
                out["accepted"][arm] += 1
    out["optimizer_steps"] = out["proposals_executed"]
    assert out["optimizer_steps"] == 16 and out["accepted"] == {arm: 8 for arm in ARMS}
    out["final"] = {}
    suffix = "_audit" if audit else ""
    for arm, (actor, params, adam) in actors.items():
        final = vector(params).detach().numpy()
        out["final"][arm] = dict(policy_sha256=actor.phash(),
                                 parameters_sha256=hashlib.sha256(final.tobytes()).hexdigest(),
                                 adam_sha256=learner.M.digest(adam.state_dict()))
        with (RUN / f"{arm}_parameters{suffix}.npy").open("xb") as f:
            np.save(f, final, allow_pickle=False)
        with (RUN / f"{arm}_adam{suffix}.pt").open("xb") as f:
            torch.save(adam.state_dict(), f)
    assert out["final"]["ordinary"]["policy_sha256"] != out["final"]["protected"]["policy_sha256"]
    return out, started, isolation_start


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--repair", action="store_true")
    options = parser.parse_args()
    if options.repair:
        RUN = RUN.with_name("continual_two_batches_runtime_repair")
        DOC = DOC / "runtime_repair"
    result, started, isolation_start = solve(options.audit)
    check_resources()
    result.update(elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=started-isolation_start)
    print(json.dumps(result, indent=2, allow_nan=False))
