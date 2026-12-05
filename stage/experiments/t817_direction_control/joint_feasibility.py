"""Look for a finite rescue step in a subspace that protects old commands."""

import argparse
import hashlib
import json
import math
import os
import time

from preflight import COMMAND_MARGIN, CPU, HOLD, HOLD_SHA, HOLD_TASK, ROOT
import resource_isolation


OUTPUT = ROOT / "stage/runs/t817_direction_control/joint_feasibility"
REFERENCE = ROOT / "stage/runs/t817_direction_control/model_validation_corrected/main.json"
RANK_RELATIVE_TOLERANCE = 1e-8
MAX_CANDIDATES = 6


def minimum_in_halfplanes(np, jacobian, lower):
    """Return the minimum-norm point of two halfplanes in the span, if found."""
    lengths = np.linalg.norm(jacobian, axis=1)
    if (lengths < 1e-12).any():
        return None
    rows = jacobian / lengths[:, None]
    bounds = lower / lengths
    points = [np.zeros(2), *(rows * bounds[:, None])]
    if abs(float(np.linalg.det(rows))) > 1e-12:
        points.append(np.linalg.solve(rows, bounds))
    feasible = [x for x in points if np.all(rows @ x >= bounds - 1e-12)]
    return min(feasible, key=lambda x: float(x @ x)) if feasible else None


def check_resources():
    resource_isolation.require_available()
    assert os.sched_getaffinity(0) == {CPU}


def forbid_work(*_args, **_kwargs):
    raise AssertionError("The joint feasibility check permits no native or Adam steps")


def solve(audit, finite_box=False, training_seed2=False, independent_stress=False, working_set_polish=False):
    check_resources()
    isolation_start = time.monotonic()
    while time.monotonic() - isolation_start < 30:
        time.sleep(1)
        check_resources()
    started = time.monotonic()
    import numpy as np
    import outcome_margin as original

    projection = original.projection
    logic = original.experiment.R.load_logic()
    learner = logic.L
    torch = learner.torch
    logic.Native.start = forbid_work
    torch.optim.Adam.step = forbid_work
    _, base, value, _, _ = original.experiment.load_start(logic)
    if independent_stress:
        import independent_stress_batch as stress

        weighted_state, groups, hold, archived, hold_contract = stress.prepare_training(logic, base, value, original)
    else:
        groups = projection.ppo_groups(logic, base, value)
        weighted_state = torch.load(
            original.P.checked({"path": projection.WEIGHTED[0], "sha256": projection.WEIGHTED[1]}),
            map_location="cpu", weights_only=False,
        )
        hold = logic.load(original.P.checked({"path": HOLD, "sha256": HOLD_SHA}))
        docs = original.experiment.INITIAL_DOC / "isolated_resume"
        archived = original.P.read(docs / "AUDIT_RECONCILIATION.json")["result"]["panels"]["W"][1]
        assert archived["task"] == HOLD_TASK and archived["raw_sha256"] == HOLD_SHA
        task = original.P.read(docs / "INPUT_CONTRACT.json")["tasks"][HOLD_TASK]
        hold_contract = {"tasks": {HOLD_TASK: task}}
    if training_seed2:
        from seed2_qualified_label import load

        recovery = load(logic, base, original)
    else:
        recovery = original.branch_label(logic, base, "seed3")
    actor = learner.make_actor()
    learner.set_adapters(actor, weighted_state["adapters"])
    actor.drive_adapter.requires_grad_(True)
    actor.steer_adapter.requires_grad_(True)
    parameters = tuple(learner.M.L.variables(actor))
    vector = torch.nn.utils.parameters_to_vector
    origin = vector(parameters).detach().clone()
    fixed = learner.M.L.fixed_hash(actor)
    parent_displacement = float((origin - vector(learner.M.L.variables(base)).detach()).norm())
    reference = json.loads(REFERENCE.read_text())
    w = reference["arms"]["unmodified"]
    radius = reference["maximum_added_parameter_norm"]
    assert origin.numel() == 11906 and actor.phash() == weighted_state["policy_hash"]
    score_w = projection.ppo_objective(learner, actor, groups)
    belief_w = original.commands(logic, actor, recovery)
    if not independent_stress:
        assert radius == parent_displacement and actor.phash() == w["policy_sha256"]
        assert score_w == w["ppo_surrogate"]
    if not training_seed2:
        assert belief_w == w["recovery_history"]

    verified = learner.verify(actor, hold, HOLD_TASK, None, hold_contract)
    assert verified["safe"] and all(archived[key] == value for key, value in verified.items())
    states = hold["states"]
    noise = torch.zeros((len(states), 2), dtype=torch.float64)
    hold_w = projection.single_row_commands(logic, actor, states, noise)
    assert logic.same(hold_w.numpy(), hold["actions"])
    hold_features = learner.M.features(actor, hold, HOLD_TASK, archived["raw_sha256"])
    hold_raw = learner.M.location(actor, hold_features)
    assert tuple(hold_raw.shape) == (len(states), 2)
    if not independent_stress:
        assert len(states) == 203
    assert float((hold_raw.detach() - torch.from_numpy(hold["raw"])).abs().max()) < 1e-10

    def command_jacobian(raw):
        rows = []
        for i, scalar in enumerate(raw.flatten()):
            if i % 32 == 0:
                check_resources()
            gradient = torch.autograd.grad(scalar, parameters, retain_graph=i < raw.numel() - 1)
            rows.append(vector(gradient).detach().numpy())
        return np.stack(rows)

    old_jacobian = command_jacobian(hold_raw)
    _, singular, right = np.linalg.svd(old_jacobian, full_matrices=False)
    rank = int(np.count_nonzero(singular > RANK_RELATIVE_TOLERANCE * singular[0]))
    protected_span = right[:rank]
    assert rank > 0
    check_resources()

    def complement(v):
        return v - protected_span.T @ (protected_span @ v)

    endpoint = original.action_gradient(learner, actor, recovery, parameters).numpy()
    ppo = original.ppo_gradient(learner, actor, groups, parameters).numpy()
    retained_endpoint, retained_ppo = complement(endpoint), complement(ppo)
    end_norm = float(np.linalg.norm(retained_endpoint))
    ppo_norm = float(np.linalg.norm(retained_ppo))
    result = dict(
        state="NO_WITNESS_WITHIN_FINITE_COMMAND_BOX" if finite_box else "NO_WITNESS_IN_FIXED_SUBSPACE",
        native_physics_steps=0, optimizer_steps=0,
        policy_w=actor.phash(), command_margin=COMMAND_MARGIN, maximum_added_parameter_norm=radius,
        old_rows=len(states), old_coordinate_jacobian_rows=len(old_jacobian), old_jacobian_rank=rank,
        recovery_gradient_fraction=end_norm / float(np.linalg.norm(endpoint)),
        ppo_gradient_fraction=ppo_norm / float(np.linalg.norm(ppo)), iterations=[],
        recovery_seed=2 if training_seed2 else 3, w_recovery_history=belief_w,
        w_ppo_surrogate=score_w, independent_stress=independent_stress,
    )
    if training_seed2 and belief_w["endpoint_reached"]:
        result["state"] = "W_ALREADY_CROSSES_SEED2_ENDPOINT_ON_SAVED_HISTORY"
        return result, started, isolation_start
    if min(end_norm, ppo_norm) <= 1e-12:
        return result, started, isolation_start

    u = retained_endpoint / end_norm
    v = retained_ppo - u * (u @ retained_ppo)
    v_norm = float(np.linalg.norm(v))
    if v_norm <= 1e-12:
        return result, started, isolation_start
    basis = np.column_stack((u, v / v_norm))
    result["old_linear_basis_drift_max"] = float(np.abs(old_jacobian @ basis).max())
    if audit:
        reconstruction = np.linalg.lstsq(protected_span.T, endpoint, rcond=None)[0]
        np.testing.assert_allclose(endpoint - protected_span.T @ reconstruction, retained_endpoint,
                                   rtol=0, atol=1e-11)
        np.testing.assert_allclose(basis.T @ basis, np.eye(2), rtol=0, atol=1e-12)

    def set_step(delta):
        original.copy_vector(torch, parameters, origin + torch.from_numpy(delta))

    def measure():
        commands = projection.single_row_commands(logic, actor, states, noise)
        return dict(
            policy_sha256=actor.phash(),
            parameter_delta_l2=float((vector(parameters).detach()-origin).norm()),
            recovery_history=original.commands(logic, actor, recovery),
            ppo_surrogate=projection.ppo_objective(learner, actor, groups),
            old_command_delta_max=float((commands.double()-hold_w.double()).abs().max()),
        )

    features, _, innovation, cut, _, target, direction, _, _ = recovery
    selected = {key: features[key][cut:cut+1] for key in ("f", "logits")}
    command_guard = np.finfo(np.float32).eps * float(direction.abs().sum())
    ppo_guard = 64 * np.finfo(np.float64).eps
    if finite_box:
        from command_box import closest_point, linearized_old_bounds

        def propose_box(x, jacobian, values, index):
            if index == 0:
                raw, command_gradients = hold_raw, old_jacobian
            else:
                raw = learner.M.location(actor, hold_features)
                command_gradients = command_jacobian(raw)
            rows, rhs = linearized_old_bounds(
                command_gradients, raw.detach().flatten().numpy(),
                hold_w.double().flatten().numpy(), x, COMMAND_MARGIN,
            )
            proposal, trace = closest_point(
                np.vstack((jacobian, rows)),
                np.concatenate((jacobian @ x - values, rhs)),
                radius, working_set_polish=working_set_polish,
            )
            result["iterations"][-1]["linearized_box_solver"] = trace
            return proposal

    x = np.zeros(origin.numel() if finite_box else 2)
    for index in range(MAX_CANDIDATES + 1):
        check_resources()
        arm = measure()
        candidate_gates = dict(
            endpoint=arm["recovery_history"]["endpoint_reached"],
            ppo=arm["ppo_surrogate"] >= score_w,
            old_commands=arm["old_command_delta_max"] <= COMMAND_MARGIN,
            radius=arm["parameter_delta_l2"] <= radius,
        )
        result["iterations"].append(dict(attempt=index, **arm, gates=candidate_gates))
        if index > 0 and all(candidate_gates.values()):
            break
        if index == MAX_CANDIDATES:
            return result, started, isolation_start
        raw = learner.M.location(actor, selected)[0] + .05 * innovation[cut]
        progress = (raw.clamp(-1, 1) - target) @ direction
        end_gradient = vector(torch.autograd.grad(progress, parameters)).detach().numpy()
        ppo_gradient = original.ppo_gradient(learner, actor, groups, parameters).numpy()
        values = np.array([float(progress.detach()) - command_guard, arm["ppo_surrogate"] - score_w - ppo_guard])
        jacobian = np.stack((end_gradient, ppo_gradient))
        if finite_box:
            proposal = propose_box(x, jacobian, values, index)
        else:
            jacobian = jacobian @ basis
            proposal = minimum_in_halfplanes(np, jacobian, jacobian @ x - values)
        if proposal is None or float(np.linalg.norm(proposal)) > radius:
            result["solver_stop"] = (
                "NO_LINEARIZED_BOX_PROPOSAL_WITHIN_RADIUS" if finite_box
                else "NO_LINEARIZED_PROPOSAL_IN_FIXED_SPAN_AND_RADIUS"
            )
            return result, started, isolation_start
        x = proposal
        set_step(x if finite_box else basis @ x)

    rescue = arm
    rescue_parameters = vector(parameters).detach().numpy()
    rescue_vector = (vector(parameters).detach()-origin).numpy()
    set_step(retained_ppo * (rescue["parameter_delta_l2"] / ppo_norm))
    control = measure()
    control_parameters = vector(parameters).detach().numpy()
    control_vector = (vector(parameters).detach()-origin).numpy()
    assert learner.M.L.fixed_hash(actor) == fixed
    gates = dict(
        control_ppo=control["ppo_surrogate"] >= score_w,
        control_old_commands=control["old_command_delta_max"] <= COMMAND_MARGIN,
        control_norm_matched=math.isclose(control["parameter_delta_l2"], rescue["parameter_delta_l2"],
                                          rel_tol=1e-10, abs_tol=1e-13),
        distinct_policies=len({result["policy_w"], rescue["policy_sha256"], control["policy_sha256"]}) == 3,
        closer_than_controls=rescue["recovery_history"]["target_distance"] < min(
            belief_w["target_distance"], control["recovery_history"]["target_distance"]),
    )
    result.update(rescue=rescue, ppo_only_control=control, comparison_gates=gates)
    result["state"] = "JOINT_WITNESS_AND_CONTROL_PASS" if all(gates.values()) else "JOINT_WITNESS_CONTROL_GATE_FAIL"
    suffix = "_audit" if audit else ""
    for name, delta in (("rescue", rescue_vector), ("ppo_control", control_vector)):
        result[name + "_delta_sha256"] = hashlib.sha256(delta.tobytes()).hexdigest()
        with (OUTPUT / f"{name}{suffix}.npy").open("xb") as f:
            np.save(f, delta, allow_pickle=False)
    if finite_box:
        for name, point in (("rescue", rescue_parameters), ("ppo_control", control_parameters)):
            result[name + "_parameters_sha256"] = hashlib.sha256(point.tobytes()).hexdigest()
            with (OUTPUT / f"{name}_parameters{suffix}.npy").open("xb") as f:
                np.save(f, point, allow_pickle=False)
    return result, started, isolation_start


def main(finite_box=False, training_seed2=False, independent_stress=False, working_set_polish=False):
    global OUTPUT
    if working_set_polish:
        OUTPUT = OUTPUT.with_name("independent_stress_polished")
    elif independent_stress:
        OUTPUT = OUTPUT.with_name("independent_stress_box")
    elif training_seed2:
        OUTPUT = OUTPUT.with_name("seed2_command_box")
    elif finite_box:
        OUTPUT = OUTPUT.with_name("joint_command_box")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    options = parser.parse_args()
    result, started, isolation_start = solve(
        options.audit, finite_box=finite_box, training_seed2=training_seed2, independent_stress=independent_stress,
        working_set_polish=working_set_polish,
    )
    check_resources()
    result.update(elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=started-isolation_start)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
