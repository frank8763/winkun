"""Compare archived PPO corrections with a norm-matched successful-fork control."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HOLD = "stage/runs/t792_two_arm_replay_resumed/episode_09.npz"
HOLD_SHA = "848d936beb164fa0558ac7bcefe41a34ea6451af0b0a5e56d7e5f366d8367f82"
HOLD_TASK = "hold_task6_06"
CPU = 14
COMMAND_MARGIN = 2e-4
sys.path[:0] = [str(ROOT / "stage/experiments" / name) for name in ("retention_memory", "t792_paired_noise")]


def run(audit):
    import resource_isolation

    assert os.sched_getaffinity(0) == {CPU}
    resource_isolation.require_available()
    isolation_start = time.monotonic()
    while time.monotonic() - isolation_start < 30:
        time.sleep(1)
        resource_isolation.require_available()
    started = time.monotonic()
    import outcome_margin as original

    projection = original.projection
    logic = original.experiment.R.load_logic()
    learner = logic.L
    torch = learner.torch
    parent, base, value, _, _ = original.experiment.load_start(logic)
    groups = projection.ppo_groups(logic, base, value)
    recovery = original.branch_label(logic, base, "seed3")
    control = original.branch_label(logic, base, "seed1")
    weighted_state = torch.load(original.P.checked({"path": projection.WEIGHTED[0], "sha256": projection.WEIGHTED[1]}),
                                map_location="cpu", weights_only=False)
    actor = learner.make_actor()
    learner.set_adapters(actor, weighted_state["adapters"])
    assert actor.phash() == weighted_state["policy_hash"]
    fixed = learner.M.L.fixed_hash(actor)
    actor.drive_adapter.requires_grad_(True)
    actor.steer_adapter.requires_grad_(True)
    parameters = learner.M.L.variables(actor)
    vector = torch.nn.utils.parameters_to_vector
    origin = vector(parameters).detach()
    radius = float((origin - vector(learner.M.L.variables(base)).detach()).norm())
    assert origin.numel() == 11906 and radius > 0

    hold = logic.load(original.P.checked({"path": HOLD, "sha256": HOLD_SHA}))
    docs = original.experiment.INITIAL_DOC / "isolated_resume"
    audit_result = original.P.read(docs / "AUDIT_RECONCILIATION.json")
    archived = audit_result["result"]["panels"]["W"][1]
    assert archived["task"] == HOLD_TASK and archived["raw_sha256"] == HOLD_SHA
    contract = original.P.read(docs / "INPUT_CONTRACT.json")
    hold_contract = {"tasks": {HOLD_TASK: contract["tasks"][HOLD_TASK]}}
    hold_result = learner.verify(actor, hold, HOLD_TASK, None, hold_contract)
    assert hold_result["safe"] and all(archived[key] == value for key, value in hold_result.items())
    states = hold["states"]
    noise = torch.zeros((len(states), 2), dtype=torch.float64)
    hold_origin = projection.single_row_commands(logic, actor, states, noise)
    assert logic.same(hold_origin.numpy(), hold["actions"])

    resource_isolation.require_available()
    ppo = original.ppo_gradient(learner, actor, groups, parameters)
    assert float(ppo.norm()) > 0
    directions = {}
    for key, label in (("recovery", recovery), ("successful_control", control)):
        gradient = original.action_gradient(learner, actor, label, parameters)
        tangent = gradient - ppo * ((ppo @ gradient) / (ppo @ ppo))
        if audit:
            p = ppo.numpy()
            g = gradient.numpy()
            logic.np.testing.assert_allclose(tangent.numpy(), g - p * ((p @ g) / (p @ p)), rtol=0, atol=1e-12)
        assert float(tangent.norm()) > 0
        directions[key] = tangent / tangent.norm()

    def measure():
        hold_cmd = projection.single_row_commands(logic, actor, states, noise)
        return {
            "policy_sha256": actor.phash(),
            "parameter_delta_l2": float((vector(parameters).detach() - origin).norm()),
            "ppo_surrogate": projection.ppo_objective(learner, actor, groups),
            "recovery_history": original.commands(logic, actor, recovery),
            "success_control_history": original.commands(logic, actor, control),
            "hold_task6_06_local_command_delta": float((hold_cmd.double() - hold_origin.double()).abs().max()),
        }

    before = measure()
    solved = original.solve(logic, actor, parameters, origin, directions["recovery"], radius, recovery, before["recovery_history"])
    out = {
        "state": solved["state"], "native_physics_steps": 0, "optimizer_steps": 0,
        "base_policy_sha256": parent["policy_hash"], "maximum_added_parameter_norm": radius,
        "recovery_solve": solved, "arms": {"unmodified": before},
        "parameter_direction_cosine": float(directions["recovery"] @ directions["successful_control"]),
    }
    if solved["state"] == "ENDPOINT_REACHED":
        corrected = measure()
        distance = corrected["parameter_delta_l2"]
        original.copy_vector(torch, parameters, origin + distance * directions["successful_control"])
        matched = measure()
        assert learner.M.L.fixed_hash(actor) == fixed
        assert math.isclose(matched["parameter_delta_l2"], distance, rel_tol=1e-10, abs_tol=1e-13)
        out["arms"].update(recovery=corrected, successful_control=matched)
        # Retain the strict finite-step tests regardless of direction geometry.
        gates = {
            "distinct_arms": len({arm["policy_sha256"] for arm in out["arms"].values()}) == 3,
            "closer_to_recovery_than_both_controls": corrected["recovery_history"]["target_distance"] <
                min(arm["recovery_history"]["target_distance"] for arm in (before, matched)),
            "ppo_preserved": corrected["ppo_surrogate"] >= before["ppo_surrogate"],
            "old_local_command_preserved": corrected["hold_task6_06_local_command_delta"] <= COMMAND_MARGIN,
        }
        out.update(state="PASS_DIRECTION_PREFLIGHT" if all(gates.values()) else "FAIL_DIRECTION_PREFLIGHT", gates=gates)
    resource_isolation.require_available()
    assert os.sched_getaffinity(0) == {CPU}
    out["elapsed_seconds"] = time.monotonic() - started
    out["isolation_sampled_seconds"] = started - isolation_start
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    options = parser.parse_args()
    print(json.dumps(run(options.audit), indent=2, allow_nan=False))
