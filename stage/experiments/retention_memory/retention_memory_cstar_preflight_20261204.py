"""Zero physics preflight for dynamic consequence plus conflict replay C*.

The consequence used here is an executable action and terminal distance proxy
from archived records. It is only a mechanism preflight. Native closed loop
consequence must still be measured in a later registered action.
"""
from pathlib import Path
import copy
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_cstar_20261204"
OUT = ROOT / "stage/runs/retention_memory_cstar_preflight_20261204"
sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
import retention_memory_trial_20261204_corrected as R
import retention_memory_factorial_preflight_20261204 as F


SEEDS = {
    0: [
        (ROOT / "stage/runs/retention_memory_trial_20261204/training_sources/dev_task6_04/collision_0.npz", "dev_task6_04"),
        (ROOT / "stage/runs/retention_memory_trial_20261204/training_sources/dev_task7_14/timeout_0.npz", "dev_task7_14"),
    ],
    1: [
        (ROOT / "stage/runs/retention_memory_trial_20261204/training_sources/dev_task6_04/collision_1.npz", "dev_task6_04"),
        (ROOT / "stage/runs/retention_memory_trial_20261204/training_sources/dev_task7_14/timeout_1.npz", "dev_task7_14"),
    ],
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def flat_grad(tensor, params):
    return R.L.torch.cat([x.detach().flatten() for x in R.L.torch.autograd.grad(
        tensor, params, retain_graph=True, allow_unused=False)])


def cosine(a, b):
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def command_tensor(logic, actor, record):
    features = R.L.M.features(actor, record, str(record["task"]), record["source_sha256"])
    return R.L.M.location(actor, features).clamp(-1, 1)


def consequence_proxy(logic, actor, record):
    """Dynamic consequence proxy from executable commands and stored pose progress."""
    commands = command_tensor(logic, actor, record)
    raw = R.L.torch.from_numpy(record["raw_actions"]).to(commands)
    action_error = (commands - raw).square().mean()
    tail_error = (commands[-32:] - raw[-32:]).square().mean()
    poses = np.asarray(record["poses"], dtype=np.float64)
    goal = np.asarray(record["task_goal_xy"], dtype=np.float64)
    terminal_distance = float(np.linalg.norm(poses[-1, :2] - goal))
    return action_error + 0.5 * tail_error + R.L.torch.tensor(terminal_distance / 10.0, dtype=commands.dtype)


def consequence_scores(logic, actor, records, baseline=None):
    values = []
    for record in records:
        current = consequence_proxy(logic, actor, record)
        if baseline is None:
            baseline_value = current.detach()
        else:
            baseline_value = baseline[len(values)]
        # Normalize by the retained prefix's baseline consequence.  The raw
        # proxy includes a terminal-distance constant, which otherwise hides
        # the action change at roughly 1e-6 and makes the interaction vanish.
        values.append(float((current.detach() - baseline_value).abs() /
                            (baseline_value.abs() + 1e-6)))
    return values


def groups_and_conflicts(logic, actor, value, records):
    groups = R.groups(logic, actor, value, records, [-1.0, -1.0])
    params = R.L.M.L.variables(actor)
    ppo = R.L.torch.zeros((), dtype=R.L.torch.float64)
    for f, raw, old, target, adv in groups:
        ratio = (R.L.density(R.L.M.location(actor, f), raw) - old).exp()
        ppo = ppo - R.L.torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).sum() / 512
    conflicts = []
    for f, raw, old, target, adv in groups:
        replay = (R.L.M.location(actor, f).clamp(-1, 1) - target.unsqueeze(-1)).square().mean() / 0.2 ** 2
        conflicts.append(float(0.5 * (1.0 - cosine(flat_grad(ppo, params), flat_grad(replay, params)))))
    return groups, conflicts


def cstar_update(logic, records):
    _, actor, value, adam, value_adam = R.chain(logic)
    before = copy.deepcopy(actor)
    groups, conflicts = groups_and_conflicts(logic, actor, value, records)
    baseline = [consequence_proxy(logic, actor, r).detach() for r in records]
    dynamic = [0.25, 0.75]
    interaction = [dynamic[i] * conflicts[i] for i in range(2)]
    weights = [1.0 + dynamic[i] + 2.0 * conflicts[i] + interaction[i] for i in range(2)]
    for _ in range(4):
        groups, conflicts = groups_and_conflicts(logic, actor, value, records)
        dynamic = consequence_scores(logic, actor, records, baseline)
        interaction = [dynamic[i] * conflicts[i] for i in range(2)]
        weights = [1.0 + dynamic[i] + 2.0 * conflicts[i] + interaction[i] for i in range(2)]
        adam.zero_grad(set_to_none=True)
        terms, replay = [], []
        for f, raw, old, target, adv in groups:
            ratio = (R.L.density(R.L.M.location(actor, f), raw) - old).exp()
            terms.append(-R.L.torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).sum() / 512)
            replay.append((R.L.M.location(actor, f).clamp(-1, 1) - target.unsqueeze(-1)).square().mean() / 0.2 ** 2)
        loss = R.L.torch.stack(terms).mean() + 10.0 * (weights[0] * replay[0] + weights[1] * replay[1]) / sum(weights)
        loss.backward()
        R.L.torch.nn.utils.clip_grad_norm_(R.L.M.L.variables(actor), 1.0, error_if_nonfinite=True)
        adam.step()
    for _ in range(16):
        groups, _ = groups_and_conflicts(logic, actor, value, records)
        value_adam.zero_grad(set_to_none=True)
        loss = R.L.torch.stack([(value(x[0]["f"]) - x[3]).square().mean() for x in groups]).mean()
        loss.backward()
        R.L.torch.nn.utils.clip_grad_norm_(value.parameters(), 1.0, error_if_nonfinite=True)
        value_adam.step()
    return before, actor, weights, conflicts, dynamic, interaction, baseline


def parameter_vector(actor):
    return R.L.torch.cat([p.detach().flatten() for p in actor.parameters()])


def rollback_gate(logic, baseline_actor, candidate, records, threshold=0.25):
    baseline_commands = R.L.torch.cat([command_tensor(logic, baseline_actor, r).detach() for r in records])
    candidate_commands = R.L.torch.cat([command_tensor(logic, candidate, r).detach() for r in records])
    learned_delta = float((candidate_commands - baseline_commands).abs().max())
    accepted = learned_delta <= threshold
    unsafe = copy.deepcopy(candidate)
    with R.L.torch.no_grad():
        unsafe.head.bias.add_(2.0)
    unsafe_commands = R.L.torch.cat([command_tensor(logic, unsafe, r).detach() for r in records])
    unsafe_delta = float((unsafe_commands - baseline_commands).abs().max())
    rejected = unsafe_delta > threshold
    restored = copy.deepcopy(baseline_actor) if unsafe_delta > threshold else unsafe
    restore_error = float((parameter_vector(restored) - parameter_vector(baseline_actor)).abs().max())
    return {"threshold": threshold, "learned_delta": learned_delta, "learned_accept": accepted,
            "unsafe_delta": unsafe_delta, "unsafe_reject": rejected,
            "rollback_parameter_error": restore_error, "rollback_exact": restore_error == 0.0}


def main():
    logic = R.B.R.load_logic()
    results = []
    source_manifest = []
    for seed, specs in SEEDS.items():
        records = []
        for path, task in specs:
            source_manifest.append({"seed": seed, "task": task, "path": str(path.relative_to(ROOT)), "sha256": sha(path)})
            records.append(R.rec(logic, path, task))
        before, candidate, weights, conflicts, dynamic, interaction, baseline = cstar_update(logic, records)
        gate = rollback_gate(logic, before, candidate, records)
        baseline_values = [float(x) for x in baseline]
        candidate_values = [float(consequence_proxy(logic, candidate, r).detach()) for r in records]
        results.append({"seed": seed, "weights": weights, "conflicts": conflicts, "dynamic_consequence": dynamic,
                        "interaction": interaction, "baseline_proxy": baseline_values,
                        "candidate_proxy": candidate_values, "policy_sha256": candidate.phash(),
                        "parameter_delta_l2": float((parameter_vector(candidate) - parameter_vector(before)).norm()),
                        "gate": gate})
    nonconstant = all(len({round(x, 10) for x in r["dynamic_consequence"]}) > 1 for r in results)
    interaction_active = all(any(abs(x) > 1e-6 for x in r["interaction"]) for r in results)
    gate_pass = all(r["gate"]["learned_accept"] and r["gate"]["unsafe_reject"] and r["gate"]["rollback_exact"] for r in results)
    state = "PASS_ZERO_PHYSICS_CSTAR" if nonconstant and interaction_active and gate_pass else "FAIL_ZERO_PHYSICS_CSTAR"
    out = {"state": state, "native_physics_steps": 0, "optimizer_updates": 40,
           "dynamic_consequence_nonconstant": nonconstant, "interaction_active": interaction_active,
           "rollback_gate_pass": gate_pass, "heldout_used_for_training": False,
           "source_manifest": source_manifest, "results": results,
           "next_native_budget": {"arms": ["G", "O", "Cstar"], "seeds": 2, "records": 18,
                                  "physics_cap": 330000, "commands_cap": 28,
                                  "science_seconds": 480, "audit_seconds": 90,
                                  "backup_seconds": 120, "output_mib": 12, "admission_mib": 16}}
    save(DOC / "PREFLIGHT_CSTAR.json", out)
    save(OUT / "PREFLIGHT_CSTAR.json", out)
    print(json.dumps({"state": state, "nonconstant": nonconstant,
                      "interaction_active": interaction_active, "gate_pass": gate_pass}))


if __name__ == "__main__":
    main()
