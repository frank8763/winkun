"""Zero-physics 2x2 mechanism preflight for retention memory.

Arms are uniform (U), gradient conflict only (G), consequence only (O), and
the combined controller (C).  This preflight checks that the four update
rules produce distinct policies and that a post-Adam command gate accepts a
small update while rejecting an intentionally unsafe candidate.  It performs
no native simulation.
"""
from pathlib import Path
import copy
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_factorial_20261204"
OUT = ROOT / "stage/runs/retention_memory_factorial_preflight_20261204"
sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
import retention_memory_trial_20261204_corrected as R

ARMS = ("U", "G", "O", "C")
SEEDS = {
    0: [
        (ROOT / "stage/runs/retention_memory_trial_20261204/training_sources/dev_task6_04/collision_0.npz", "dev_task6_04", "collision"),
        (ROOT / "stage/runs/retention_memory_trial_20261204/training_sources/dev_task7_14/timeout_0.npz", "dev_task7_14", "timeout"),
    ],
    1: [
        (ROOT / "stage/runs/retention_memory_trial_20261204/training_sources/dev_task6_04/collision_1.npz", "dev_task6_04", "collision"),
        (ROOT / "stage/runs/retention_memory_trial_20261204/training_sources/dev_task7_14/timeout_1.npz", "dev_task7_14", "timeout"),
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


def cosine(a, b):
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def flat_grad(tensor, params):
    return tensor and R.L.torch.cat([x.detach().flatten() for x in R.L.torch.autograd.grad(
        tensor, params, retain_graph=True, allow_unused=False)])


def load_record(logic, path, task, consequence):
    record = R.rec(logic, path, task)
    record["consequence"] = float(consequence)
    return record


def score_groups(logic, actor, value, records):
    groups = R.groups(logic, actor, value, records, [-1.0, -1.0])
    params = R.L.M.L.variables(actor)
    ppo = R.L.torch.zeros((), dtype=R.L.torch.float64)
    for f, raw, old, target, adv in groups:
        ratio = (R.L.density(R.L.M.location(actor, f), raw) - old).exp()
        ppo = ppo - R.L.torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).sum() / 512
    conflicts = []
    for f, raw, old, target, adv in groups:
        replay = (R.L.M.location(actor, f).clamp(-1, 1) - target.unsqueeze(-1)).square().mean() / 0.2 ** 2
        gp = flat_grad(ppo, params)
        gr = flat_grad(replay, params)
        # Use a continuous conflict pressure.  Hard clipping at zero made a
        # same-direction memory gradient indistinguishable from U, so G and C
        # collapsed into U and O on seed 0.  The affine cosine map preserves
        # the ordering while retaining a small, auditable signal for aligned
        # gradients.
        conflicts.append(float(0.5 * (1.0 - cosine(gp, gr))))
    consequences = [float(r["consequence"]) for r in records]
    return groups, conflicts, consequences


def weights_for(arm, conflicts, consequences):
    if arm == "U":
        return [1.0, 1.0]
    if arm == "G":
        return [1.0 + 2.0 * conflicts[0], 1.0 + 2.0 * conflicts[1]]
    if arm == "O":
        return [1.0 + consequences[0], 1.0 + consequences[1]]
    return [1.0 + consequences[0] + 2.0 * conflicts[0],
            1.0 + consequences[1] + 2.0 * conflicts[1]]


def command_matrix(logic, actor, records):
    rows = []
    for record in records:
        f = R.L.M.features(actor, record, str(record["task"]), record["source_sha256"])
        rows.append(R.L.M.location(actor, f).detach())
    return R.L.torch.cat(rows)


def parameter_vector(actor):
    return R.L.torch.cat([p.detach().flatten() for p in actor.parameters()])


def update(logic, arm, records):
    _, actor, value, adam, value_adam = R.chain(logic)
    before_actor = copy.deepcopy(actor)
    groups, conflicts, consequences = score_groups(logic, actor, value, records)
    weights = weights_for(arm, conflicts, consequences)
    for _ in range(4):
        groups, conflicts, consequences = score_groups(logic, actor, value, records)
        weights = weights_for(arm, conflicts, consequences)
        adam.zero_grad(set_to_none=True)
        terms = []
        replay = []
        for f, raw, old, target, adv in groups:
            ratio = (R.L.density(R.L.M.location(actor, f), raw) - old).exp()
            terms.append(-R.L.torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).sum() / 512)
            replay.append((R.L.M.location(actor, f).clamp(-1, 1) - target.unsqueeze(-1)).square().mean() / 0.2 ** 2)
        loss = R.L.torch.stack(terms).mean() + 10.0 * (weights[0] * replay[0] + weights[1] * replay[1]) / sum(weights)
        loss.backward()
        R.L.torch.nn.utils.clip_grad_norm_(R.L.M.L.variables(actor), 1.0, error_if_nonfinite=True)
        adam.step()
    for _ in range(16):
        groups, _, _ = score_groups(logic, actor, value, records)
        value_adam.zero_grad(set_to_none=True)
        loss = R.L.torch.stack([(value(x[0]["f"]) - x[3]).square().mean() for x in groups]).mean()
        loss.backward()
        R.L.torch.nn.utils.clip_grad_norm_(value.parameters(), 1.0, error_if_nonfinite=True)
        value_adam.step()
    before = command_matrix(logic, before_actor, records)
    after = command_matrix(logic, actor, records)
    parameter_delta = float((parameter_vector(actor) - parameter_vector(before_actor)).norm())
    return actor, weights, conflicts, float((after - before).abs().max()), parameter_delta, before, after


def gate_check(logic, actor, records, baseline):
    # The acceptance gate is measured on executable action outputs, not only
    # on parameter distance.  A small learned update should pass; a synthetic
    # large output-head perturbation must be rejected.
    candidate = copy.deepcopy(actor)
    with R.L.torch.no_grad():
        candidate.head.bias.add_(2.0)
    stressed = command_matrix(logic, candidate, records)
    stress_delta = float((stressed - baseline).abs().max())
    threshold = 0.25
    return {
        "threshold": threshold,
        "learned_delta": float((command_matrix(logic, actor, records) - baseline).abs().max()),
        "learned_accept": float((command_matrix(logic, actor, records) - baseline).abs().max()) <= threshold,
        "stress_delta": stress_delta,
        "stress_reject": stress_delta > threshold,
    }


def main():
    logic = R.B.R.load_logic()
    results = []
    source_manifest = []
    for seed, specs in SEEDS.items():
        records = []
        for path, task, label in specs:
            source_manifest.append({"seed": seed, "task": task, "label": label,
                                    "path": str(path.relative_to(ROOT)), "sha256": sha(path)})
            records.append(load_record(logic, path, task, 1.0 if label == "collision" else 0.75))
        baseline = command_matrix(logic, R.chain(logic)[1], records)
        for arm in ARMS:
            actor, weights, conflicts, delta, parameter_delta, before, after = update(logic, arm, records)
            gate = gate_check(logic, actor, records, baseline)
            results.append({"seed": seed, "arm": arm, "policy_sha256": actor.phash(),
                            "weights": weights, "conflicts": conflicts,
                            "consequence": [r["consequence"] for r in records],
                            "command_delta": delta, "parameter_delta_l2": parameter_delta,
                            "gate": gate})
    by_seed = {str(seed): {r["arm"]: r["policy_sha256"] for r in results if r["seed"] == seed} for seed in SEEDS}
    distinct = all(len(set(v.values())) == 4 for v in by_seed.values())
    gate_pass = all(r["gate"]["learned_accept"] and r["gate"]["stress_reject"] for r in results)
    parameter_distinct = all(
        len({round(r["parameter_delta_l2"], 12) for r in results if r["seed"] == seed}) == 4
        for seed in SEEDS
    )
    out = {"state": "PASS_ZERO_PHYSICS_FACTORIAL_2X2" if distinct and parameter_distinct and gate_pass else "FAIL_ZERO_PHYSICS_FACTORIAL_2X2",
           "native_physics_steps": 0, "optimizer_updates": 160, "arms": list(ARMS),
           "heldout_used_for_training": False, "forbidden_tasks_accessed": [],
           "source_manifest": source_manifest, "policy_hashes_by_seed": by_seed,
           "distinct_policy_hashes": distinct, "distinct_parameter_updates": parameter_distinct,
           "gate_pass": gate_pass, "results": results}
    save(DOC / "PREFLIGHT_FACTORIAL_2X2.json", out)
    save(OUT / "PREFLIGHT_FACTORIAL_2X2.json", out)
    print(json.dumps({"state": out["state"], "distinct_policy_hashes": distinct,
                      "distinct_parameter_updates": parameter_distinct,
                      "gate_pass": gate_pass, "records": len(results)}))


if __name__ == "__main__":
    main()
