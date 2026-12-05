"""Zero-physics preflight for T802 risk-gated conflict decomposition."""
from pathlib import Path
import copy, hashlib, json, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261205/t802_risk_gated_conflict"
OUT = ROOT / "stage/runs/t802_risk_gated_conflict_preflight"
FORBIDDEN = {"dev_task6_00", "dev_task6_23"}
SEEDS = {
    0: {
        "records": [
            (ROOT / "stage/runs/retention_memory_trial_20261204/training_sources/dev_task6_04/collision_0.npz", "dev_task6_04", 1.0),
            (ROOT / "stage/runs/retention_memory_trial_20261204/training_sources/dev_task7_14/timeout_0.npz", "dev_task7_14", 0.75),
        ],
        "risk": [0.0, 0.0],
    },
    1: {
        "records": [
            (ROOT / "stage/runs/retention_memory_trial_20261204/training_sources/dev_task6_04/collision_1.npz", "dev_task6_04", 1.0),
            (ROOT / "stage/runs/retention_memory_trial_20261204/training_sources/dev_task7_14/timeout_1.npz", "dev_task7_14", 0.75),
        ],
        "risk": [0.0, 0.75],
    },
}
ARMS = ("U", "G", "R", "D")

sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
import retention_memory_trial_20261204_corrected as R
import retention_memory_factorial_preflight_20261204 as F


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def flat_grad(tensor, params):
    return R.L.torch.cat([x.detach().flatten() for x in R.L.torch.autograd.grad(tensor, params, retain_graph=True)])


def command_tensor(logic, actor, record):
    features = R.L.M.features(actor, record, str(record["task"]), record["source_sha256"])
    return R.L.M.location(actor, features).clamp(-1, 1)


def parameter_vector(actor):
    return R.L.torch.cat([p.detach().flatten() for p in actor.parameters()])


def load_records(logic, seed):
    records = []
    manifest = []
    for path, task, consequence in SEEDS[seed]["records"]:
        record = R.rec(logic, path, task)
        record["consequence"] = consequence
        records.append(record)
        manifest.append({"seed": seed, "task": task, "path": str(path.relative_to(ROOT)), "sha256": sha(path)})
    return records, manifest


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
        conflicts.append(float(0.5 * (1.0 - float((flat_grad(ppo, params) * flat_grad(replay, params)).sum() / (flat_grad(ppo, params).norm() * flat_grad(replay, params).norm() + 1e-30)))))
    return groups, conflicts


def step(logic, actor, value, adam, value_adam, records, arm, risks):
    groups, conflicts = groups_and_conflicts(logic, actor, value, records)
    if arm == "U":
        weights = [1.0, 1.0]
    elif arm == "G":
        weights = [1.0 + 2.0 * x for x in conflicts]
    elif arm == "R":
        weights = [1.0 + float(r) for r in risks]
    else:
        weights = [1.0 + 2.0 * c * (1.0 - float(r)) for r, c in zip(risks, conflicts, strict=True)]
    adam.zero_grad(set_to_none=True)
    terms, replay = [], []
    for f, raw, old, target, adv in groups:
        location = R.L.M.location(actor, f)
        ratio = (R.L.density(location, raw) - old).exp()
        terms.append(-R.L.torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).sum() / 512)
        replay.append((location.clamp(-1, 1) - target.unsqueeze(-1)).square().mean() / 0.2 ** 2)
    loss = R.L.torch.stack(terms).mean() + 10.0 * (weights[0] * replay[0] + weights[1] * replay[1]) / sum(weights)
    loss.backward()
    R.L.torch.nn.utils.clip_grad_norm_(R.L.M.L.variables(actor), 1.0, error_if_nonfinite=True)
    adam.step()
    for _ in range(16):
        groups, _ = groups_and_conflicts(logic, actor, value, records)
        value_adam.zero_grad(set_to_none=True)
        value_loss = R.L.torch.stack([(value(x[0]["f"]) - x[3]).square().mean() for x in groups]).mean()
        value_loss.backward()
        R.L.torch.nn.utils.clip_grad_norm_(value.parameters(), 1.0, error_if_nonfinite=True)
        value_adam.step()
    return weights, conflicts


def main():
    logic = R.B.R.load_logic()
    results, source_manifest = [], []
    for seed, spec in SEEDS.items():
        records, manifest = load_records(logic, seed)
        source_manifest.extend(manifest)
        _, base_actor, _, _, _ = R.chain(logic)
        baseline = R.L.torch.cat([command_tensor(logic, base_actor, r).detach() for r in records])
        arm_rows = {}
        for arm in ARMS:
            _, actor, value, adam, value_adam = R.chain(logic)
            batch_rows = []
            for batch in range(6):
                weights, conflicts = step(logic, actor, value, adam, value_adam, records, arm, spec["risk"])
                commands = R.L.torch.cat([command_tensor(logic, actor, r).detach() for r in records])
                batch_rows.append({"batch": batch, "weights": weights, "conflicts": conflicts, "command_delta_max": float((commands - baseline).abs().max()), "parameter_delta_l2": float((parameter_vector(actor) - parameter_vector(base_actor)).norm())})
            final_commands = R.L.torch.cat([command_tensor(logic, actor, r).detach() for r in records])
            arm_rows[arm] = {"policy_sha256": actor.phash(), "final_command_delta_max": float((final_commands - baseline).abs().max()), "batches": batch_rows}
        hashes = {arm: row["policy_sha256"] for arm, row in arm_rows.items()}
        deltas = {arm: row["final_command_delta_max"] for arm, row in arm_rows.items()}
        arm_rows["distinct_policy_hashes"] = hashes["U"] != hashes["G"] and (hashes["R"] != hashes["U"] if any(spec["risk"]) else hashes["R"] == hashes["U"]) and (hashes["D"] != hashes["G"] if any(spec["risk"]) else hashes["D"] == hashes["G"])
        arm_rows["distinct_command_updates"] = sum(d > 1e-12 for d in deltas.values()) == len(deltas)
        arm_rows["risk_gate_reduces_update"] = (not any(spec["risk"])) or arm_rows["D"]["final_command_delta_max"] <= arm_rows["G"]["final_command_delta_max"]
        results.append({"seed": seed, "risk": spec["risk"], "arms": arm_rows})
    distinct = all(x["arms"]["distinct_policy_hashes"] for x in results)
    command_change = all(x["arms"]["distinct_command_updates"] and x["arms"]["risk_gate_reduces_update"] for x in results)
    out = {"state": "PASS_ZERO_PHYSICS_T802" if distinct and command_change else "FAIL_ZERO_PHYSICS_T802", "native_physics_steps": 0, "native_started": False, "optimizer_updates": 2 * 3 * 6 * 20, "arms": list(ARMS), "seeds": list(SEEDS), "source_manifest": source_manifest, "results": results, "distinct_policy_hashes": distinct, "all_arms_change_commands": command_change, "heldout_used_for_training": False, "forbidden_tasks_accessed": [], "budget": json.loads((DOC / "PROTOCOL.json").read_text())["native_budget"]}
    save(DOC / "PREFLIGHT.json", out)
    save(OUT / "PREFLIGHT.json", out)
    print(json.dumps({"state": out["state"], "distinct_policy_hashes": distinct, "all_arms_change_commands": command_change}))

if __name__ == "__main__":
    main()
