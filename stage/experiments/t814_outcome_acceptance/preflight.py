"""T814 zero-physics outcome-conditioned acceptance ablation."""
from pathlib import Path
import copy
import json
import importlib.util
import hashlib

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261205/t814_outcome_acceptance"
OUT = ROOT / "stage/runs/t814_outcome_acceptance"
spec = importlib.util.spec_from_file_location("t810", ROOT / "stage/experiments/t810_q1_preflight/preflight.py")
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
R = P.R

ARMS = ("U", "M_cmd", "M_state", "C_outcome")
SEEDS = (0, 1)
OUTCOME_THRESHOLD = 1e-3


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def outcome_source(logic, seed):
    records = P.source_records(logic, seed)
    labels = [2.5, 1.5]
    return list(zip(records, labels, strict=True))


def outcome_score(logic, actor, before, source):
    values = []
    for record, label in source:
        delta = float((P.command(logic, actor, record) - P.command(logic, before, record)).abs().max())
        values.append(delta * (1.0 + label))
    return max(values), values


def run_seed(logic, seed):
    source = P.source_records(logic, seed)
    outcome_source_records = outcome_source(logic, seed)
    protected = P.retained_records(logic, seed)
    results = {}
    for arm in ARMS:
        _, actor, value, adam, value_adam = R.chain(logic)
        baseline = copy.deepcopy(actor)
        rows = []
        for batch in range(6):
            before = copy.deepcopy(actor)
            P.update(logic, actor, value, adam, value_adam, source, "G")
            if arm == "U":
                alpha, local, hidden, closed = 1.0, *P.measure(logic, actor, before, protected)
            else:
                alpha, local, hidden, closed = P.project(logic, actor, before, protected, arm in ("M_state", "C_outcome"))
            score, score_values = outcome_score(logic, actor, before, outcome_source_records)
            rolled_back = arm == "C_outcome" and score > OUTCOME_THRESHOLD
            if rolled_back:
                with R.L.torch.no_grad():
                    for destination, old in zip(actor.parameters(), before.parameters(), strict=True): destination.copy_(old)
                alpha = 0.0
                local, hidden, closed = P.measure(logic, actor, before, protected)
            rows.append({"batch": batch, "alpha": alpha, "local_command_delta": local, "hidden_delta": hidden, "closed_loop_command_delta": closed, "outcome_score": score, "outcome_scores": score_values, "rolled_back": rolled_back, "parameter_delta_l2": float((P.vector(actor) - P.vector(baseline)).norm())})
        results[arm] = {"policy_sha256": actor.phash(), "rows": rows}
    return results


def main():
    logic = P.R.B.R.load_logic(); out = {"state": "PASS_ZERO_PHYSICS_T814", "native_physics_steps": 0, "native_started": False, "outcome_threshold": OUTCOME_THRESHOLD, "arms": {}, "seeds": list(SEEDS), "heldout_used_for_training": False, "forbidden_tasks_accessed": []}
    for seed in SEEDS: out["arms"][f"seed{seed}"] = run_seed(logic, seed)
    rollback_count = 0
    for seed in SEEDS:
        data = out["arms"][f"seed{seed}"]
        if len({data[arm]["policy_sha256"] for arm in ARMS}) != len(ARMS): out["state"] = "FAIL_DISTINCT_ACCEPTANCE_HASHES"
        if sum(row["rolled_back"] for row in data["C_outcome"]["rows"]): rollback_count += 1
        for arm in ARMS:
            if not all(row["parameter_delta_l2"] > 1e-8 for row in data[arm]["rows"]): out["state"] = "FAIL_NONZERO_ACCEPTED_UPDATE"
        if sum(row["alpha"] > 0.05 for row in data["C_outcome"]["rows"]) < 2: out["state"] = "FAIL_OUTCOME_GATE_FROZEN"
    if rollback_count == 0: out["state"] = "FAIL_OUTCOME_GATE_INACTIVE"
    save(DOC / "PREFLIGHT.json", out); save(OUT / "PREFLIGHT.json", out); print(json.dumps({"state": out["state"], "native_physics_steps": 0, "rollback_batches": rollback_count}))


if __name__ == "__main__": main()
