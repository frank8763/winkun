"""T816 zero-physics outcome-only acceptance ablation."""
from pathlib import Path
import copy
import importlib.util
import json
import hashlib

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261205/t816_outcome_only"
OUT = ROOT / "stage/runs/t816_outcome_only"
spec = importlib.util.spec_from_file_location("t810", ROOT / "stage/experiments/t810_q1_preflight/preflight.py")
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
R = P.R
ARMS = ("U", "M_cmd", "C_outcome_only")
SEEDS = (0, 1)
THRESHOLD = 1e-3


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def outcome_score(logic, actor, before, source):
    values = []
    for record, severity in zip(source, (2.5, 1.5), strict=True):
        delta = float((P.command(logic, actor, record) - P.command(logic, before, record)).abs().max())
        values.append(delta * (1.0 + severity))
    return max(values), values


def outcome_project(logic, actor, before, source):
    def score(candidate):
        return outcome_score(logic, candidate, before, source)

    initial, values = score(actor)
    if initial <= THRESHOLD:
        return 1.0, initial, values, False
    low, high = 0.0, 1.0
    for _ in range(40):
        alpha = (low + high) / 2.0
        candidate = copy.deepcopy(before)
        with R.L.torch.no_grad():
            for destination, old, new in zip(candidate.parameters(), before.parameters(), actor.parameters(), strict=True):
                destination.copy_(old + alpha * (new - old))
        if score(candidate)[0] <= THRESHOLD:
            low = alpha
        else:
            high = alpha
    with R.L.torch.no_grad():
        for destination, old, new in zip(actor.parameters(), before.parameters(), actor.parameters(), strict=True):
            destination.copy_(old + low * (new - old))
    final, values = score(actor)
    return low, final, values, True


def run_seed(logic, seed):
    source = P.source_records(logic, seed)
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
                alpha = 1.0
                outcome, values = outcome_score(logic, actor, before, source)
                active = False
                local, hidden, closed = P.measure(logic, actor, before, protected)
            elif arm == "M_cmd":
                alpha, local, hidden, closed = P.project(logic, actor, before, protected, False)
                outcome, values = outcome_score(logic, actor, before, source)
                active = False
            else:
                alpha, outcome, values, active = outcome_project(logic, actor, before, source)
                local, hidden, closed = P.measure(logic, actor, before, protected)
            rows.append({"batch": batch, "alpha": alpha, "local_command_delta": local, "hidden_delta": hidden, "closed_loop_command_delta": closed, "outcome_score": outcome, "outcome_scores": values, "outcome_active": active, "parameter_delta_l2": float((P.vector(actor) - P.vector(baseline)).norm())})
        results[arm] = {"policy_sha256": actor.phash(), "rows": rows}
    return results


def main():
    logic = P.R.B.R.load_logic()
    out = {"state": "PASS_ZERO_PHYSICS_T816", "native_physics_steps": 0, "native_started": False, "outcome_threshold": THRESHOLD, "arms": {}, "seeds": list(SEEDS), "heldout_used_for_training": False, "forbidden_tasks_accessed": []}
    for seed in SEEDS:
        out["arms"][f"seed{seed}"] = run_seed(logic, seed)
    active = 0
    for seed in SEEDS:
        data = out["arms"][f"seed{seed}"]
        hashes = {data[arm]["policy_sha256"] for arm in ARMS}
        if len(hashes) != len(ARMS): out["state"] = "FAIL_DISTINCT_HASHES"
        for arm in ARMS:
            if not all(row["parameter_delta_l2"] > 1e-8 for row in data[arm]["rows"]): out["state"] = "FAIL_NONZERO_UPDATE"
        active += sum(row["outcome_active"] for row in data["C_outcome_only"]["rows"])
        if sum(row["alpha"] > 0.05 for row in data["C_outcome_only"]["rows"]) < 2: out["state"] = "FAIL_OUTCOME_ONLY_FROZEN"
    if active == 0: out["state"] = "FAIL_OUTCOME_ONLY_INACTIVE"
    save(DOC / "PREFLIGHT.json", out); save(OUT / "PREFLIGHT.json", out)
    print(json.dumps({"state": out["state"], "native_physics_steps": 0, "outcome_active_batches": active}))


if __name__ == "__main__": main()
