"""T812 zero-physics matched-candidate acceptance ablation."""
from pathlib import Path
import copy
import json
import importlib.util
import sys

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261205/t812_acceptance_ablation"
OUT = ROOT / "stage/runs/t812_acceptance_ablation"
sys.path.insert(0, str(ROOT / "stage/experiments/t810_q1_preflight"))
spec = importlib.util.spec_from_file_location("t810", ROOT / "stage/experiments/t810_q1_preflight/preflight.py")
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
R = P.R

ARMS = ("U", "M_cmd", "M_state", "C_accept")
SEEDS = (0, 1)
CONSEQUENCE_MARGIN = 0.25


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def consequence(logic, actor, record):
    return float(P.consequence_proxy(logic, actor, record).detach())


def consequence_change(logic, actor, before, records):
    changes = []
    for record in records:
        old = consequence(logic, before, record)
        new = consequence(logic, actor, record)
        changes.append(abs(new - old) / (abs(old) + 1e-6))
    return max(changes)


def accept(logic, arm, actor, before, protected):
    if arm == "U":
        local, hidden, closed = P.measure(logic, actor, before, protected)
        return 1.0, local, hidden, closed, False, 0.0
    state_aware = arm in ("M_state", "C_accept")
    alpha, local, hidden, closed = P.project(logic, actor, before, protected, state_aware)
    consequence_delta = consequence_change(logic, actor, before, protected)
    rolled_back = arm == "C_accept" and consequence_delta > CONSEQUENCE_MARGIN
    if rolled_back:
        with R.L.torch.no_grad():
            for destination, old in zip(actor.parameters(), before.parameters(), strict=True):
                destination.copy_(old)
        alpha = 0.0
        local, hidden, closed = P.measure(logic, actor, before, protected)
    return alpha, local, hidden, closed, rolled_back, consequence_delta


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
            conflicts, dynamic, interaction, weights = P.update(logic, actor, value, adam, value_adam, source, "G")
            alpha, local, hidden, closed, rolled_back, consequence_delta = accept(logic, arm, actor, before, protected)
            rows.append({
                "batch": batch,
                "alpha": alpha,
                "local_command_delta": local,
                "hidden_delta": hidden,
                "closed_loop_command_delta": closed,
                "consequence_delta": consequence_delta,
                "rolled_back": rolled_back,
                "parameter_delta_l2": float((P.vector(actor) - P.vector(baseline)).norm()),
                "source_command_delta": max(float((P.command(logic, actor, item) - P.command(logic, baseline, item)).abs().max()) for item in source),
                "conflicts": conflicts,
                "weights": weights,
            })
        results[arm] = {"policy_sha256": actor.phash(), "rows": rows}
    return results


def main():
    logic = P.R.B.R.load_logic()
    out = {"state": "PASS_ZERO_PHYSICS_T812", "native_physics_steps": 0, "native_started": False, "arms": {}, "seeds": list(SEEDS), "acceptance_only": True, "heldout_used_for_training": False, "forbidden_tasks_accessed": []}
    for seed in SEEDS:
        out["arms"][f"seed{seed}"] = run_seed(logic, seed)
    for seed in SEEDS:
        data = out["arms"][f"seed{seed}"]
        if len({data[arm]["policy_sha256"] for arm in ARMS}) != len(ARMS):
            out["state"] = "FAIL_DISTINCT_ACCEPTANCE_HASHES"
        for arm in ARMS:
            rows = data[arm]["rows"]
            if not all(row["parameter_delta_l2"] > 1e-8 for row in rows):
                out["state"] = "FAIL_NONZERO_ACCEPTED_UPDATE"
            if arm in ("M_state", "C_accept") and sum(row["alpha"] > 0.05 for row in rows) < 4:
                out["state"] = "FAIL_STATE_ACCEPTANCE_FROZEN"
        if not any(row["rolled_back"] for row in data["C_accept"]["rows"]):
            out["state"] = "FAIL_CONSEQUENCE_ROLLBACK_INACTIVE"
    DOC.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    save(DOC / "PREFLIGHT.json", out); save(OUT / "PREFLIGHT.json", out)
    print(json.dumps({"state": out["state"], "native_physics_steps": 0, "arms": {seed: {arm: out["arms"][f"seed{seed}"][arm]["policy_sha256"] for arm in ARMS} for seed in SEEDS}}))


if __name__ == "__main__": main()
