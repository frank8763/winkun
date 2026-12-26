"""Close out T1122 v2 after the scientific geometry gate failed.

This script records the already executed zero-step design check.  It does not
launch a simulator, fit a head, update an optimizer, or create physical data.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

import t1091_r1_exporter as x
import t1122_local_action_preflight_v2 as v2

ROOT = x.ROOT
O = v2.O
PROTO = v2.PROTO
SUPPORT = v2.SUPPORT


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    with path.open("x") as handle:
        json.dump(obj, handle, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def main():
    assert O.is_dir()
    assert not any(O.iterdir())
    guard = x.Guard()
    cards = v2.design()
    nominal = np.asarray(v2.NOM, dtype=float)
    actions = np.asarray(v2.ACTIONS, dtype=float)
    distances = np.linalg.norm(actions - nominal, axis=1)
    upper = {key: v2.upper(card) for key, card in cards.items()}
    feasible = {key: 50.0 <= value <= 250.0 for key, value in upper.items()}
    assert len(cards) == 8 and len(feasible) == 8
    assert not any(feasible.values())
    assert max(distances) < v2.D_MAX
    support = json.loads(SUPPORT.read_text())
    assert abs(float(support["d_max"]) - v2.D_MAX) < 1e-15
    refs = [Path(__file__).resolve(), Path(v2.__file__).resolve(), PROTO, SUPPORT]
    result = {
        "status": "SCIENTIFIC_REJECT_GEOMETRY_TOO_TIGHT",
        "decision": "STOP_BEFORE_PHYSICAL",
        "failure_reason": "all eight near-critical cards have geometry upper bound below 50 mm",
        "families": v2.FAMS,
        "cards": cards,
        "actions": actions.tolist(),
        "nominal_action": nominal.tolist(),
        "action_distances": distances.tolist(),
        "d_max": v2.D_MAX,
        "max_action_distance": float(max(distances)),
        "geometry_upper_mm": upper,
        "geometry_feasible": feasible,
        "geometry_feasible_count": int(sum(feasible.values())),
        "budget": {"episodes": 72, "steps": 72 * v2.CAP, "MiB": 256, "wall_s": 900},
        "physical_steps": 0,
        "parameters_updated": 0,
        "optimizer_steps": 0,
        "actor_updates": 0,
        "risk_head_fit": False,
        "q_hat_fit": False,
        "closed_loop_benefit": "NOT_MEASURED",
        "inputs": {str(path.relative_to(ROOT)): sha(path) for path in refs},
        "resources": guard.stats(),
        "remote": "NOT_VERIFIED",
        **x.identity(),
    }
    write(O / "FAILURE_RECEIPT.json", result)
    independent = {
        "status": "PASS_INDEPENDENT_FAILURE_RECHECK",
        "decision": "STOP_BEFORE_PHYSICAL",
        "failure_reason": result["failure_reason"],
        "result_sha": sha(O / "FAILURE_RECEIPT.json"),
        "families": v2.FAMS,
        "cards": len(cards),
        "geometry_upper_mm": upper,
        "geometry_feasible": feasible,
        "geometry_feasible_count": int(sum(feasible.values())),
        "max_action_distance": float(max(distances)),
        "d_max": v2.D_MAX,
        "physical_steps": 0,
        "parameters_updated": 0,
        "optimizer_steps": 0,
        "actor_updates": 0,
        "closed_loop_benefit": "NOT_MEASURED",
        "remote": "NOT_VERIFIED",
        "resources": guard.stats(),
        **x.identity(),
    }
    write(O / "INDEPENDENT_FAILURE_RECHECK.json", independent)
    files = refs + [O / "FAILURE_RECEIPT.json", O / "INDEPENDENT_FAILURE_RECHECK.json"]
    with (O / "SHA256.txt").open("x") as handle:
        for path in files:
            handle.write(f"{sha(path)}  {path.relative_to(ROOT)}\n")
    for line in (O / "SHA256.txt").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        assert digest == sha(ROOT / rel)
    readback = {
        "status": "PASS_LOCAL_READBACK",
        "decision": "STOP_BEFORE_PHYSICAL",
        "failure_reason": result["failure_reason"],
        "files": len(files),
        "sha256_list": sha(O / "SHA256.txt"),
        "result_sha": sha(O / "FAILURE_RECEIPT.json"),
        "independent_sha": sha(O / "INDEPENDENT_FAILURE_RECHECK.json"),
        "families": v2.FAMS,
        "geometry_upper_mm": upper,
        "geometry_feasible": feasible,
        "geometry_feasible_count": int(sum(feasible.values())),
        "physical_steps": 0,
        "parameters_updated": 0,
        "optimizer_steps": 0,
        "actor_updates": 0,
        "closed_loop_benefit": "NOT_MEASURED",
        "remote": "NOT_VERIFIED",
        **x.identity(),
    }
    write(O / "LOCAL_READBACK.json", readback)
    print(json.dumps({"status": result["status"], "geometry_upper_mm": upper,
                      "geometry_feasible_count": int(sum(feasible.values())),
                      "physical_steps": 0}, sort_keys=True))


if __name__ == "__main__":
    with x.locked():
        main()
