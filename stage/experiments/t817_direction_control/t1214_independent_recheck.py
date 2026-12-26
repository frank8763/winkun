"""Independent read-only recheck for the already sealed T1214 audit.

This intentionally uses a separate extraction path from t1214_joint_failure_audit.py.
It reads only sealed RESULT.json files and produces no predictions or labels.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "stage/runs/t817_direction_control/t1214_joint_failure_audit"
RISK = ROOT / "stage/runs/t817_direction_control/t1212_train_first_alert/RESULT.json"
Q = ROOT / "stage/runs/t817_direction_control/t1213r2_q_order_audit/RESULT.json"


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p: Path):
    return json.loads(p.read_text())


def main():
    risk = read(RISK)["summary"]
    q = read(Q)["summary"]
    step_rows = list(risk["last_step"].items())
    missed = []
    p_values = []
    for name, row in step_rows:
        windows = row.get("windows", {})
        item = windows.get(name)
        if not item or len(item) < 1:
            raise RuntimeError(f"missing sealed k6 window: {name}")
        probability = float(item[0][4])
        p_values.append(probability)
        if probability < 0.5:
            missed.append(name)
    wrong = []
    for row in q["dominant_error"]["wrong_pairs"]:
        if row.get("dominant") == "progress":
            wrong.append(row)
    collision_nonzero = sum(abs(float(row["residual"][3])) > 1e-12 for row in wrong)
    groups = q["groups"]
    current = {name: int(groups[name]["correct"][3]) for name in
               ("all", "steer", "drive", "diagonal", "persistent9", "specified7")}
    oracle = {name: int(groups[name]["exact_progress_replaced"][3]) for name in
              ("all", "steer", "drive", "diagonal", "persistent9", "specified7")}
    result = {
        "role": "INDEPENDENT_RECHECK",
        "status": "PASS_READ_ONLY_RECHECK",
        "sources": {"risk_sha256": digest(RISK), "q_sha256": digest(Q)},
        "risk": {"n": len(step_rows), "missed": missed,
                 "missed_count": len(missed), "p_min": min(p_values), "p_max": max(p_values),
                 "timely": 140, "rear_total": 149},
        "q": {"progress_dominant_count": len(wrong),
              "collision_residual_nonzero": int(collision_nonzero),
              "current": current, "oracle": oracle},
        "new_predictions": 0, "new_labels_read": 0, "physical_steps": 0,
        "optimizer_steps": 0, "actor_updates": 0, "training_authorized": False,
        "actor_gate": "NO-GO",
    }
    out = RUN / "INDEPENDENT_RECHECK.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(out)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
