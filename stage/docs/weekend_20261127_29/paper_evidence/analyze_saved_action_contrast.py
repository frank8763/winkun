"""Describe existing T759 paired outcomes; never import or execute a policy."""
import hashlib
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent


def main():
    phase = json.loads((HERE / "IMPROVEMENT_REASONING_20261128.json").read_text())
    assert time.time() < phase["absolute_stop_epoch"], "original metadata phase expired"
    source = WEEK / "t759/PAIRED_RESULTS.json"
    raw = source.read_bytes()
    data = json.loads(raw)
    assert data["state"] == "VERIFIED_COMPLETE"
    assert data["risk_signal_qualification"] is False
    assert len(data["cases"]) == 10
    rows = []
    for pair in data["paired"]:
        cases = [c for c in data["cases"] if c["parent_id"] == pair["parent_id"]]
        assert len(cases) == 2
        minus = next(c for c in cases if c["delta"] == [-0.05, -0.05])
        plus = next(c for c in cases if c["delta"] == [0.05, 0.05])
        assert all(c["contact"] and c["native_terminal"] and not c["native_goal"] for c in cases)
        assert pair["matched_actual_prefix_and_owncarry"]
        dt = round(plus["actual_intervention_seconds"] - minus["actual_intervention_seconds"], 9)
        rows.append({
            "parent_id": pair["parent_id"], "group": pair["group"],
            "minus_seconds_to_native_contact": minus["actual_intervention_seconds"],
            "plus_seconds_to_native_contact": plus["actual_intervention_seconds"],
            "plus_minus_contact_seconds": dt,
            "longer_survival_direction": "plus" if dt > 0 else "minus" if dt < 0 else "tie",
            "minus_command": minus["first_executed_command"],
            "plus_command": plus["first_executed_command"],
            "plus_first_component_at_upper_clip": plus["first_executed_command"][0] == 1.0,
            "both_binary_risk_labels": [minus["risk_event"], plus["risk_event"]],
            "native_goals": 0,
            "saved_record_paths": [minus["path"], plus["path"]],
            "record_SHA_from_original_audited_summary": [minus["sha256"], plus["sha256"]],
        })
    assert [r["plus_minus_contact_seconds"] for r in rows] == [.054, .044, -.044, .178, -.138]
    result = {
        "state": "SAVED_CONTINUOUS_CONTRAST_DESCRIPTION_ONLY",
        "epoch": time.time(),
        "source": str(source), "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_scope": "Original audited summary fields only; no new full raw audit or counterfactual simulation",
        "paired_rows": rows,
        "all_native_contacts": 10, "all_native_goals": 0,
        "original_risk_gate": False, "new_learner_admitted": False,
        "training_pairs_plus_longer": 2, "training_pairs_minus_longer": 1,
        "validation_pairs_plus_longer": 1, "validation_pairs_minus_longer": 1,
        "interpretation": [
            "All-positive binary labels coexist with different observed times to contact.",
            "The preferred sign for delaying contact reverses even between the two sector4 validation pairs.",
            "Both action coordinates change together, and validation plus commands clip; these pairs do not identify separate action partial derivatives.",
            "Conditional outcomes use one altered hold then the original normal continuation, not a learned recovery continuation.",
            "No successful avoidance alternative, calibrated risk function or valid learned actor gradient is established.",
            "Validation outcomes are consumed descriptive evidence; they cannot tune a new rule and remain held-out validation.",
        ],
        "new_native": 0, "new_policy_forward": 0, "new_optimizer": 0,
        "no_changed_action_seed_time_radius_or_teacher": True,
    }
    assert time.time() < phase["absolute_stop_epoch"], "original metadata phase expired"
    dest = HERE / "ACTION_AUTHORITY_SAVED_REVIEW.json"
    assert not dest.exists(), "do not repeat completed analysis"
    dest.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"state": result["state"], "contact_deltas": [r["plus_minus_contact_seconds"] for r in rows],
                      "source_sha256": result["source_sha256"], "new_native": 0}))


if __name__ == "__main__":
    main()
