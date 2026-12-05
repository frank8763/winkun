"""Check accepted coefficients and policy hashes from the original receipt."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261205/t815_parallel_acceptance"
RUN = ROOT / "stage/runs/t815_parallel_acceptance"


def main():
    original = (RUN / "PREFLIGHT.json").read_bytes()
    assert original == (DOC / "PREFLIGHT.json").read_bytes()
    result = json.loads(original)
    assert result["state"] == "FAIL_DISTINCT_HASHES"
    assert result["native_physics_steps"] == 0 and not result["native_started"]
    threshold = result["outcome_threshold"]
    assert threshold == 1e-3 and set(result["arms"]) == {"seed0", "seed1"}
    seeds = {}
    for seed, arms in result["arms"].items():
        state = arms["M_state"]
        parallel = arms["C_parallel"]
        assert len(state["rows"]) == len(parallel["rows"]) == 6
        state_scores = []
        differences = []
        for batch, (baseline, augmented) in enumerate(zip(state["rows"], parallel["rows"], strict=True)):
            assert baseline["batch"] == augmented["batch"] == batch
            state_scores.append(baseline["outcome_score"])
            if baseline["alpha"] != augmented["alpha"]:
                differences.append(batch)
            assert {k: v for k, v in baseline.items() if k != "outcome_active"} == {
                k: v for k, v in augmented.items() if k != "outcome_active"
            }
        assert not differences and max(state_scores) < threshold
        assert state["policy_sha256"] == parallel["policy_sha256"] == arms["M_cmd"]["policy_sha256"]
        assert state["policy_sha256"] != arms["U"]["policy_sha256"]
        seeds[seed] = {
            "batches": len(state_scores),
            "alpha_differences": differences,
            "state_scores": state_scores,
            "state_max_score": max(state_scores),
            "state_and_parallel_final_policy_sha256": state["policy_sha256"],
            "original_threshold_crossings": sum(row["outcome_active"] for row in parallel["rows"]),
            "parallel_batches_with_alpha_above_005": sum(row["alpha"] > 0.05 for row in parallel["rows"]),
        }
    audit = {
        "state": "SAVED_TRACE_AUDIT_PASS_PARALLEL_CONSTRAINT_REDUNDANT",
        "scope": "saved coefficients, metrics and final policy hashes",
        "source_sha256": hashlib.sha256(original).hexdigest(),
        "outcome_threshold": threshold,
        "observed_batches_with_changed_alpha": sum(len(row["alpha_differences"]) for row in seeds.values()),
        "original_threshold_crossings": sum(row["original_threshold_crossings"] for row in seeds.values()),
        "audit_added_native_steps": 0,
        "audit_added_optimizer_steps": 0,
        "seeds": seeds,
    }
    print(json.dumps(audit, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
