"""Audit the saved T816 outputs and rescore unmodified G proposals."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261205/t816_outcome_only"
RUN = ROOT / "stage/runs/t816_outcome_only"
WEIGHTS = (3.5, 2.5)
COMMAND_MARGIN = 2e-4


def main():
    original = (RUN / "PREFLIGHT.json").read_bytes()
    assert original == (DOC / "PREFLIGHT.json").read_bytes()
    report = json.loads(original)
    assert report["state"] == "PASS_ZERO_PHYSICS_T816"
    assert report["native_physics_steps"] == 0 and not report["native_started"]
    assert report["outcome_threshold"] == 1e-3
    assert set(report["arms"]) == {"seed0", "seed1"}
    threshold = report["outcome_threshold"]
    audited = {}
    for seed, arms in report["arms"].items():
        assert set(arms) == {"U", "M_cmd", "C_outcome_only"}
        assert len({arm["policy_sha256"] for arm in arms.values()}) == 3
        candidates = arms["U"]["rows"]
        command = arms["M_cmd"]["rows"]
        gated = arms["C_outcome_only"]["rows"]
        assert len(candidates) == len(command) == len(gated) == 6
        assert all(row["alpha"] == 1 for row in candidates)
        assert all(row["local_command_delta"] <= COMMAND_MARGIN for row in command)

        comparisons = []
        for batch, (unmodified, accepted) in enumerate(zip(candidates, gated, strict=True)):
            assert unmodified["batch"] == accepted["batch"] == batch
            assert 0 < accepted["alpha"] <= 1
            assert accepted["outcome_active"] == (accepted["alpha"] < 1)
            assert accepted["outcome_score"] <= threshold
            deltas = [score / weight for score, weight in zip(unmodified["outcome_scores"], WEIGHTS, strict=True)]
            mean_weight = sum(WEIGHTS) / len(WEIGHTS)
            scores = {
                "original": max(unmodified["outcome_scores"]),
                "equal_weight": mean_weight * max(deltas),
                "swapped_weights": max(delta * weight for delta, weight in zip(deltas, reversed(WEIGHTS), strict=True)),
            }
            assert all(math.isfinite(score) and score >= 0 for score in scores.values())
            assert scores["original"] == unmodified["outcome_score"]
            comparisons.append({
                "batch": batch,
                "scores_on_unmodified_G_proposal": scores,
                "would_shrink_full_proposal": {name: score > threshold for name, score in scores.items()},
            })

        audited[seed] = {
            "scaled_batches": sum(row["alpha"] < 1 for row in gated),
            "minimum_accepted_alpha": min(row["alpha"] for row in gated),
            "old_local_command_margin_exceedances": sum(row["local_command_delta"] > COMMAND_MARGIN for row in gated),
            "old_recursive_command_margin_exceedances": sum(row["closed_loop_command_delta"] > COMMAND_MARGIN for row in gated),
            "old_local_command_delta_max": max(row["local_command_delta"] for row in gated),
            "old_recursive_command_delta_max": max(row["closed_loop_command_delta"] for row in gated),
            "binding_source_counts_in_scaled_batches": [
                sum(row["alpha"] < 1 and row["outcome_scores"][index] == row["outcome_score"] for row in gated)
                for index in range(len(WEIGHTS))
            ],
            "fixed_proposal_threshold_comparisons": comparisons,
        }

    print(json.dumps({
        "state": "PASS_SAVED_TRACE_AUDIT",
        "source_sha256": hashlib.sha256(original).hexdigest(),
        "scope": "Saved scalars and hashes, without reconstructing candidate policies",
        "outcome_threshold": threshold,
        "old_command_margin": COMMAND_MARGIN,
        "source_multipliers": WEIGHTS,
        "audit_added_native_steps": 0,
        "audit_added_optimizer_steps": 0,
        "seeds": audited,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
