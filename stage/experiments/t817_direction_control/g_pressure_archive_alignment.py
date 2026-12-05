"""Compare the already audited seed-0 G records without loading a model."""

import hashlib
import json

import numpy as np

from g_seed0_pressure import ROOT, T801, check_resources


DOC = ROOT / "stage/docs/day_20261205/t817_direction_control"
RUN = ROOT / "stage/runs/t817_direction_control/g_seed0_pressure"
OLD = ROOT / "stage/runs/t801_preupdate_native_retention"


def read(path):
    return json.loads(path.read_text())


def load(path, row, audit, expected_policy):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == row["raw_sha256"] == audit
    with np.load(path, allow_pickle=False) as record:
        assert record["task"].item() == row["task"]
        assert record["policy"].item() == expected_policy
        assert record["steps_charged"].item() == row["physics"]
        assert record["record_origin"].item() == "LIVE_NATIVE"
        assert record["seed"].tolist() == [-1, -1]
        keys = ("initial", "scene", "goal", "step_cap", "states", "actions", "counts", "end_flags")
        return {key: record[key].copy() for key in keys}


def compare(left, right):
    keys = ("initial", "scene", "goal", "step_cap")
    assert all(left[key].tobytes() == right[key].tobytes() for key in keys)
    shared = 0
    max_shared = min(len(left["states"]), len(right["states"]))
    while shared < max_shared and left["states"][shared].tobytes() == right["states"][shared].tobytes():
        shared += 1
    assert shared
    positions = np.flatnonzero(np.any(left["actions"][:shared] != right["actions"][:shared], axis=1))
    first = int(positions[0]) if len(positions) else None
    difference = None if first is None else dict(
        decision_zero_based=first, elapsed_historic_physics=int(left["counts"][:first].sum()),
        historical=left["actions"][first].tolist(), current=right["actions"][first].tolist(),
        current_minus_historical=(right["actions"][first].astype(float) - left["actions"][first]).tolist())
    return dict(initial_state_scene_goal_and_cap_match=True, shared_observation_rows=shared,
                first_command_difference_on_shared_history=difference,
                historical_terminal_flags=left["end_flags"][-1].tolist(),
                current_terminal_flags=right["end_flags"][-1].tolist())


def main():
    check_resources()
    historic, current = read(OLD / "main.json"), read(RUN / "main_result.json")
    audit_old, audit_new = read(T801 / "AUDIT.json"), read(RUN / "audit_result.json")
    assert audit_old["state"] == "PASS_T801_COLD_LOAD_AUDIT"
    result = read(DOC / "g_seed0_pressure/EXECUTION.json")
    assert result["audit_pass"]
    assert read(DOC / "g_seed0_pressure/BACKUP_READBACK_RECEIPT.json")["members"] == 30
    assert current["rows"] == audit_new["rows"]
    assert current["training"] == audit_new["training"]
    source = [item for item in read(T801 / "PREFLIGHT.json")["source_manifest"] if item["seed"] == 0]
    assert source == current["training"]["source_manifest"]
    rows = {}
    for i, task in enumerate(("dev_task6_21", "hold_task6_06")):
        old, new = historic["rows"][7 + i], current["rows"][i]
        assert old["task"] == new["task"] == task and old["stage"] == f"G_old_{'ab'[i]}"
        before = load(OLD / old["record"], old, audit_old["checks"][7 + i]["sha256"], old["policy_sha256"])
        after = load(RUN / f"episode_{i:02d}.npz", new, audit_new["rows"][i]["raw_sha256"],
                     current["training"]["policy_sha256"])
        rows[task] = dict(historical_safe=old["safe"], current_safe=new["safe"],
                          historical_physics=old["physics"], current_physics=new["physics"],
                          **compare(before, after))
    base = historic["update_traces"]["seed0_G"]["updates"]
    live = current["training"]["batch_trace"]
    weights = [np.subtract(b["weights"], a["weights"]).tolist() for a, b in zip(base, live, strict=True)]
    assert len(weights) == 6 and all(any(delta) for delta in weights)
    check_resources()
    output = dict(state="AUDITED_ARCHIVES_SAME_RESETS_BUT_DISTINCT_G_UPDATES", rows=rows,
                  current_minus_historical_g_weights_by_batch=weights,
                  max_abs_g_weight_difference=np.abs(weights).max().item(),
                  models_loaded=0, optimizer_steps=0, native_physics_steps=0)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
