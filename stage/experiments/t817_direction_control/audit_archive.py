"""Verify exact saved T792 forks without policy or simulator calls."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
T792 = ROOT / "stage/docs/day_20261201/t792"
TASK = "dev_task6_20"
SPECS = (
    (3, 20, "seed3_single_hold/reset_path_repair", "t792_seed3_single_hold_repaired", True),
    (1, 22, "seed1_control_label", "t792_seed1_control_label", False),
)
PREFIX = (
    "states", "next_states", "actions", "native_counts", "poses", "next_poses",
    "history_poses", "history_goals", "history_times", "hidden_before",
    "innovations", "raw_actions", "locations", "hold_sha256",
)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def terminal(record):
    info = json.loads(record["terminal_json"].tobytes())
    assert info["complete"] and not info["administrative_censor"] and not info["timeout"]
    assert int(record["native_counts"].sum()) == info["physics_steps"] == int(record["steps_charged"])
    assert float(record["max_abs_xy"].max()) <= 7
    return {key: info[key] for key in ("success", "collision", "physics_steps", "remaining_m")}


def inspect_fork(seed, cut, doc, run, collision):
    paths = read(doc / "INPUTS.json")
    result = read(doc / "RESULTS.json")
    receipt = read(doc / "EVIDENCE_REMOTE_RECEIPT.json")
    assert paths["job"]["id"] == result["result"]["task"] == TASK
    assert result["independent_audit"] and receipt["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    inventory = {row["path"]: row["sha256"] for row in read(doc / "evidence_sync/INVENTORY.json")["files"]}
    baseline = ROOT / f"stage/runs/t792_paired_noise_remaining_seeds_final/episode_{seed:02d}.npz"
    fork = run / "branch_0.npz"
    fork_meta = run / "fork_0.json"
    assert paths["failure"]["path"] == str(baseline.relative_to(ROOT))
    assert sha(baseline) == paths["failure"]["sha256"]
    assert sha(fork) == inventory[str(fork.relative_to(ROOT))]
    assert sha(fork_meta) == inventory[str(fork_meta.relative_to(ROOT))]
    if collision:
        recovered_again = run / "branch_1.npz"
        assert sha(recovered_again) == inventory[str(recovered_again.relative_to(ROOT))] == sha(fork)
        assert sha(baseline.with_name("episode_04.npz")) == sha(baseline)

    with np.load(baseline, allow_pickle=False) as a, np.load(fork, allow_pickle=False) as b:
        for record in (a, b):
            assert record["task"].item() == TASK and record["seed"].tolist() == [66920261120, seed]
        for key in ("initial_native_integration", "task_goal_xy", "scene_sha256", "policy"):
            same(a[key], b[key])
        for key in PREFIX:
            same(a[key][:cut], b[key][:cut])
        for key in ("states", "poses", "history_poses", "history_goals", "history_times", "hidden_before", "innovations"):
            same(a[key][cut], b[key][cut])
        meta = read(fork_meta)
        assert meta["prefix_bitwise"] and meta["index"] == cut
        assert hashlib.sha256(b["fork_integration"].tobytes()).hexdigest() == meta["integration_sha256"]
        same(b["fork_integration"][1:3], b["poses"][cut, :2])
        assert meta["physics"] == int(a["native_counts"][:cut].sum()) == 100 * cut
        assert int(b["intervention_index"]) == cut
        assert int(b["intervention_physics"]) == int(b["native_counts"][cut]) == 100
        assert np.flatnonzero(b["ownership"]).tolist() == [cut]
        same(a["actions"][cut], b["candidate_command"])
        same(b["reference_command"], b["simulator_command"])
        same(b["actions"][cut], b["simulator_command"])
        same(b["next_states"][cut, 117:119], b["simulator_command"])
        assert b["candidate_command"].tolist() == meta["t786"]
        assert b["simulator_command"].tolist() == meta["t501"]
        first, second = terminal(a), terminal(b)
        assert first["collision"] == collision and first["success"] != collision
        assert second["success"] and not second["collision"]
        diff = b["simulator_command"].astype(np.float64) - a["actions"][cut].astype(np.float64)
        assert np.any(diff != 0)
        return {
            "seed": seed, "first_fork_decision_zero_based": cut, "prefix_physics": meta["physics"],
            "shared_prefix_fields": list(PREFIX), "fork_integration_sha256": meta["integration_sha256"],
            "baseline_sha256": sha(baseline), "fork_sha256": sha(fork),
            "baseline_terminal": first, "fork_terminal": second,
            "certificate": "archived fork certificate plus independently compared saved prefix",
            "actual_command_delta_drive_steer": diff.tolist(),
            "unit_command_direction": (diff / np.linalg.norm(diff)).tolist(),
            "byte_identical_repeat_each_arm": collision,
        }


def main():
    rows = [inspect_fork(seed, cut, T792 / doc, ROOT / "stage/runs" / run, collision)
            for seed, cut, doc, run, collision in SPECS]
    cosine = float(np.dot(rows[0]["unit_command_direction"], rows[1]["unit_command_direction"]))
    print(json.dumps({
        "state": "ARCHIVED_FORKS_QUALIFIED", "task": TASK, "forks": rows,
        "executed_direction_cosine": cosine, "native_steps": 0, "optimizer_steps": 0,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
