"""Compare saved poses on the common new-task reset without simulator calls."""

import hashlib
import json

import numpy as np

from g_seed0_pressure import check_resources
from new_skill_pair_panel import NEW, QUAL_RUN, RUN
from new_skill_shared_batch import RUN as SHARED_RUN


def load(path, row):
    assert row["task"] == NEW
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["raw_sha256"]
    keys = ("initial", "goal", "scene", "poses", "next_poses", "counts", "actions")
    with np.load(path, allow_pickle=False) as record:
        assert record["task"].item() == NEW
        return {key: record[key].copy() for key in keys}


def summarize(record):
    xy = np.vstack((record["poses"][0, :2], record["next_poses"][:, :2]))
    steps = np.concatenate(([0], np.cumsum(record["counts"], dtype=np.int64)))
    distances = np.linalg.norm(xy - record["goal"], axis=1)
    best = int(np.argmin(distances))
    near_end = steps >= max(0, steps[-1]-2500)
    return dict(
        physics=int(steps[-1]),
        nearest_decision_sample_m=float(distances[best]),
        nearest_sample_physics=int(steps[best]),
        final_distance_from_saved_pose_m=float(distances[-1]),
        last_2500_steps_xy_displacement_m=float(np.linalg.norm(xy[-1] - xy[near_end][0])),
        landmarks={str(step): dict(xy=xy[i].tolist(), distance_m=float(distances[i]))
                   for step in (10000, 18000, 20000, 25000, 30000) if step <= steps[-1]
                   for i in [int(np.searchsorted(steps, step, side="right")-1)]})


def main():
    check_resources()
    read = lambda path: json.loads(path.read_text())
    panel = read(RUN / "main_result.json")
    assert panel["state"] == "TWO_ARM_PAIRED_DEVELOPMENT_COMPLETE"
    assert read(RUN / "PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    parent = read(QUAL_RUN / "main_result.json")["rows"][0]
    selected = [("parent", QUAL_RUN / "episode_00.npz", parent)]
    selected.extend((row["arm"], RUN / f"episode_{i:02d}.npz", row)
                    for i, row in enumerate(panel["rows"]) if row["task"] == NEW)
    selected.extend((str(row["seed"]), SHARED_RUN / f"episode_{i:02d}.npz", row)
                    for i, row in enumerate(read(SHARED_RUN / "main_result.json")["rows"]))
    original = load(selected[0][1], selected[0][2])
    results = {}
    for name, path, row in selected:
        record = load(path, row)
        assert all(record[field].tobytes() == original[field].tobytes() for field in ("initial", "scene", "goal"))
        summary = summarize(record)
        assert summary["physics"] == row["physics"]
        results[name] = dict(safe=row["safe"], source_sha256=row["raw_sha256"], **summary)
    check_resources()
    print(json.dumps(dict(state="SAVED_DECISION_POSE_COMPARISON", task=NEW, rows=results,
                          model_loads=0, optimizer_steps=0, native_physics_steps=0),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
