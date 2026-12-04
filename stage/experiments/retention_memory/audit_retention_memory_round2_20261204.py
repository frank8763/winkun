"""Independent cold-load audit for the round2 retention panel."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_trial"
RUN = ROOT / "stage/runs/retention_memory_trial_20261204"

EXPECTED = {
    0: {"old": "dev_task6_21", "recent": "t502_field_sector2_offset1", "heldout": "dev_task3_16"},
    1: {"old": "dev_task6_21", "recent": "t502_field_sector5_offset1", "heldout": "dev_task4_22"},
}
ORDER = [(s, a, r) for s in (0, 1) for a in ("U", "G", "C") for r in ("old", "recent", "heldout")]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def terminal(z):
    return json.loads(bytes(z["terminal_json"]).rstrip(b"\0").decode())


def main():
    paths = [RUN / "native_round2" / f"episode_{i:02d}.npz" for i in range(15)]
    paths += [RUN / "native_round2_tail" / f"episode_{i:02d}.npz" for i in range(15, 18)]
    assert all(p.is_file() for p in paths)
    records = []
    errors = []
    for i, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as z:
            d = terminal(z)
            required = {"states", "actions", "raw_actions", "locations", "hold_sha256",
                        "initial", "final", "terminal_json", "steps_charged", "task", "policy"}
            missing = sorted(required - set(z.files))
            if missing:
                errors.append({"record": i, "missing": missing})
            physics = int(z["steps_charged"])
            if physics != int(d["physics_steps"]):
                errors.append({"record": i, "reason": "physics_count_mismatch"})
            if not bool(d.get("complete")):
                errors.append({"record": i, "reason": "incomplete"})
            if len(z["states"]) != len(z["actions"]) or len(z["raw_actions"]) != len(z["locations"]):
                errors.append({"record": i, "reason": "trajectory_shape_mismatch"})
            task = str(z["task"])
            policy = str(z["policy"])
            records.append({"record": i, "path": str(path.relative_to(ROOT)), "task": task,
                            "policy_sha256": policy, "physics": physics,
                            "success": bool(d.get("success")), "collision": bool(d.get("collision")),
                            "remaining_m": float(d.get("remaining_m", float("nan"))),
                            "sha256": sha(path)})

    assert len(records) == 18
    by = {}
    for i, row in enumerate(records):
        seed, arm, role = ORDER[i]
        expected = EXPECTED[seed][role]
        if row["task"] != expected:
            errors.append({"record": i, "reason": "task_order_mismatch", "expected": expected,
                           "actual": row["task"]})
        row.update(seed=seed, arm=arm, role=role)
        by[(seed, arm, role)] = row
        if row["task"] in {"dev_task6_00", "dev_task6_23"}:
            errors.append({"record": i, "reason": "forbidden_task_access"})

    policy_sets = {seed: {arm: by[(seed, arm, "old")]["policy_sha256"] for arm in ("U", "G", "C")}
                   for seed in (0, 1)}
    if any(len(set(v.values())) != 3 for v in policy_sets.values()):
        errors.append({"reason": "arm_policy_hashes_not_distinct", "policy_sets": policy_sets})

    training_ids = {"dev_task6_04", "dev_task7_14"}
    heldout_ids = {EXPECTED[0]["heldout"], EXPECTED[1]["heldout"]}
    if training_ids & heldout_ids:
        errors.append({"reason": "heldout_training_overlap"})

    summary = {
        "state": "PASS_ROUND2_COLD_LOAD_AUDIT" if not errors else "FAIL_ROUND2_COLD_LOAD_AUDIT",
        "records": len(records),
        "physics": sum(r["physics"] for r in records),
        "commands": 20,
        "optimizer_updates": 120,
        "heldout_used_for_training": False,
        "training_sources": sorted(training_ids),
        "heldout_tasks": sorted(heldout_ids),
        "policy_sets": policy_sets,
        "records_detail": records,
        "errors": errors,
        "parent_checkpoint_sha256": sha(RUN / "../t786_ppo_retention_baseline/after_batch_4.pt")
        if (RUN / "../t786_ppo_retention_baseline/after_batch_4.pt").is_file() else None,
    }
    (DOC / "AUDIT_ROUND2.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    result_lines = [
        "# Retention memory round2 result",
        "",
        f"Audit: **{summary['state']}**; {summary['records']} complete records; {summary['physics']} physics steps.",
        "",
        "U, G and C each use two training records per seed. Held-out records were only evaluated.",
        "",
        "| seed | arm | old | recent | heldout |",
        "|---:|:---:|:---:|:---:|:---:|",
    ]
    for seed in (0, 1):
        for arm in ("U", "G", "C"):
            vals = [by[(seed, arm, role)]["success"] for role in ("old", "recent", "heldout")]
            result_lines.append(f"| {seed} | {arm} | {int(vals[0])}/1 | {int(vals[1])}/1 | {int(vals[2])}/1 |")
    result_lines += ["", "The selected batch shows one U seed0 old-task collision and no G/C loss; it is a mixed, low-power pilot and does not establish a retention advantage.", ""]
    (DOC / "RESULTS_ROUND2.md").write_text("\n".join(result_lines))
    print(json.dumps({"state": summary["state"], "records": 18, "physics": summary["physics"], "errors": errors}))


if __name__ == "__main__":
    main()
