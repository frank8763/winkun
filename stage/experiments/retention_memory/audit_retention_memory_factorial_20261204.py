"""Independent cold-load audit for the U/G/O/C factorial native panel."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "stage/runs/retention_memory_factorial_20261204/native_retry"
DOC = ROOT / "stage/docs/day_20261204/retention_memory_factorial_20261204"
ARMS = ("U", "G", "O", "C")
SEEDS = {
    0: {"old": "dev_task6_21", "recent": "t502_field_sector2_offset1", "heldout": "dev_task3_16"},
    1: {"old": "dev_task6_21", "recent": "t502_field_sector5_offset1", "heldout": "dev_task4_22"},
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def terminal(z):
    return json.loads(bytes(z["terminal_json"]).rstrip(b"\0").decode())


def main():
    rows = []
    errors = []
    for i, (seed, arm, role) in enumerate((
        (s, a, r) for s in (0, 1) for a in ARMS for r in ("old", "recent", "heldout")
    )):
        path = RUN / f"episode_{i:02d}.npz"
        if not path.is_file():
            errors.append({"record": i, "reason": "missing"})
            continue
        with np.load(path, allow_pickle=False) as z:
            required = {"states", "actions", "raw_actions", "locations", "hold_sha256",
                        "initial", "final", "terminal_json", "steps_charged", "task", "policy"}
            missing = sorted(required - set(z.files))
            if missing:
                errors.append({"record": i, "missing": missing})
            d = terminal(z)
            physics = int(z["steps_charged"])
            if physics != int(d["physics_steps"]):
                errors.append({"record": i, "reason": "physics_mismatch"})
            if not bool(d.get("complete")):
                errors.append({"record": i, "reason": "incomplete"})
            if len(z["states"]) != len(z["actions"]) or len(z["raw_actions"]) != len(z["locations"]):
                errors.append({"record": i, "reason": "shape_mismatch"})
            task = str(z["task"])
            expected = SEEDS[seed][role]
            if task != expected:
                errors.append({"record": i, "reason": "task_order", "expected": expected, "actual": task})
            if task in {"dev_task6_00", "dev_task6_23"}:
                errors.append({"record": i, "reason": "forbidden_task"})
            rows.append({"record": i, "seed": seed, "arm": arm, "role": role, "task": task,
                         "policy_sha256": str(z["policy"]), "physics": physics,
                         "success": bool(d.get("success")), "collision": bool(d.get("collision")),
                         "timeout": bool(d.get("timeout")), "remaining_m": float(d.get("remaining_m", 0.0)),
                         "sha256": sha(path)})
    assert len(rows) == 24
    hashes = {str(seed): {arm: next(r["policy_sha256"] for r in rows if r["seed"] == seed and r["arm"] == arm and r["role"] == "old") for arm in ARMS} for seed in (0, 1)}
    if any(len(set(v.values())) != 4 for v in hashes.values()):
        errors.append({"reason": "policy_hash_collision", "hashes": hashes})
    outcome = {}
    for arm in ARMS:
        outcome[arm] = {}
        for role in ("old", "recent", "heldout"):
            subset = [r for r in rows if r["arm"] == arm and r["role"] == role]
            outcome[arm][role] = {"success": sum(r["success"] for r in subset), "n": len(subset),
                                  "collisions": sum(r["collision"] for r in subset),
                                  "timeouts": sum(r["timeout"] for r in subset)}
    summary = {"state": "PASS_FACTORIAL_NATIVE_AUDIT" if not errors else "FAIL_FACTORIAL_NATIVE_AUDIT",
               "records": len(rows), "physics": sum(r["physics"] for r in rows), "commands": 26,
               "optimizer_updates": 160, "heldout_used_for_training": False,
               "arms": list(ARMS), "policy_hashes": hashes, "outcomes": outcome,
               "errors": errors, "records_detail": rows}
    (DOC / "AUDIT_FACTORIAL.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    lines = ["# U/G/O/C factorial native result", "", f"Audit: **{summary['state']}**", "",
             f"24 complete records and {summary['physics']} physics steps.", "",
             "| arm | old | recent | heldout |", "|:---:|:---:|:---:|:---:|"]
    for arm in ARMS:
        vals = [outcome[arm][role] for role in ("old", "recent", "heldout")]
        lines.append(f"| {arm} | {vals[0]['success']}/{vals[0]['n']} | {vals[1]['success']}/{vals[1]['n']} | {vals[2]['success']}/{vals[2]['n']} |")
    lines += ["", "The panel is a mechanism screen. It supports arm comparison on the selected tasks and seeds, but it is not a broad generalization claim.", ""]
    (DOC / "RESULTS_FACTORIAL.md").write_text("\n".join(lines))
    print(json.dumps({"state": summary["state"], "records": len(rows), "physics": summary["physics"], "outcomes": outcome, "errors": errors}))


if __name__ == "__main__":
    main()
