"""Finalize T764 after all owned science and audit processes have exited."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
WEEK = ROOT / "stage/docs/weekend_20261127_29"
DOC = WEEK / "t764"
RUN = ROOT / "stage/runs/t764_correlated_ppo"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def safe(row):
    return bool(row["success"] and not row["collision"] and not row["boundary"])


def outcome(row):
    if safe(row):
        return "safe_goal"
    if row["collision"]:
        return "collision"
    if row["boundary"]:
        return "boundary"
    if row["timeout"]:
        return "timeout"
    return "other"


def main():
    units = sorted(set(read(WEEK / "REGISTERED_UNITS.json")["units"]) |
                   set(read(WEEK / "extension_until_monday/REGISTERED_UNITS.json")["units"]))
    text = subprocess.check_output(
        ["systemctl", "--user", "show", *units, "-pId", "-pMainPID",
         "-pActiveState", "-pControlGroup"], text=True
    )
    states = []
    for block in text.strip().split("\n\n"):
        states.append(dict(line.split("=", 1) for line in block.splitlines()))
    active = [x for x in states if x["MainPID"] != "0" or
              x["ActiveState"] not in ("inactive", "failed")]
    assert not active, active

    summary = read(RUN / "summary.json")
    sealed = read(RUN / "SEALED.json")
    audit = read(DOC / "AUDIT.json")
    ledger = read(RUN / "execution_ledger.json")
    assert summary["state"] == "COMPLETE"
    assert summary["worker_exited"]
    assert sealed["state"] == "COMPLETE" and sealed["helper_stopped"]
    assert audit["state"] == "PASS"
    assert audit["records"] == 25
    assert audit["formal_Actor_each"] == audit["formal_Value_each"] == 32
    assert audit["all_three_roles_optimizer_gradient_state_exact"]
    assert [x["mode"] for x in ledger["children"]] == ["learn", "audit"]
    assert all(x["returncode"] == 0 for x in ledger["children"])

    manifest = read(ROOT / "stage/experiments/t764_correlated_ppo/inputs.json")
    assert len(manifest) == 24691
    for path, expected, size, mtime_ns in manifest:
        candidate = Path(path)
        stat = candidate.stat()
        assert (stat.st_size, stat.st_mtime_ns) == (size, mtime_ns)
        assert sha(candidate) == expected

    rows = read(RUN / "rows.json")
    rounds = read(RUN / "rounds.json")
    assert len(rows) == 25 and len(rounds) == 8
    assert summary["completed_rounds"] == 8
    assert summary["completed_records"] == 25
    assert summary["Actor_each"] == summary["Value_each"] == 32
    assert sum(row["physics"] for row in rows) == summary["physics"]
    assert all(row["complete"] and row["actual_unforced"] and
               not row["administrative_censor"] for row in rows)
    assert all(sha(row["path"]) == row["sha256"] and
               sha(row["model_ref"]["path"]) == row["model_ref"]["sha256"]
               for row in rows)

    paired = read(DOC / "PAIRED_RESULTS.json")
    protocol = read(ROOT / "stage/experiments/t764_correlated_ppo/protocol.json")
    candidate = [rows[index] for index in paired["candidate_rows"]]
    old_rows = read(ROOT / "stage/runs/t763_native_ppo_acquisition/rows.json")
    old = [old_rows[index]
           for index in read(WEEK / "t763/POST_FINALIZER_CHECK.json")
           ["paired"]["candidate_rows"]]
    assert len(old) == len(candidate) == 8
    assert [row["job_id"] for row in candidate] == [
        job["id"] for job in protocol["test_jobs"]
    ]
    # sector_offset is a geometry-template constant. The complete start pose
    # identifies the eight locked ±.11 m panel starts.
    start_keys = {
        (row["task"]["start_sector"],
         tuple(round(float(value), 12)
               for value in row["task"]["fullfield_start_pose"]))
        for row in candidate
    }
    assert len(start_keys) == 8
    for before, after in zip(old, candidate):
        for key in ("fullfield_start_pose", "fullfield_goal_xy",
                    "start_sector", "layout_id", "wide_course",
                    "circle_shift_x_m", "case"):
            assert before["task"][key] == after["task"][key]
    assert rows[-1]["exact_of"] == paired["candidate_rows"][0]
    assert rows[-1]["full_payload_digest"] == candidate[0]["full_payload_digest"]

    gained = [after["job_id"] for before, after in zip(old, candidate)
              if not safe(before) and safe(after)]
    lost = [before["job_id"] for before, after in zip(old, candidate)
            if safe(before) and not safe(after)]
    old_safe = sum(map(safe, old))
    new_safe = sum(map(safe, candidate))
    old_collisions = sum(row["collision"] for row in old)
    new_collisions = sum(row["collision"] for row in candidate)
    gate = new_safe >= 3 and new_collisions <= 4 and not lost
    receipt = {
        "state": "VERIFIED_COMPLETE_REGISTERED_SCIENCE_EXITED",
        "epoch": time.time(),
        "units_checked": len(units),
        "source_commit": read(DOC / "ACTUAL_LAUNCH.json")["source_commit"],
        "input_count": len(manifest),
        "input_SHA256_mismatches": 0,
        "input_stat_mismatches": 0,
        "actual": summary,
        "audit": audit,
        "cost": ledger,
        "paired_panel_size": 8,
        "T763_safe": old_safe,
        "T764_safe": new_safe,
        "T763_collisions": old_collisions,
        "T764_collisions": new_collisions,
        "safe_success_delta": new_safe - old_safe,
        "collisions_avoided_delta": old_collisions - new_collisions,
        "development_progress_gate": gate,
        "T763_success_retained": not lost,
        "gained_cases": gained,
        "lost_cases": lost,
        "outcomes_T763": [outcome(row) for row in old],
        "outcomes_T764": [outcome(row) for row in candidate],
        "candidate_rows": paired["candidate_rows"],
        "test_start_keys": [list(key) for key in sorted(start_keys)],
        "originals_deleted": 0,
        "postcheck_new_native": 0,
        "postcheck_new_optimizer": 0,
    }
    target = DOC / "POST_FINALIZER_CHECK.json"
    assert not target.exists()
    target.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
