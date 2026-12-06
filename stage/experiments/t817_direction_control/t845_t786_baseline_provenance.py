"""Check the four preselected historical before/after cases without replay."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

import supervise_model_validation as supervisor
from three_arm_backup import RECEIPT_STATE, sync


ROOT = supervisor.ROOT
DOC = ROOT / "stage/docs/day_20261206/t845_t786_baseline_provenance"
RUN = ROOT / "stage/runs/t817_direction_control/t845_t786_baseline_provenance"
T786 = ROOT / "stage/docs/day_20261130/t786"
NATIVE = ROOT / "stage/runs/t786_ppo_retention_baseline"
ARCHIVE = T786 / "science_backup/evidence_sync"
BEFORE_PROTOCOL = ROOT / "stage/runs/t665_remaining_verification/protocol.json"
CASES = ROOT / "stage/runs/t502_fullfield_probe/probe/cases.jsonl"
OLD_ARCHIVE = ROOT / "stage/docs/long_distance_20261101"
TRAIN = ("t502_field_sector0_offset1", "t502_field_sector7_offset2")
OLD = ("dev_task6_21", "hold_task6_06")
NEW = ("t502_field_sector2_offset1", "t502_field_sector5_offset1")
SLOTS = (16, 17, 20, 21)
GOAL = [0, 1, 0]


def digest(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def read_case_rows():
    rows = {}
    with CASES.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("role") == "FROZEN_FULLFIELD24" and row.get("job_id") in NEW:
                assert row["job_id"] not in rows
                rows[row["job_id"]] = row
    assert set(rows) == set(NEW)
    return rows


def new_before(name, case, raw_case, initial):
    path = Path(case["reference"])
    assert raw_case["complete"] and raw_case["seed"] is None and not raw_case["administrative_censor"]
    assert raw_case["policy_hash"] == initial["policy_hash"] and raw_case["loaded_model_sha256"] == initial["sha256"]
    assert raw_case["request"]["job"] == {k: v for k, v in case["job"].items() if k != "initial_contract"}
    assert Path(raw_case["path"]) == path
    assert sync.file_sha(path) == case["sha256"] == raw_case["sha256"]
    identity = case["job"]["initial_contract"]
    with np.load(path, allow_pickle=False) as a:
        assert not a["ownership"].any() and not a["stochastic"].any() and not a["end_flags"][:-1].any()
        flags = a["end_flags"][-1].tolist()
        assert flags == case["final_flags"] and sum(flags) == 1 and flags != GOAL
        assert bytes(a["scene_sha256"]).hex() == identity["scene_sha256"]
        assert digest(a["states"][0]) == identity["initial120_sha256"]
        assert digest(a["initial_native_integration"]) == identity["integration_sha256"]
        assert a["task_goal_xy"].tolist() == identity["goal_xy"]
        assert int(a["native_counts"].sum()) == raw_case["physics_steps"]
    assert [bool(flags[0]), bool(flags[1]), bool(flags[2])] == [raw_case[k] for k in ("collision", "success", "timeout")]
    return dict(task=name, safe=False, collision=bool(flags[0]), timeout=bool(flags[2]),
                source_mode="local_native_and_locked_original_case", sha256=case["sha256"],
                physics=raw_case["physics_steps"], path=str(path.relative_to(ROOT)))


def old_before(name, case, reference, initial, group):
    assert reference["origin"] == "T501_original_success"
    assert reference["source_policy"] == initial["policy_hash"] and case["final_flags"] == GOAL
    reference_path = Path(case["reference"])
    assert reference_path == Path(reference["source_path"]) and reference["sha256"] == case["sha256"]
    manifest_path = OLD_ARCHIVE / f"source_manifest_T501_joint_{group}.json"
    archived = sync.read(OLD_ARCHIVE / f"release_receipt_T501_joint_{group}.json")
    assert archived["state"] == "FULL_REMOTE_READBACK_AND_EVERY_MEMBER_SHA_VERIFIED"
    assert sync.file_sha(manifest_path) == archived["manifest_sha256"]
    matches = [item for item in sync.read(manifest_path)["files"] if item["sha256"] == case["sha256"]]
    assert len(matches) == 1
    return dict(task=name, safe=True, source_mode="locked_case_and_verified_prior_archive_receipt",
                sha256=case["sha256"], cache_present=reference_path.is_file(), archived_path=matches[0]["path"],
                remote_release=archived["url"], archive_manifest_sha256=archived["manifest_sha256"])


def verified_member(path, inventory):
    item = inventory[str(path.relative_to(ROOT))]
    assert path.stat().st_size == item["bytes"] and sync.file_sha(path) == item["sha256"]
    return item["sha256"]


def after(name, case, slot, ledger, archive, auth):
    path = NATIVE / f"episode_{slot:02d}.npz"
    sha = verified_member(path, archive)
    assert sha == ledger["raw_hashes"][slot]
    identity = case["job"]["initial_contract"]
    with np.load(path, allow_pickle=False) as a:
        assert a["task"].item() == name and int(a["seed"]) == -1
        assert a["policy"].item() == auth["t786_policy_sha256"] and a["scene"].item() == identity["scene_sha256"]
        assert digest(a["states"][0]) == identity["initial120_sha256"] and digest(a["initial"]) == identity["integration_sha256"]
        assert a["goal"].tolist() == identity["goal_xy"]
        assert not a["flags"][:-1].any() and a["flags"][-1].tolist() == GOAL
        assert float(a["max_abs_xy"].max()) <= 7
        physics = int(a["counts"].sum())
    assert ledger["ordered_outcomes"][slot] == dict(safe=True, collision=False, boundary=False, timeout=False, physics=physics)
    return dict(task=name, safe=True, collision=False, boundary=False, timeout=False, physics=physics,
                source_mode="local_native_and_verified_archive_member", sha256=sha, path=str(path.relative_to(ROOT)))


def solve(auth):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    contract_path = T786 / "INPUT_CONTRACT.json"
    c = sync.read(contract_path)
    assert sync.file_sha(contract_path) == sync.read(T786 / "AUTHORIZATION.json")["input_contract_sha256"]
    assert sync.file_sha(BEFORE_PROTOCOL) == c["t665_protocol_sha256"]
    original = sync.read(BEFORE_PROTOCOL)
    initial = original["initial"]
    assert initial["sha256"] == c["model_sha256"] == sync.file_sha(Path(initial["path"]))
    assert {name for name, seed in c["ordered_requests"] if seed is not None} == set(TRAIN)
    assert sum(seed is not None for _, seed in c["ordered_requests"]) == 16
    tasks = c["tasks"]
    assert tuple(tasks[n]["job"]["start_sector"] for n in TRAIN) == (0, 7)
    assert tuple(tasks[n]["job"]["start_sector"] for n in NEW) == (2, 5)
    endpoints = ("fullfield_start_pose", "fullfield_goal_xy")
    separation = min(math.dist(tasks[a]["job"][k][:2], tasks[b]["job"][j][:2])
                     for a in TRAIN for b in NEW for k in endpoints for j in endpoints)
    assert separation > 0 and tasks[NEW[0]]["job"]["initial_contract"] != tasks[NEW[1]]["job"]["initial_contract"]
    receipt = sync.read(T786 / "EVIDENCE_REMOTE_RECEIPT.json")
    index = sync.read(ARCHIVE / "RESTORE_INDEX.json")
    assert receipt["state"] == RECEIPT_STATE and receipt["index"] == sync.read(ARCHIVE / "REMOTE_INDEX_RECEIPT.json")
    assert index["state"] == "ALL_SELECTED_EVIDENCE_REMOTE_READBACK_VERIFIED" and index["release"] == receipt["release"]
    inventory = {row["path"]: row for row in sync.read(ARCHIVE / index["inventory"])["files"]}
    assert len(inventory) == receipt["paths"]
    for name in ("main.json", "audit.json", "after_batch_4.pt"):
        verified_member(NATIVE / name, inventory)
    assert sync.file_sha(NATIVE / "after_batch_4.pt") == auth["t786_checkpoint_sha256"]
    main = sync.read(NATIVE / "main.json")
    results = sync.read(T786 / "RESULTS.json")
    assert results["independent_audit"] and main == results["baseline"] == sync.read(NATIVE / "audit.json")
    assert set(main["gained"]) == set(NEW) and main["lost"] == []
    refs = {v["task_id"]: v for v in sync.read(Path(original["reference_contract"]))["reference_rows"] if v["task_id"] in OLD}
    new_rows = read_case_rows()
    paired = []
    for name, slot in zip(OLD + NEW, SLOTS, strict=True):
        supervisor.check_resources()
        assert time.time() < auth["stop_epoch"] and c["ordered_requests"][slot] == [name, None]
        case = tasks[name]
        assert sync.file_sha(Path(case["job"]["exact_snapshot"])) == case["reset_snapshot_sha256"]
        before = old_before(name, case, refs[name], initial, OLD.index(name) + 2) if name in OLD else new_before(name, case, new_rows[name], initial)
        paired.append(dict(before=before, after=after(name, case, slot, main, inventory, auth),
                           reset_identity=case["job"]["initial_contract"]))
    return dict(state="T786_HISTORICAL_BASELINE_PROVENANCE_COMPLETE", paired=paired, independent_new_witnesses=2,
                old_losses_in_historical_comparison=0, smallest_training_to_new_endpoint_distance_m=separation,
                nominal_training_roots=list(TRAIN), after_policy_sha256=auth["t786_policy_sha256"],
                native_physics_steps=0, optimizer_steps=0, model_calls=0,
                duration_contract=dict(native=0, physics=0, commands=0, archived_cases=4),
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth)
        role = "audit" if args.audit else "main"
        with (RUN / f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
