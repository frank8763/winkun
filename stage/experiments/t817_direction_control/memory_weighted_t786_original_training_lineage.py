"""Audit the two original T786 rollout roots using verified metadata only."""

import argparse
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from memory_weighted_hold_guard import make_guard
from memory_weighted_north_suffix_path_alignment_resource_recovery import supervise_role
from three_arm_backup import RECEIPT_STATE, ROOT, sync
import supervise_model_validation as supervisor


DOC = ROOT / "stage/docs/day_20261206/memory_weighted_fork/t786_original_training_lineage"
RUN = ROOT / "stage/runs/t817_direction_control/memory_weighted_fork" / DOC.name
TASKS = ("t502_field_sector0_offset1", "t502_field_sector7_offset2")
IDENTITY = ("source_reset_id", "fullfield_start_pose", "fullfield_goal_xy")


def verified_index(index_path, receipt_path):
    receipt = sync.read(receipt_path)
    assert receipt["state"] == RECEIPT_STATE
    assert receipt["restore_index"]["sha256"] == sync.file_sha(index_path)
    return {row["path"]: row["sha256"] for row in sync.read(index_path)["members"]}


def original_archive(paths, contract, role):
    assert sync.read(paths["original_auth"])["input_contract_sha256"] == sync.file_sha(paths["original_contract"])
    receipt = sync.read(paths["original_receipt"])
    index = sync.read(paths["original_index"])
    assert receipt["state"] == RECEIPT_STATE
    assert receipt["index"] == sync.read(paths["original_index_receipt"])
    assert index["release"] == receipt["release"]
    assert index["state"] == "ALL_SELECTED_EVIDENCE_REMOTE_READBACK_VERIFIED"
    inventory = {row["path"]: row["sha256"] for row in sync.read(paths["original_inventory"])["files"]}
    record_path = paths["original_" + role]
    assert inventory[str(record_path.relative_to(ROOT))] == sync.file_sha(record_path)
    summary = sync.read(record_path)
    original_results = sync.read(paths["original_results"])
    assert original_results["independent_audit"] and summary == original_results["baseline"]
    rows = []
    for slot, request in enumerate(contract["ordered_requests"]):
        name, seed = request
        if seed is None:
            continue
        assert slot < 16 and name in TASKS
        raw_sha = inventory[str((record_path.parent / f"episode_{slot:02d}.npz").relative_to(ROOT))]
        assert raw_sha == summary["raw_hashes"][slot]
        rows.append(dict(slot=slot, task=name, seed=seed, sha256=raw_sha, **summary["ordered_outcomes"][slot]))
    assert len(rows) == 16 and len({row["seed"] for row in rows}) == 16
    return rows, summary["batch_state_hashes"]


def historical_arm(paths, source, role):
    members = verified_index(paths[source + "_index"], paths[source + "_receipt"])
    summary_path = paths[source + "_" + role]
    contract_path = paths[source + "_contract"]
    for path in (summary_path, contract_path):
        assert sync.file_sha(path) == members[str(path.relative_to(ROOT))]
    summary = sync.read(summary_path)
    assert summary["missing"] == 0 and set(row["task"] for row in summary["rows"]) == set(TASKS)
    rows = summary["rows"]
    if role == "main":
        by_task = {row["task"]: row for row in rows}
    else:
        by_task = {task: next(row for row in rows if row["task"] == task) for task in TASKS}
    return summary["scene_sha256"], summary["policy_sha256"], sync.read(contract_path)["tasks"], by_task


def solve(auth, role, isolated):
    started = time.monotonic()
    guard = make_guard(min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]) - 5, audit=True)
    paths = {key: ROOT / value for key, value in auth["files"].items()}
    contract = sync.read(paths["original_contract"])
    rows, batch_hashes = original_archive(paths, contract, role)
    assert len(batch_hashes) == len(set(batch_hashes)) == 4
    final = sync.read(paths["frozen_identity"])["t786_policy_sha256"]
    early = {task: [] for task in TASKS}
    with paths["t502_cases"].open() as stream:
        for line in stream:
            case = json.loads(line)
            if case.get("role") == "FROZEN_FULLFIELD24" and case.get("job_id") in early:
                early[case["job_id"]].append(case)
    report = sync.read(paths["t502_final_report"])
    assert "probe" in report["completed"] and report["all_scientific_processes_stopped"]
    output = []
    for mode in ("wide_nominal", "narrow_nominal", "wide_sampled"):
        guard()
        scene, policy, tasks, results = historical_arm(paths, mode, role)
        assert policy == final
        for task in TASKS:
            original = contract["tasks"][task]
            job = original["job"]
            job_base = {k: v for k, v in job.items() if k != "initial_contract"}
            historical, = early[task]
            assert historical["request"]["job"] == job_base
            assert historical["sha256"] == original["sha256"] and historical["loaded_model_sha256"] == contract["model_sha256"]
            assert historical["seed"] is None and historical["complete"] and not historical["administrative_censor"]
            assert [int(historical[k]) for k in ("collision", "success", "timeout")] == original["final_flags"]
            assert historical["physics_steps"] <= job["case"]["step_cap"]
            later = tasks[task]["job"]
            assert all(later[k] == job[k] for k in IDENTITY) and later["case"]["step_cap"] == job["case"]["step_cap"]
            assert later["initial_contract"]["scene_sha256"] == scene
            assert later["initial_contract"]["integration_sha256"] == job["initial_contract"]["integration_sha256"]
            assert later["initial_contract"]["goal_xy"] == job["initial_contract"]["goal_xy"]
            assert (scene == job["initial_contract"]["scene_sha256"]) == (mode == "narrow_nominal")
            result = results[task]
            assert (result.get("seed") is not None) == (mode == "wide_sampled")
            output.append(dict(mode=mode, task=task, scene_sha256=scene, seed=result.get("seed"),
                               arrival=result["safe"], collision=result["collision"], timeout=result["timeout"],
                               boundary=result["boundary"], missing=False, physics=result["physics"]))
    audit_by_slot = {row["slot"]: row for row in rows}
    for batch, digest in enumerate((contract["model_sha256"], *batch_hashes[:3])):
        group = rows[batch * 4:batch * 4 + 4] if role == "main" else [audit_by_slot[slot] for slot in range(batch * 4, batch * 4 + 4)]
        assert [row["task"] for row in group] == [TASKS[0]] * 2 + [TASKS[1]] * 2
        for row in group:
            row.update(before_update=batch, prior_state_sha256=digest,
                       prior_state_type="initial_model_file" if batch == 0 else "learner_state")
    roots = [dict(task=task, **{k: contract["tasks"][task]["job"][k] for k in IDENTITY},
                  earliest_role=early[task][0]["role"], t501_timeout=early[task][0]["timeout"],
                  t501_arrival=early[task][0]["success"], t501_physics=early[task][0]["physics_steps"],
                  t501_raw_sha256=early[task][0]["sha256"]) for task in TASKS]
    guard()
    return dict(state="T786_ORIGINAL_TRAINING_LINEAGE_AUDITED", roots=roots, sampled_training=rows,
                frozen_policy_sha256=final, final_learner_state_sha256=batch_hashes[-1],
                frozen_records=output, eligible_training_roots=0, eligible_missing_arms=0,
                acceptance=0, native=0, native_physics_steps=0, optimizer_steps=0, model_calls=0,
                sampling_calls=0, elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC / "AUTHORIZATION.json")
    supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        with patch.object(supervisor, "run_once", supervise_role):
            supervisor.main()
    else:
        role = "audit" if args.audit else "main"
        p = sync.read(RUN / "PROGRESS.json")
        gate = p["role_isolation"][role]
        assert p["supervisor_pid"] == os.getppid() and os.sched_getaffinity(0) == {14}
        assert gate["sampled_seconds"] >= 30 and auth["start_epoch"] <= gate["end_epoch"] < auth["stop_epoch"]
        isolated = gate["sampled_seconds"]
        if any(supervisor.overlapping_pids().values()):
            isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
        sync.save(RUN / f"{role}_result.json", solve(auth, role, isolated))
