"""Measure goal approach and boundary crossings on archived Stage rollouts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import supervise_model_validation as supervisor
from three_arm_backup import RECEIPT_STATE, sync


ROOT = supervisor.ROOT
DOC = ROOT / "stage/docs/day_20261206/t832_trace_outcome_audit"
RUN = ROOT / "stage/runs/t817_direction_control/t832_trace_outcome_audit"
RUNS = RUN.parent


def inputs():
    doc = DOC.parent
    baseline_doc = doc / "t828_frozen_new_baseline"
    coverage_doc = doc / "t830_training_coverage_pair"
    donor_doc = doc / "t831_training_donor_qualification"
    recovery_doc = coverage_doc / "captured_training_recovery"
    receipts = (baseline_doc, coverage_doc, recovery_doc, donor_doc)
    for path in receipts:
        assert sync.read(path / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    for path in (baseline_doc, recovery_doc, donor_doc):
        assert sync.read(path / "EXECUTION.json")["audit_pass"]
    baseline = RUNS / "t828_frozen_new_baseline"
    training = RUNS / "t830_training_coverage_pair"
    coverage = RUNS / "t830_training_coverage_recovery"
    donor = RUNS / "t831_training_donor_qualification"
    result = sync.read(coverage / "main_result.json")
    series = (
        ("evaluation", baseline, sync.read(baseline / "main_result.json")["rows"]),
        ("training", training, result["training_rows"]),
        ("evaluation", coverage, result["rows"]),
        ("training", donor, [sync.read(donor / "main_result.json")["row"]]),
    )
    records = []
    for role, folder, rows in series:
        for i, row in enumerate(rows):
            path = folder / f"episode_{i:02d}.npz"
            records.append(dict(role=role, path=str(path.relative_to(ROOT)), row=row))
    assert len(records) == 19
    return records


def measure(spec):
    path = ROOT / spec["path"]
    row = spec["row"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["raw_sha256"]
    with np.load(path, allow_pickle=False) as record:
        counts = record["native_counts"].astype(np.int64)
        edges = np.r_[0, np.cumsum(counts)]
        assert int(edges[-1]) == row["physics"] and len(counts) == row["decisions"]
        positions = np.concatenate((record["poses"][:1, :2], record["next_poses"][:, :2]))
        goal = record["goal"]
        assert len(positions) == len(edges)
        distances = np.linalg.norm(positions - goal, axis=1)
        nearest = int(np.argmin(distances))
        first_violation = np.flatnonzero(record["max_abs_xy"] > 7)
        assert bool(first_violation.size) == row["boundary"]
        first_bin = None
        if first_violation.size:
            i = int(first_violation[0])
            first_bin = [int(edges[i]), int(edges[i+1])]
        return dict(role=spec["role"], source=path.parent.name, task=row["task"], arm=row.get("arm"),
                    seed=row.get("seed"), physics=row["physics"], safe=row["safe"], goal=row["goal"],
                    collision=row["collision"], timeout=row["timeout"], boundary=row["boundary"],
                    initial_goal_distance_m=float(distances[0]), final_sample_distance_m=float(distances[-1]),
                    nearest_decision_distance_m=float(distances[nearest]), nearest_decision_physics_step=int(edges[nearest]),
                    final_minus_nearest_m=float(distances[-1] - distances[nearest]),
                    reported_terminal_distance_m=row["remaining_m"], first_boundary_exceedance_step_interval=first_bin,
                    raw_sha256=row["raw_sha256"])


def solve(auth):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    assert os.sched_getaffinity(0) == {14}
    hits = inputs()
    assert hits == sync.read(DOC / "RECORD_MANIFEST.json")
    rows = []
    for item in hits:
        assert time.time() < auth["stop_epoch"]
        supervisor.check_resources()
        rows.append(measure(item))
    return dict(state="TRACE_OUTCOME_AUDIT_COMPLETE", rows=rows, reset_or_actor_calls=0,
                native_physics_steps=0, optimizer_steps=0,
                duration_contract=dict(native=0, physics=0, commands=0, existing_records=len(rows)),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    for flag in ("inputs", "supervise", "audit"):
        group.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    if args.inputs:
        print(json.dumps(inputs(), indent=2, allow_nan=False))
    else:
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
