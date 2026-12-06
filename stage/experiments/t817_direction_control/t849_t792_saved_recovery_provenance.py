"""Audit the saved T792 recovery evidence without replaying its update or physics."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import supervise_model_validation as supervisor
import t845_t786_baseline_provenance as baseline
from three_arm_backup import RECEIPT_STATE, sync


ROOT = supervisor.ROOT
DOC = ROOT / "stage/docs/day_20261206/t849_t792_saved_recovery_provenance"
RUN = ROOT / "stage/runs/t817_direction_control/t849_t792_saved_recovery_provenance"
FIXED = ROOT / "stage/docs/day_20261201/t792/fixed_batch_gate"
RAW = ROOT / "stage/runs/t792_fixed_batch_gate"
TASKS = baseline.OLD + baseline.NEW
PANELS = (("W", (4, 5, 7, 8)), ("D", (9, 10, 11, 12)))
LABELS = (("3", ROOT / "stage/runs/t792_seed3_single_hold_repaired/branch_0.npz", 20),
          ("1", ROOT / "stage/runs/t792_seed1_control_label/branch_0.npz", 22))
NOMINAL = ROOT / "stage/runs/t666_failure_full_history/episodes/0000_dev_task6_20_reference.npz"


def checksum(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def records_index():
    receipt = sync.read(FIXED / "EVIDENCE_REMOTE_RECEIPT.json")
    scope = FIXED / "evidence_sync"
    index = sync.read(scope / "RESTORE_INDEX.json")
    assert receipt["state"] == RECEIPT_STATE and receipt["release"] == index["release"]
    assert receipt["index"] == sync.read(scope / "REMOTE_INDEX_RECEIPT.json")
    assert index["state"] == "ALL_SELECTED_EVIDENCE_REMOTE_READBACK_VERIFIED"
    members = {item["path"]: item for item in sync.read(scope / index["inventory"])["files"]}
    assert len(members) == receipt["paths"] == 20
    assert index["aliases"][str((RAW / "episode_06.npz").relative_to(ROOT))] == str((RAW / "episode_04.npz").relative_to(ROOT))
    return members, receipt["release"]


def training_record(row, index, members, training_policy):
    path = RAW / row["record"]
    assert path == RAW / f"episode_{index:02d}.npz"
    assert baseline.verified_member(path, members) == row["raw_sha256"]
    assert row["stage"] == "shared" and row["task"] == baseline.TRAIN[index // 2]
    assert row["seed"] == 2026120101 + index
    with np.load(path, allow_pickle=False) as a:
        assert a["task"].item() == row["task"] and a["policy"].item() == training_policy
        assert a["stochastic"].all() and not a["ownership"].any()
        assert int(a["native_counts"].sum()) == row["physics"]
    return dict(task=row["task"], seed=row["seed"], sha256=row["raw_sha256"], physics=row["physics"])


def outcome(row, slot, task, members, identity, job):
    path = RAW / row["record"]
    assert row["task"] == task and row["seed"] is None and path == RAW / f"episode_{slot:02d}.npz"
    assert baseline.verified_member(path, members) == row["raw_sha256"]
    with np.load(path, allow_pickle=False) as a:
        assert a["task"].item() == task and not a["stochastic"].any() and not a["ownership"].any()
        assert not a["end_flags"][:-1].any()
        collision, goal, timeout = map(bool, a["end_flags"][-1])
        assert sum((collision, goal, timeout)) == 1
        boundary = bool(np.max(a["max_abs_xy"]) > 7)
        physics = int(a["native_counts"].sum())
        assert int(a["step_cap"]) == job["case"]["step_cap"]
        assert a["scene"].item() == identity["scene_sha256"] and a["goal"].tolist() == identity["goal_xy"]
        assert checksum(a["states"][0]) == identity["initial120_sha256"]
        assert checksum(a["initial"]) == identity["integration_sha256"]
        policy = a["policy"].item()
    verdict = dict(safe=goal and not boundary, collision=collision, boundary=boundary, timeout=timeout, physics=physics)
    assert all(row[key] == value for key, value in verdict.items())
    return dict(task=task, goal=goal, policy_sha256=policy, sha256=row["raw_sha256"], **verdict)


def solve(auth):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    assert sync.read(baseline.DOC / "EXECUTION.json")["audit_pass"]
    assert sync.read(baseline.DOC / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    old = sync.read(baseline.RUN / "main_result.json")
    before = {pair["after"]["task"]: pair for pair in old["paired"]}
    assert tuple(before) == TASKS and all(pair["after"]["safe"] for pair in before.values())
    original = sync.read(FIXED / "RESULTS.json")
    supplemental = sync.read(FIXED / "INDEPENDENT_RECORD_CHECK.json")
    assert not original["independent_audit"] and not supplemental["optimizer_trace_bitwise"]
    assert supplemental["state"] == "INDEPENDENT_FULL_RECORD_AND_SAVED_MODEL_CHECK_PASS" and supplemental["records"] == 13
    assert sync.read(FIXED / "ACTUAL_AUDIT_EXIT.json")["Result"] == "exit-code"
    assert not sync.read(FIXED / "AUDIT_TRACE_DIFFERENCE.json")["full_exact"]
    result = original["result"]
    assert result == sync.read(RAW / "main.json") and not result["heldout_used"]
    members, release = records_index()
    baseline.verified_member(RAW / "main.json", members)
    baseline.verified_member(RAW / "UPDATE_TRACE.json", members)
    for letter, filename in (("w", "after_W_prime.pt"), ("d", "D_prime.pt")):
        assert baseline.verified_member(RAW / filename, members) == result[f"{letter}_checkpoint"]["file_sha256"]
    identity = sync.read(FIXED / "OFFLINE_PREFLIGHT.json")["verification"]
    training_policy = identity["initial_policy_sha256"]
    assert training_policy == old["after_policy_sha256"] == auth["t786_policy_sha256"]
    assert identity["initial_checkpoint_sha256"] == sync.file_sha(baseline.NATIVE / "after_batch_4.pt")
    labels = []
    for seed, path, index in LABELS:
        assert sync.file_sha(path) == identity["replay_label_hashes"][seed]
        with np.load(path, allow_pickle=False) as a:
            assert a["task"].item() == "dev_task6_20" and int(a["intervention_index"]) == index
        labels.append(dict(task="dev_task6_20", seed=int(seed), archived_command_intervention_index=index,
                           sha256=identity["replay_label_hashes"][seed]))
    assert sync.file_sha(NOMINAL) == auth["legacy_nominal_sha256"]
    jobs = sync.read(FIXED / "INPUT_CONTRACT.json")["tasks"]
    assert set(jobs) == set(TASKS + baseline.TRAIN)
    rows = result["rows"]
    training = [training_record(row, i, members, training_policy) for i, row in enumerate(rows[:4])]
    table = {}
    for arm, slots in PANELS:
        table[arm] = []
        for task, slot in zip(TASKS, slots, strict=True):
            assert time.time() < auth["stop_epoch"]
            supervisor.check_resources()
            job = jobs[task]["job"]
            reset = before[task]["reset_identity"]
            assert job["initial_contract"] == reset
            table[arm].append(outcome(rows[slot], slot, task, members, reset, job))
    repeated = outcome(rows[6], 6, TASKS[0], members, before[TASKS[0]]["reset_identity"], jobs[TASKS[0]]["job"])
    assert repeated == table["W"][0] and result["w_first_loss_exact"]
    proof = supplemental["d_reconstruction"]
    d_policy = result["d_rule"]["policy_sha256"]
    assert proof["rule_equal"] and proof["d_rebuilt_policy_sha256"] == proof["d_saved_policy_sha256"] == d_policy
    assert {v["policy_sha256"] for v in table["D"]} == {d_policy}
    w_policies = {v["policy_sha256"] for v in table["W"]}
    assert len(w_policies) == 1 and d_policy not in w_policies
    assert table["W"][0]["collision"] and all(row["safe"] for row in table["W"][1:] + table["D"])
    return dict(state="SAVED_W_D_JOINT_OUTCOME_PROVENANCE_COMPLETE", baseline_task_order=list(TASKS),
                shared_training=training, legacy_training_labels=labels, panels=table, w_repeated_failure=repeated,
                original_actor_optimizer_audit_bitwise=False, saved_model_and_record_supplement_pass=True,
                saved_development_joint_recovery=True, response_weighting_comparison_measured=False,
                source_release=release, native_physics_steps=0, optimizer_steps=0, model_calls=0,
                duration_contract=dict(native=0, physics=0, commands=0, archived_cases=13),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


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
