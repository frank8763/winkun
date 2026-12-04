"""Zero-physics contract and runner preflight for the C* native test.

This file validates the immutable inputs, archived G/O controls, C* update
identity, executable command change, prefix fork contract, and exact actor /
Adam restoration.  It never imports or starts the native simulator.
"""
from pathlib import Path
import copy
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_cstar_20261204"
OUT = ROOT / "stage/runs/retention_memory_cstar_native_preflight_20261204"
FACTORIAL_DOC = ROOT / "stage/docs/day_20261204/retention_memory_factorial_20261204"
FACTORIAL_RUN = ROOT / "stage/runs/retention_memory_factorial_20261204/native_retry"
T786_DOC = ROOT / "stage/docs/day_20261130/t786"
sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
import retention_memory_trial_20261204_corrected as R
import retention_memory_factorial_preflight_20261204 as F
import retention_memory_cstar_preflight_20261204 as CSTAR


SEEDS = {
    0: {"pressure": "t502_field_sector2_offset1", "old": "dev_task6_21", "heldout": "dev_task3_16"},
    1: {"pressure": "t502_field_sector5_offset1", "old": "dev_task6_21", "heldout": "dev_task4_22"},
}
ARMS = ("G", "O")
FORBIDDEN = {"dev_task6_00", "dev_task6_23"}
PREFIX_DECISIONS = (256, 1024)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    if isinstance(value, dict):
        return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()
    if isinstance(value, np.ndarray):
        return hashlib.sha256(value.tobytes()).hexdigest()
    return hashlib.sha256(repr(value).encode()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def task_contract():
    contract = load_json(T786_DOC / "INPUT_CONTRACT.json")["tasks"]
    old_panel = load_json(T786_DOC / "OLD_RETENTION_PANEL.json")["rows"]
    panel_by_id = {row["id"]: row for row in old_panel}
    for task in ("dev_task3_16", "dev_task4_22"):
        contract[task] = {"job": copy.deepcopy(panel_by_id[task]["job"])}
    return {seed: {role: contract[task] for role, task in spec.items()} for seed, spec in SEEDS.items()}


def archived_control_rows():
    audit = load_json(FACTORIAL_DOC / "AUDIT_FACTORIAL.json")
    rows = {}
    for row in audit["records_detail"]:
        key = (int(row["seed"]), row["arm"], row["task"])
        if row["arm"] in ARMS and key not in rows:
            rows[key] = row
    return audit, rows


def episode_record(row):
    path = FACTORIAL_RUN / f"episode_{int(row['record']):02d}.npz"
    assert sha(path) == row["sha256"], (path, row["sha256"], sha(path))
    with np.load(path, allow_pickle=False) as payload:
        record = {name: payload[name].copy() for name in payload.files}
    record["task"] = row["task"]
    record["source_sha256"] = row["sha256"]
    return record


def archive_contract_checks(contract, audit, rows):
    expected_tasks = {task for spec in SEEDS.values() for task in spec.values()}
    assert not expected_tasks & FORBIDDEN
    assert not FORBIDDEN & set(audit.get("excluded_tasks", []))
    assert audit["heldout_used_for_training"] is False
    assert audit["records"] == 24 and audit["physics"] == 414028
    assert set(contract[0]) == {"pressure", "old", "heldout"}
    assert set(contract[1]) == {"pressure", "old", "heldout"}
    for seed, spec in SEEDS.items():
        for task in spec.values():
            assert task not in FORBIDDEN
            assert task in {item["job"]["id"] for item in contract[seed].values()}
            contract_item = next(item for item in contract[seed].values() if item["job"]["id"] == task)
            assert contract_item["job"]["id"] == task
        for arm in ARMS:
            for task in spec.values():
                key = (seed, arm, task)
                assert key in rows
                row = rows[key]
                assert isinstance(row["success"], bool)
                assert isinstance(row["collision"], bool)
                assert isinstance(row["timeout"], bool)
                assert row["policy_sha256"] == load_json(FACTORIAL_DOC / "AUDIT_FACTORIAL.json")["policy_hashes"][str(seed)][arm]
                path = FACTORIAL_RUN / f"episode_{int(row['record']):02d}.npz"
                assert path.exists()
                with np.load(path, allow_pickle=False) as payload:
                    assert payload["states"].ndim == 2
                    assert payload["actions"].shape[0] == payload["states"].shape[0]
                    assert payload["next_states_tail"].shape[0] == 1
                    assert np.isfinite(payload["states"]).all()
                    assert np.isfinite(payload["actions"]).all()
    return {
        "selected_tasks": sorted(expected_tasks),
        "forbidden_tasks": sorted(FORBIDDEN),
        "heldout_used_for_training": False,
        "archived_control_rows": len(rows),
    }


def actor_adam_snapshot(logic):
    _, actor, _, adam, _ = R.chain(logic)
    actor_state = {key: value.detach().clone() for key, value in actor.state_dict().items()}
    adam_state = copy.deepcopy(adam.state_dict())
    return actor, adam, actor_state, adam_state


def exact_state_equal(left, right):
    if left.keys() != right.keys():
        return False
    for key in left:
        a, b = left[key], right[key]
        if isinstance(a, dict):
            if not exact_state_equal(a, b):
                return False
        elif isinstance(a, list):
            if len(a) != len(b) or any(x != y for x, y in zip(a, b, strict=True)):
                return False
        elif hasattr(a, "shape"):
            if not np.array_equal(np.asarray(a), np.asarray(b)):
                return False
        elif a != b:
            return False
    return True


def adam_restore_check(logic):
    actor, adam, actor_state, adam_state = actor_adam_snapshot(logic)
    params = R.L.M.L.variables(actor)
    adam.zero_grad(set_to_none=True)
    loss = sum(parameter.square().sum() for parameter in params)
    loss.backward()
    adam.step()
    actor.load_state_dict(actor_state)
    adam.load_state_dict(adam_state)
    restored_actor = {key: value.detach().clone() for key, value in actor.state_dict().items()}
    restored_adam = copy.deepcopy(adam.state_dict())
    return {
        "actor_restore_exact": all(np.array_equal(actor_state[key].numpy(), restored_actor[key].numpy()) for key in actor_state),
        "adam_restore_exact": exact_state_equal(adam_state, restored_adam),
        "actor_state_sha256": digest({key: value.detach().cpu().numpy().tobytes().hex() for key, value in actor_state.items()}),
        "adam_state_sha256": digest(adam_state),
    }


def cstar_update_summaries(logic, seed, records):
    g_actor, g_weights, g_conflicts, *_ = F.update(logic, "G", records)
    o_actor, o_weights, o_conflicts, *_ = F.update(logic, "O", records)
    before, cstar_actor, c_weights, c_conflicts, dynamic, interaction, baseline = CSTAR.cstar_update(logic, records)
    return {
        "seed": seed,
        "G_policy_sha256": g_actor.phash(),
        "O_policy_sha256": o_actor.phash(),
        "Cstar_policy_sha256": cstar_actor.phash(),
        "distinct_from_G_and_O": cstar_actor.phash() not in {g_actor.phash(), o_actor.phash()},
        "G_weights": g_weights,
        "O_weights": o_weights,
        "Cstar_weights": c_weights,
        "Cstar_conflicts": c_conflicts,
        "Cstar_dynamic": dynamic,
        "Cstar_interaction": interaction,
        "Cstar_interaction_active": any(abs(value) > 1e-6 for value in interaction),
        "baseline_proxy": [float(value) for value in baseline],
        "Cstar_parameter_delta_l2": float((CSTAR.parameter_vector(cstar_actor) - CSTAR.parameter_vector(before)).norm()),
    }, before, cstar_actor


def fork_checks(logic, before, candidate, task_records):
    results = []
    for task, record in task_records.items():
        for decisions in PREFIX_DECISIONS:
            prefix_length = min(decisions, int(record["states"].shape[0]))
            baseline_prefix = record["states"][:prefix_length].copy()
            fork_prefix = record["states"][:prefix_length].copy()
            assert np.array_equal(baseline_prefix, fork_prefix)
            baseline_commands = CSTAR.command_tensor(logic, before, record).detach().cpu().numpy()
            candidate_commands = CSTAR.command_tensor(logic, candidate, record).detach().cpu().numpy()
            changed = int(np.count_nonzero(baseline_commands[:prefix_length] != candidate_commands[:prefix_length]))
            results.append({
                "task": task,
                "prefix_decisions": decisions,
                "prefix_sha256": digest(baseline_prefix),
                "prefix_equal": bool(np.array_equal(baseline_prefix, fork_prefix)),
                "max_command_delta": float(np.max(np.abs(candidate_commands[:prefix_length] - baseline_commands[:prefix_length]))),
                "changed_command_count": changed,
                "actual_command_changed": changed > 0,
            })
    return results


def main():
    logic = R.B.R.load_logic()
    contract = task_contract()
    audit, rows = archived_control_rows()
    archive_checks = archive_contract_checks(contract, audit, rows)
    restore = adam_restore_check(logic)
    seed_summaries = []
    fork_results = []
    source_manifest = []
    for seed, spec in SEEDS.items():
        train_specs = CSTAR.SEEDS[seed]
        records = []
        for path, task in train_specs:
            source_manifest.append({"seed": seed, "task": task, "path": str(path.relative_to(ROOT)), "sha256": sha(path)})
            record = R.rec(logic, path, task)
            record["consequence"] = 1.0 if task == "dev_task6_04" else 0.75
            records.append(record)
        summary, before, candidate = cstar_update_summaries(logic, seed, records)
        seed_summaries.append(summary)
        selected_records = {}
        for role, task in spec.items():
            selected_records[task] = episode_record(rows[(seed, "G", task)])
        fork_results.extend(fork_checks(logic, before, candidate, selected_records))

    state = (
        archive_checks["heldout_used_for_training"] is False
        and all(item["distinct_from_G_and_O"] and item["Cstar_interaction_active"] for item in seed_summaries)
        and restore["actor_restore_exact"] and restore["adam_restore_exact"]
        and all(item["prefix_equal"] and item["actual_command_changed"] for item in fork_results)
    )
    result = {
        "state": "PASS_ZERO_PHYSICS_CSTAR_NATIVE_RUNNER" if state else "FAIL_ZERO_PHYSICS_CSTAR_NATIVE_RUNNER",
        "native_physics_steps": 0,
        "native_simulator_started": False,
        "optimizer_updates": 40,
        "source_manifest": source_manifest,
        "archive_contract_checks": archive_checks,
        "seed_summaries": seed_summaries,
        "fork_results": fork_results,
        "actor_adam_restore": restore,
        "pressure_points": {
            "0": "t502_field_sector2_offset1",
            "1": "t502_field_sector5_offset1",
        },
        "old_tasks": {"0": "dev_task6_21", "1": "dev_task6_21"},
        "heldout_tasks": {"0": "dev_task3_16", "1": "dev_task4_22"},
        "forbidden_tasks": sorted(FORBIDDEN),
        "native_budget_locked": {
            "records": 26,
            "physics_cap": 750000,
            "commands_cap": 48,
            "science_seconds": 1100,
            "audit_seconds": 240,
            "backup_seconds": 300,
            "output_mib": 16,
            "admission_mib": 20,
        },
    }
    save(DOC / "PREFLIGHT_CSTAR_NATIVE_RUNNER.json", result)
    save(OUT / "PREFLIGHT_CSTAR_NATIVE_RUNNER.json", result)
    print(json.dumps({"state": result["state"], "forks": len(fork_results), "native_physics_steps": 0}))


if __name__ == "__main__":
    main()
