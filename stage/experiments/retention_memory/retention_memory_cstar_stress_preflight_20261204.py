"""Zero-physics preflight for the independent C* retention stress panel."""
from pathlib import Path
import copy
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_cstar_stress_20261204"
OUT = ROOT / "stage/runs/retention_memory_cstar_stress_preflight_20261204"
sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
import retention_memory_trial_20261204_corrected as R
import retention_memory_factorial_preflight_20261204 as F
import retention_memory_cstar_preflight_20261204 as CSTAR

ARMS = ("U", "G", "Cstar")
SEEDS = {
    0: {"old_a": "dev_task6_21", "old_b": "hold_task6_06",
        "recent": "t502_field_sector2_offset1", "heldout": "dev_task3_16"},
    1: {"old_a": "dev_task6_21", "old_b": "hold_task6_06",
        "recent": "t502_field_sector5_offset1", "heldout": "dev_task4_22"},
}
FORBIDDEN = {"dev_task6_00", "dev_task6_23"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def source_records(logic, seed):
    records = []
    for path, task in CSTAR.SEEDS[seed]:
        record = R.rec(logic, path, task)
        record["consequence"] = 1.0 if task == "dev_task6_04" else 0.75
        records.append(record)
    return records


def command_change(logic, before, candidate, records):
    values = []
    for record in records:
        base = CSTAR.command_tensor(logic, before, record).detach().cpu().numpy()
        changed = CSTAR.command_tensor(logic, candidate, record).detach().cpu().numpy()
        values.append({"task": record["task"],
                       "changed_count": int(np.count_nonzero(base != changed)),
                       "max_delta": float(np.max(np.abs(base - changed)))})
    return values


def main():
    logic = R.B.R.load_logic()
    jobs = __import__("retention_memory_cstar_native_20261204", fromlist=["task_contract"]).task_contract()
    assert not FORBIDDEN & set(jobs)
    parent = json.loads((ROOT / "stage/docs/day_20261130/t786/RESULTS.json").read_text())
    summaries = []
    source_manifest = []
    for seed, spec in SEEDS.items():
        records = source_records(logic, seed)
        for path, task in CSTAR.SEEDS[seed]:
            source_manifest.append({"seed": seed, "task": task,
                                    "path": str(path.relative_to(ROOT)), "sha256": sha(path)})
        _, baseline, _, _, _ = R.chain(logic)
        candidates = {}
        arm_meta = {}
        for arm in ARMS:
            if arm == "Cstar":
                before, candidate, weights, conflicts, dynamic, interaction, baseline_proxy = CSTAR.cstar_update(logic, records)
                meta = {"weights": weights, "conflicts": conflicts, "dynamic": dynamic,
                        "interaction": interaction, "baseline_proxy": [float(x) for x in baseline_proxy]}
            else:
                before = copy.deepcopy(baseline)
                candidate, weights, conflicts, *_ = F.update(logic, arm, records)
                meta = {"weights": weights, "conflicts": conflicts, "dynamic": [], "interaction": []}
            candidates[arm] = candidate
            arm_meta[arm] = dict(meta,
                                 policy_sha256=candidate.phash(),
                                 parameter_delta_l2=float((CSTAR.parameter_vector(candidate) - CSTAR.parameter_vector(before)).norm()),
                                 command_changes=command_change(logic, before, candidate, records))
        hashes = {arm: candidates[arm].phash() for arm in ARMS}
        assert len(set(hashes.values())) == len(ARMS), hashes
        assert not any(name in json.dumps(arm_meta) for name in FORBIDDEN)
        summaries.append({"seed": seed, "tasks": spec, "policy_hashes": hashes,
                          "arms": arm_meta, "heldout_used_for_training": False})
    out = {
        "state": "PASS_ZERO_PHYSICS_CSTAR_STRESS_RUNNER",
        "native_physics_steps": 0,
        "native_simulator_started": False,
        "arms": list(ARMS), "seeds": list(SEEDS),
        "parent_checkpoint": parent["baseline"],
        "summaries": summaries,
        "source_manifest": source_manifest,
        "evaluation_tasks": sorted({task for spec in SEEDS.values() for task in spec.values()}),
        "heldout_used_for_training": False,
        "forbidden_tasks_accessed": [],
        "native_budget": {"records": 24, "physics_cap": 650000, "commands_cap": 30,
                          "science_seconds": 1800, "audit_seconds": 300,
                          "backup_seconds": 300, "output_mib": 16, "admission_mib": 24},
    }
    save(DOC / "PREFLIGHT.json", out)
    save(OUT / "PREFLIGHT.json", out)
    print(json.dumps({"state": out["state"], "native_physics_steps": 0,
                      "arms": list(ARMS), "seeds": list(SEEDS)}))


if __name__ == "__main__":
    main()
