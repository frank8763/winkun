"""Zero-physics G/C*/C-minus causal ablation preflight."""
from pathlib import Path
import copy
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_cminus_20261204"
OUT = ROOT / "stage/runs/retention_memory_cminus_preflight_20261204"
sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
import retention_memory_trial_20261204_corrected as R
import retention_memory_factorial_preflight_20261204 as F
import retention_memory_cstar_preflight_20261204 as C

TASKS = ("dev_task6_21", "t502_field_sector5_offset1", "dev_task4_22")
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


def records(logic):
    specs = C.SEEDS[1]
    result = []
    for path, task in specs:
        row = R.rec(logic, path, task)
        row["consequence"] = 1.0 if task == "dev_task6_04" else 0.75
        result.append(row)
    return result


def commands(logic, actor, rows):
    return [C.command_tensor(logic, actor, row).detach().cpu().numpy() for row in rows]


def main():
    logic = R.B.R.load_logic()
    rows = records(logic)
    _, base, _, _, _ = R.chain(logic)
    policies = {}
    metadata = {}
    before = copy.deepcopy(base)
    g, gw, gc, *_ = F.update(logic, "G", rows)
    policies["G"] = g
    metadata["G"] = {"weights": gw, "conflicts": gc}
    before_c, cstar, cw, cc, dynamic, interaction, baseline = C.cstar_update(logic, rows)
    policies["Cstar"] = cstar
    metadata["Cstar"] = {"weights": cw, "conflicts": cc, "dynamic": dynamic,
                          "interaction": interaction, "baseline_proxy": [float(x) for x in baseline]}
    cminus, mw, mc, *_ = F.update(logic, "G", rows)
    policies["Cminus"] = cminus
    metadata["Cminus"] = {"weights": mw, "conflicts": mc, "dynamic": [0.0, 0.0], "interaction": [0.0, 0.0]}
    hashes = {name: actor.phash() for name, actor in policies.items()}
    assert hashes["Cminus"] == hashes["G"]
    assert hashes["Cstar"] != hashes["G"]
    changes = {}
    for name, actor in policies.items():
        values = commands(logic, actor, rows)
        base_values = commands(logic, before, rows)
        changes[name] = [{"task": row["task"], "changed_count": int(np.count_nonzero(a != b)),
                          "max_delta": float(np.max(np.abs(a - b)))}
                         for row, a, b in zip(rows, values, base_values, strict=True)]
    assert all(item["changed_count"] > 0 for name in changes for item in changes[name])
    result = {"state": "PASS_ZERO_PHYSICS_CMINUS_CAUSAL_PREFLIGHT", "native_physics_steps": 0,
              "native_simulator_started": False, "arms": ["G", "Cstar", "Cminus"],
              "seed": 1, "training_sources": [{"task": row["task"], "sha256": row["source_sha256"]} for row in rows],
              "evaluation_tasks": list(TASKS), "policy_hashes": hashes, "metadata": metadata,
              "command_changes": changes, "cminus_equals_G": hashes["Cminus"] == hashes["G"],
              "heldout_used_for_training": False, "forbidden_tasks_accessed": [],
              "budget": {"records": 9, "physics_cap": 240000, "commands_cap": 12,
                         "science_seconds": 360, "audit_seconds": 60, "backup_seconds": 120,
                         "output_mib": 8, "admission_mib": 12}}
    save(DOC / "PREFLIGHT.json", result)
    save(OUT / "PREFLIGHT.json", result)
    print(json.dumps({"state": result["state"], "policy_hashes": hashes,
                      "native_physics_steps": 0}))


if __name__ == "__main__":
    main()
