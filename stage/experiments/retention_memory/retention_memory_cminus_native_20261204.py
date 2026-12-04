"""Bounded native G/C*/C-minus comparison on the locked seed-1 panel."""
from pathlib import Path
import copy
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_cminus_20261204"
OUT = ROOT / "stage/runs/retention_memory_cminus_20261204"
DERIVED = ROOT / "stage/experiments/overnight_retention_pilot_20261202/derived_protocol/t665_dependency_repaired.json"
T786_DOC = ROOT / "stage/docs/day_20261130/t786"
sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
import retention_memory_trial_20261204_corrected as R
import retention_memory_factorial_preflight_20261204 as F
import retention_memory_cstar_preflight_20261204 as C
import t786_native as Native
import fixed_batch_gate as B

ARMS = ("G", "Cstar", "Cminus")
TASKS = ("dev_task6_21", "t502_field_sector5_offset1", "dev_task4_22")
FORBIDDEN = {"dev_task6_00", "dev_task6_23"}


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def jobs():
    t786 = read(T786_DOC / "INPUT_CONTRACT.json")["tasks"]
    old_panel = read(T786_DOC / "OLD_RETENTION_PANEL.json")["rows"]
    t672 = read(ROOT / "stage/experiments/t672_full_suite_onpolicy/protocol.json")["evaluation_jobs"]
    out = {name: copy.deepcopy(t786[name]) for name in ("dev_task6_21", "t502_field_sector5_offset1")}
    source = next(row for row in old_panel if row["id"] == "dev_task4_22")
    row = next(row for row in t672 if row["id"] == "dev_task4_22")
    fixed = copy.deepcopy(row); fixed["initial_contract"] = copy.deepcopy(source["job"]["initial_contract"])
    out["dev_task4_22"] = {"job": fixed}
    assert not FORBIDDEN & set(out)
    return out


def source_records(logic):
    rows = []
    for path, task in C.SEEDS[1]:
        row = R.rec(logic, path, task)
        row["consequence"] = 1.0 if task == "dev_task6_04" else 0.75
        rows.append(row)
    return rows


def actor(logic, arm, rows):
    if arm == "Cstar":
        before, candidate, weights, conflicts, dynamic, interaction, baseline = C.cstar_update(logic, rows)
        info = {"weights": weights, "conflicts": conflicts, "dynamic": dynamic, "interaction": interaction,
                "baseline_proxy": [float(x) for x in baseline]}
    else:
        _, before, _, _, _ = R.chain(logic)
        candidate, weights, conflicts, *_ = F.update(logic, "G", rows)
        info = {"weights": weights, "conflicts": conflicts, "dynamic": [0.0, 0.0], "interaction": [0.0, 0.0]}
    return candidate, dict(info, policy_sha256=candidate.phash(), before_policy_sha256=before.phash())


def main():
    logic = B.R.load_logic(); contract = jobs(); OUT.mkdir(parents=True, exist_ok=True)
    logic.C.OUT = OUT; logic.C.DOC = DOC; B.panel.OUT = OUT; B.panel.DOC = DOC
    old_base, old_out, old_doc = Native.C.BASE, Native.C.OUT, Native.C.DOC
    Native.C.BASE, Native.C.OUT, Native.C.DOC = DERIVED, OUT, T786_DOC
    end = float(os.environ["STAGE_ACTION_STOP"]); rows = []; info = {}; started = False
    def resource_check(*args, **kwargs):
        deadline = min(end, time.time() + 180.0)
        while True:
            try:
                snap = B.Parent.Resources.require_available(); assert not snap.get("overlap"), snap
                return snap
            except (RuntimeError, AssertionError):
                if time.time() >= deadline: raise
                time.sleep(1.0)
    try:
        original_backward = logic.L.torch.Tensor.backward
        original_adam_step = logic.L.torch.optim.Adam.step
        Native.start(0, end); started = True
        logic.L.torch.Tensor.backward = original_backward
        logic.L.torch.optim.Adam.step = original_adam_step
        training = source_records(logic)
        for arm in ARMS:
            policy, arm_info = actor(logic, arm, training); info[arm] = arm_info
            for task in TASKS:
                index = len(rows); job = contract[task]["job"]
                B.panel.collect(logic, policy, task, job, index, end, cancel=False,
                                check_resources=resource_check, record_slot=2 ** 20)
                path = OUT / f"episode_{index:02d}.npz"
                result = B.panel.read_episode(logic, policy, path, task, job, record_slot=2 ** 20)
                rows.append(dict(result, arm=arm, task=task, record=path.name, policy_sha256=policy.phash()))
        save(OUT / "main.json", {"state": "COMPLETE", "rows": rows, "native": len(rows),
                                  "physics": sum(row["physics"] for row in rows), "commands": len(rows) + 3,
                                  "optimizer_updates": 40 * len(ARMS), "arms": list(ARMS), "arm_info": info,
                                  "heldout_used_for_training": False, "forbidden_tasks_accessed": [],
                                  "tasks": list(TASKS), "gate": "Cstar causal degradation versus G/Cminus"})
    finally:
        if started: Native.close()
        Native.C.BASE, Native.C.OUT, Native.C.DOC = old_base, old_out, old_doc


if __name__ == "__main__": main()
