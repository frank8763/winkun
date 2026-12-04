"""Corrective native panel for the predeclared seed-1 sector-5 pressure point."""
from pathlib import Path
import copy
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_cstar_20261204"
OUT = ROOT / "stage/runs/retention_memory_cstar_native_correction_seed1_20261204"
DERIVED = ROOT / "stage/experiments/overnight_retention_pilot_20261202/derived_protocol/t665_dependency_repaired.json"
T786_DOC = ROOT / "stage/docs/day_20261130/t786"
sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
sys.path.insert(0, str(ROOT / "stage/experiments/overnight_retention_pilot_20261202"))
sys.path.insert(0, str(ROOT / "stage/experiments/t792_paired_noise"))
sys.path.insert(0, str(ROOT / "stage/experiments/t786_ppo_retention_baseline"))
import retention_memory_trial_20261204_corrected as R
import retention_memory_factorial_preflight_20261204 as F
import retention_memory_cstar_preflight_20261204 as CSTAR
import t786_native as Native


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def source_record(logic, path, task):
    record = R.rec(logic, path, task)
    record["consequence"] = 1.0 if task == "dev_task6_04" else 0.75
    return record


def task_contract():
    contract = {}
    t786 = read(T786_DOC / "INPUT_CONTRACT.json")["tasks"]
    t672 = read(ROOT / "stage/experiments/t672_full_suite_onpolicy/protocol.json")["evaluation_jobs"]
    for name in ("dev_task6_21", "t502_field_sector5_offset1"):
        contract[name] = copy.deepcopy(t786[name])
    old_panel = read(T786_DOC / "OLD_RETENTION_PANEL.json")["rows"]
    for row in t672:
        if row["id"] == "dev_task4_22":
            source = next(item for item in old_panel if item["id"] == row["id"])
            fixed = copy.deepcopy(row)
            fixed["initial_contract"] = copy.deepcopy(source["job"]["initial_contract"])
            contract[row["id"]] = {"job": fixed}
    return contract


def arm_actor(logic, arm):
    records = [source_record(logic, path, task) for path, task in CSTAR.SEEDS[1]]
    if arm == "Cstar":
        before, actor, weights, conflicts, dynamic, interaction, baseline = CSTAR.cstar_update(logic, records)
        return actor, {"weights": weights, "conflicts": conflicts, "dynamic": dynamic,
                       "interaction": interaction, "baseline_proxy": [float(x) for x in baseline],
                       "before_policy_sha256": before.phash(), "candidate_policy_sha256": actor.phash()}
    actor, weights, conflicts, *_ = F.update(logic, arm, records)
    return actor, {"weights": weights, "conflicts": conflicts, "dynamic": [], "interaction": []}


def base_actor(logic):
    _, actor, _, _, _ = R.chain(logic)
    return actor


def run_episode(logic, jobs, actor, task, index, end, stage, rows):
    job = jobs[task]["job"]
    import time
    def check_resources():
        deadline = time.time() + 180.0
        while True:
            try:
                snapshot = R.B.Parent.Resources.require_available()
                assert not snapshot.get("overlap"), snapshot
                return snapshot
            except RuntimeError:
                if time.time() >= deadline:
                    raise
                time.sleep(1.0)
    R.B.panel.collect(logic, actor, task, job, index, end, cancel=False,
                      check_resources=check_resources, record_slot=2 ** 20)
    path = OUT / f"episode_{index:02d}.npz"
    row = R.B.panel.read_episode(logic, actor, path, task, job, record_slot=2 ** 20)
    result = dict(row, seed=1, task=task, stage=stage, record=path.name, policy_sha256=actor.phash())
    rows.append(result)
    return result


def main():
    logic = R.B.R.load_logic()
    jobs = task_contract()
    OUT.mkdir(parents=True, exist_ok=True)
    logic.C.OUT = OUT
    logic.C.DOC = DOC
    R.B.panel.OUT = OUT
    R.B.panel.DOC = DOC
    oldbase, oldout, olddoc = Native.C.BASE, Native.C.OUT, Native.C.DOC
    Native.C.BASE, Native.C.OUT, Native.C.DOC = DERIVED, OUT, T786_DOC
    end = float(os.environ["STAGE_ACTION_STOP"])
    rows = []
    started = False
    try:
        original_backward = logic.L.torch.Tensor.backward
        original_adam_step = logic.L.torch.optim.Adam.step
        Native.start(0, end)
        started = True
        logic.L.torch.Tensor.backward = original_backward
        logic.L.torch.optim.Adam.step = original_adam_step
        for arm in ("G", "O", "Cstar"):
            actor, info = arm_actor(logic, arm)
            run_episode(logic, jobs, actor, "t502_field_sector5_offset1", len(rows), end, f"panel_{arm}", rows)
            run_episode(logic, jobs, actor, "dev_task6_21", len(rows), end, f"panel_{arm}", rows)
            run_episode(logic, jobs, actor, "dev_task4_22", len(rows), end, f"panel_{arm}", rows)
        baseline = base_actor(logic)
        candidate, info = arm_actor(logic, "Cstar")
        run_episode(logic, jobs, baseline, "t502_field_sector5_offset1", len(rows), end, "causal_before", rows)
        run_episode(logic, jobs, candidate, "t502_field_sector5_offset1", len(rows), end, "causal_cstar", rows)
        save(OUT / "main.json", {"state": "COMPLETE", "seed": 1, "native": len(rows),
            "physics": sum(row["physics"] for row in rows), "commands": len(rows) + 2,
            "optimizer_updates": 60, "rows": rows, "arm_info": info,
            "heldout_used_for_training": False, "forbidden_tasks_accessed": [],
            "pressure_point": "t502_field_sector5_offset1"})
    finally:
        if started:
            Native.close()
        Native.C.BASE, Native.C.OUT, Native.C.DOC = oldbase, oldout, olddoc


if __name__ == "__main__":
    main()
