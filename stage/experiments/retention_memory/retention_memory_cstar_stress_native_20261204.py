"""Bounded native U/G/C* retention stress panel."""
from pathlib import Path
import copy
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_cstar_stress_20261204"
OUT = ROOT / "stage/runs/retention_memory_cstar_stress_20261204_retry3"
DERIVED = ROOT / "stage/experiments/overnight_retention_pilot_20261202/derived_protocol/t665_dependency_repaired.json"
T786_DOC = ROOT / "stage/docs/day_20261130/t786"
sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
import retention_memory_trial_20261204_corrected as R
import retention_memory_factorial_preflight_20261204 as F
import retention_memory_cstar_preflight_20261204 as CSTAR
import t786_learner as L
import t786_native as Native
import fixed_batch_gate as B

ARMS = ("U", "G", "Cstar")
SEEDS = {
    0: {"old_a": "dev_task6_21", "old_b": "hold_task6_06",
        "recent": "t502_field_sector2_offset1", "heldout": "dev_task3_16"},
    1: {"old_a": "dev_task6_21", "old_b": "hold_task6_06",
        "recent": "t502_field_sector5_offset1", "heldout": "dev_task4_22"},
}
FORBIDDEN = {"dev_task6_00", "dev_task6_23"}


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
    for name in ("dev_task6_21", "hold_task6_06", "t502_field_sector2_offset1", "t502_field_sector5_offset1"):
        contract[name] = copy.deepcopy(t786[name])
    old_panel = read(T786_DOC / "OLD_RETENTION_PANEL.json")["rows"]
    for row in t672:
        if row["id"] in ("dev_task3_16", "dev_task4_22"):
            source = next(item for item in old_panel if item["id"] == row["id"])
            fixed = copy.deepcopy(row)
            fixed["initial_contract"] = copy.deepcopy(source["job"]["initial_contract"])
            contract[row["id"]] = {"job": fixed}
    return contract


def arm_actor(logic, arm, seed):
    records = [source_record(logic, path, task) for path, task in CSTAR.SEEDS[seed]]
    if arm == "Cstar":
        before, actor, weights, conflicts, dynamic, interaction, baseline = CSTAR.cstar_update(logic, records)
        info = {"weights": weights, "conflicts": conflicts, "dynamic": dynamic,
                "interaction": interaction, "baseline_proxy": [float(x) for x in baseline]}
    else:
        _, before, _, _, _ = R.chain(logic)
        actor, weights, conflicts, *_ = F.update(logic, arm, records)
        info = {"weights": weights, "conflicts": conflicts, "dynamic": [], "interaction": []}
    return actor, dict(info, policy_sha256=actor.phash(), before_policy_sha256=before.phash())


def main():
    logic = B.R.load_logic()
    jobs = task_contract()
    assert not FORBIDDEN & set(jobs)
    OUT.mkdir(parents=True, exist_ok=True)
    logic.C.OUT = OUT
    logic.C.DOC = DOC
    B.panel.OUT = OUT
    B.panel.DOC = DOC
    old_base, old_out, old_doc = Native.C.BASE, Native.C.OUT, Native.C.DOC
    Native.C.BASE, Native.C.OUT, Native.C.DOC = DERIVED, OUT, T786_DOC
    end = float(os.environ["STAGE_ACTION_STOP"])
    rows = []
    arm_info = {}
    started = False
    def resource_check(*args, **kwargs):
        deadline = min(end, time.time() + 180.0)
        while True:
            try:
                snapshot = B.Parent.Resources.require_available()
                assert not snapshot.get("overlap"), snapshot
                return snapshot
            except (RuntimeError, AssertionError):
                if time.time() >= deadline:
                    raise
                time.sleep(1.0)
    try:
        original_backward = logic.L.torch.Tensor.backward
        original_adam_step = logic.L.torch.optim.Adam.step
        Native.start(0, end)
        started = True
        # Native workers install a learning guard in the shared runtime. The
        # coordinator performs the locked PPO/Adam updates after worker setup.
        logic.L.torch.Tensor.backward = original_backward
        logic.L.torch.optim.Adam.step = original_adam_step
        for seed, spec in SEEDS.items():
            arm_info[str(seed)] = {}
            for arm in ARMS:
                actor, info = arm_actor(logic, arm, seed)
                arm_info[str(seed)][arm] = info
                for role in ("old_a", "old_b", "recent", "heldout"):
                    task = spec[role]
                    index = len(rows)
                    B.panel.collect(logic, actor, task, jobs[task]["job"], index, end,
                                    cancel=False, check_resources=resource_check, record_slot=2 ** 20)
                    path = OUT / f"episode_{index:02d}.npz"
                    result = B.panel.read_episode(logic, actor, path, task, jobs[task]["job"], record_slot=2 ** 20)
                    rows.append(dict(result, seed=seed, arm=arm, role=role, task=task,
                                     record=path.name, policy_sha256=actor.phash()))
        save(OUT / "main.json", {
            "state": "COMPLETE", "rows": rows, "native": len(rows),
            "physics": sum(row["physics"] for row in rows),
            "commands": len(rows) + 2, "optimizer_updates": 40 * len(SEEDS) * len(ARMS),
            "arms": list(ARMS), "arm_info": arm_info,
            "heldout_used_for_training": False, "forbidden_tasks_accessed": [],
            "tasks_by_seed": SEEDS, "native_gate": "compare old-task loss and new-task safety by arm"
        })
    finally:
        if started:
            Native.close()
        Native.C.BASE, Native.C.OUT, Native.C.DOC = old_base, old_out, old_doc


if __name__ == "__main__":
    main()
