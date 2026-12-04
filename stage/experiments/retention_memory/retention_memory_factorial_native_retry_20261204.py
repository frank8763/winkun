"""Bounded native U/G/O/C retention panel after factorial preflight."""
from pathlib import Path
import copy
import json
import sys
import hashlib

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_factorial_20261204"
OUT = ROOT / "stage/runs/retention_memory_factorial_20261204/native_retry"
DERIVED = ROOT / "stage/experiments/overnight_retention_pilot_20261202/derived_protocol/t665_dependency_repaired.json"
T786_DOC = ROOT / "stage/docs/day_20261130/t786"
sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
sys.path.insert(0, str(ROOT / "stage/experiments/overnight_retention_pilot_20261202"))
sys.path.insert(0, str(ROOT / "stage/experiments/t792_paired_noise"))
import retention_memory_trial_20261204_corrected as R
import retention_memory_factorial_preflight_20261204 as F
import t786_native as Native

ARMS = ("U", "G", "O", "C")
SEEDS = R.SEEDS


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def task_contract():
    contract = {}
    t786 = read(T786_DOC / "INPUT_CONTRACT.json")["tasks"]
    t672 = read(ROOT / "stage/experiments/t672_full_suite_onpolicy/protocol.json")["evaluation_jobs"]
    for name in ("dev_task6_21", "hold_task6_06", "t502_field_sector2_offset1", "t502_field_sector5_offset1"):
        contract[name] = copy.deepcopy(t786[name])
    old_panel = read(ROOT / "stage/docs/day_20261130/t786/OLD_RETENTION_PANEL.json")["rows"]
    for row in t672:
        if row["id"] in ("dev_task3_16", "dev_task4_22"):
            source = next(item for item in old_panel if item["id"] == row["id"])
            fixed = copy.deepcopy(row)
            fixed["initial_contract"] = copy.deepcopy(source["job"]["initial_contract"])
            contract[row["id"]] = {"job": fixed}
    return contract


def main():
    logic = R.B.R.load_logic()
    jobs = task_contract()
    OUT.mkdir(parents=True, exist_ok=True)
    logic.C.OUT = OUT
    logic.C.DOC = DOC
    R.B.panel.OUT = OUT
    R.B.panel.DOC = DOC

    wait_events = []
    def resource_check(*args, **kwargs):
        import time
        deadline = time.time() + 180.0
        while True:
            try:
                snapshot = R.B.Parent.Resources.require_available()
                assert not snapshot.get("overlap"), snapshot
                return snapshot
            except RuntimeError as exc:
                wait_events.append({"time": time.time(), "error": str(exc)})
                if time.time() >= deadline:
                    raise
                time.sleep(0.5)

    R.B.runner.confirm_threads = resource_check
    oldbase, oldout, olddoc = Native.C.BASE, Native.C.OUT, Native.C.DOC
    Native.C.BASE, Native.C.OUT, Native.C.DOC = DERIVED, OUT, T786_DOC
    end = float(__import__("os").environ["STAGE_ACTION_STOP"])
    started = False
    rows = []
    try:
        original_backward = logic.L.torch.Tensor.backward
        original_adam_step = logic.L.torch.optim.Adam.step
        Native.start(0, end)
        started = True
        logic.L.torch.Tensor.backward = original_backward
        logic.L.torch.optim.Adam.step = original_adam_step
        for seed, spec in SEEDS.items():
            records = [R.rec(logic, spec["collision"], "dev_task6_04"),
                       R.rec(logic, spec["timeout"], "dev_task7_14")]
            records[0]["consequence"] = 1.0
            records[1]["consequence"] = 0.75
            for arm in ARMS:
                actor, weights, conflicts, _, _, _, _ = F.update(logic, arm, records)
                tasks = [("old", spec["old"][0]), ("recent", spec["recent"]), ("heldout", spec["heldout"])]
                for role, task in tasks:
                    index = len(rows)
                    job = jobs[task]["job"]
                    R.B.panel.collect(logic, actor, task, job, index, end, cancel=False,
                                      check_resources=resource_check, record_slot=2 ** 20)
                    path = OUT / f"episode_{index:02d}.npz"
                    row = R.B.panel.read_episode(logic, actor, path, task, job, record_slot=2 ** 20)
                    rows.append(dict(row, seed=seed, arm=arm, role=role, task=task,
                                     record=path.name, policy_sha256=actor.phash(),
                                     weights=weights, conflicts=conflicts))
        save(OUT / "main.json", {"state": "COMPLETE", "rows": rows, "native": len(rows),
                                  "physics": sum(r["physics"] for r in rows), "commands": len(rows) + 2,
                                  "optimizer_updates": len(ARMS) * len(SEEDS) * 20,
                                  "heldout_used_for_training": False, "arms": list(ARMS),
                                  "resource_wait_events": wait_events})
    finally:
        save(OUT / "RESOURCE_WAIT.json", {"events": wait_events, "count": len(wait_events)})
        if started:
            Native.close()
        Native.C.BASE, Native.C.OUT, Native.C.DOC = oldbase, oldout, olddoc


if __name__ == "__main__":
    main()
