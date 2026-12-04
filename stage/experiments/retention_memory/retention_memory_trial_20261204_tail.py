"""Finish the one interrupted arm of the 2026-12-04 retention panel.

This is a continuation of the same fixed seed/arm.  It writes a separate
directory so the fifteen completed records and the interrupted record stay
immutable and auditable.
"""
from pathlib import Path
import copy
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
import retention_memory_trial_20261204_corrected as R

TAIL = ROOT / "stage/runs/retention_memory_trial_20261204/native_round2_tail"
DOC = ROOT / "stage/docs/day_20261204/retention_memory_trial"


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    logic = R.B.R.load_logic()
    jobs = R.task_contract()
    TAIL.mkdir(parents=True, exist_ok=True)
    logic.C.OUT = TAIL
    logic.C.DOC = DOC
    R.B.panel.OUT = TAIL
    R.B.panel.DOC = DOC
    waits = []

    def resource_check(*args, **kwargs):
        # Waiting here keeps the native session stopped while Phase owns a
        # conflicting physical core.  No Stage computation runs during wait.
        deadline = time.time() + 120.0
        while True:
            try:
                snapshot = R.B.Parent.Resources.require_available()
                assert not snapshot.get("overlap"), snapshot
                return snapshot
            except RuntimeError as exc:
                waits.append({"time": time.time(), "error": str(exc)})
                if time.time() >= deadline:
                    raise
                time.sleep(0.5)

    R.B.runner.confirm_threads = resource_check
    oldbase, oldout, olddoc = R.Native.C.BASE, R.Native.C.OUT, R.Native.C.DOC
    R.Native.C.BASE = R.DERIVED
    R.Native.C.OUT = TAIL
    R.Native.C.DOC = R.T786_DOC
    end = float(__import__("os").environ["STAGE_ACTION_STOP"])
    started = False
    rows = []
    try:
        original_backward = logic.L.torch.Tensor.backward
        original_adam_step = logic.L.torch.optim.Adam.step
        R.Native.start(0, end)
        started = True
        logic.L.torch.Tensor.backward = original_backward
        logic.L.torch.optim.Adam.step = original_adam_step
        spec = R.SEEDS[1]
        train = [R.rec(logic, spec["collision"], "dev_task6_04"),
                 R.rec(logic, spec["timeout"], "dev_task7_14")]
        actor, weights, state = R.update(logic, "C", train)
        for idx, (role, task) in enumerate([
            ("old", spec["old"][0]),
            ("recent", spec["recent"]),
            ("heldout", spec["heldout"]),
        ], start=15):
            job = jobs[task]["job"]
            R.B.panel.collect(logic, actor, task, job, idx, end,
                              cancel=False, check_resources=resource_check,
                              record_slot=2 ** 20)
            path = TAIL / f"episode_{idx:02d}.npz"
            row = R.B.panel.read_episode(logic, actor, path, task, job,
                                         record_slot=2 ** 20)
            rows.append(dict(row, seed=1, arm="C", role=role, task=task,
                             record=path.name, policy_sha256=actor.phash(),
                             weights=weights))
        save(TAIL / "main_tail.json", {
            "state": "COMPLETE",
            "rows": rows,
            "native": len(rows),
            "physics": sum(r["physics"] for r in rows),
            "commands": 1 + len(rows) + 1,
            "optimizer_updates": 20,
            "heldout_used_for_training": False,
            "arm": "C",
            "seed": 1,
        })
    finally:
        save(TAIL / "resource_waits.json", {"wait_events": waits,
                                             "count": len(waits)})
        if started:
            R.Native.close()
        R.Native.C.BASE, R.Native.C.OUT, R.Native.C.DOC = oldbase, oldout, olddoc


if __name__ == "__main__":
    main()
