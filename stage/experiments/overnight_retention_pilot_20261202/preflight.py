"""Zero-physics contract and resource preflight for the overnight pilot.

This script deliberately does not import the learner, simulator, Torch model,
or optimizer. It freezes a task manifest, verifies source bytes and exclusions,
checks storage, and records a 30-second physical-core isolation window. It is
not a native launcher.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "stage/runs/overnight_retention_pilot_20261202"
DOC = ROOT / "stage/docs/closeout_20261202/overnight_retention_pilot"
T792_DOC = ROOT / "stage/docs/day_20261201/t792"
T792_LOCK = T792_DOC / "THIRD_BATCH_LOCK.json"
INPUT_CONTRACT = ROOT / "stage/docs/day_20261130/t786/INPUT_CONTRACT.json"
PARENT = ROOT / "stage/runs/t786_ppo_retention_baseline/after_batch_4.pt"
FORBIDDEN = {"dev_task6_00", "dev_task6_23"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def main() -> int:
    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    assert T792_LOCK.is_file() and PARENT.is_file()
    lock = json.loads(T792_LOCK.read_text())
    assert lock["state"] == "LOCKED_PENDING_APPROVAL_NO_LAUNCH"
    assert lock["parent_checkpoint_sha256"] == sha(PARENT)

    # These are fixed before any pilot outcome is observed. They are probes,
    # not new labels; the final runner must resolve their exact input contracts.
    manifest = {
        "id": "OVERNIGHT_RETENTION_MEMORY_PILOT_INPUTS_20261202",
        "parent_checkpoint": {
            "path": str(PARENT.relative_to(ROOT)),
            "sha256": sha(PARENT),
            "bytes": PARENT.stat().st_size,
        },
        "arms": ["W", "C", "G"],
        "seeds": {
            "0": {
                "old_probe": ["dev_task6_21", 2026120201],
                "recent_probe": ["t502_field_sector2_offset1", 2026120202],
                "heldout_probe": ["dev_task6_13", 2026120203],
            },
            "1": {
                "old_probe": ["hold_task6_06", 2026120211],
                "recent_probe": ["t502_field_sector5_offset1", 2026120212],
                "heldout_probe": ["dev_task3_00", 2026120213],
            },
        },
        "source_lock": {
            "third_batch_lock": str(T792_LOCK.relative_to(ROOT)),
            "third_batch_lock_sha256": sha(T792_LOCK),
            "input_contract": str(INPUT_CONTRACT.relative_to(ROOT)),
            "input_contract_sha256": sha(INPUT_CONTRACT),
        },
        "sealed": sorted(FORBIDDEN),
        "labels_from_heldout": False,
        "frozen_before_outcomes": True,
    }
    flat_ids = []
    contract = json.loads(INPUT_CONTRACT.read_text())
    for seed in manifest["seeds"].values():
        for role, (task, _seed) in seed.items():
            assert task not in FORBIDDEN, (role, task)
            assert task in contract["tasks"], task
            assert contract["tasks"][task]["job"]["id"] == task
            flat_ids.append(task)
    assert not FORBIDDEN.intersection(flat_ids)
    manifest["task_contract_sha256"] = {
        task: hashlib.sha256(json.dumps(contract["tasks"][task], sort_keys=True,
                                        separators=(",", ":")).encode()).hexdigest()
        for task in sorted(set(flat_ids))
    }
    write(DOC / "INPUT_MANIFEST.json", manifest)

    usage = shutil.disk_usage(ROOT)
    runs_bytes = sum(p.stat().st_size for p in (ROOT / "stage/runs").rglob("*") if p.is_file())
    projected = runs_bytes + 24 * 2**20 + 128 * 2**20
    assert projected < 10 * 2**30
    write(DOC / "STORAGE_PREFLIGHT.json", {
        "state": "PASS",
        "runs_bytes": runs_bytes,
        "new_output_reserve_bytes": 24 * 2**20,
        "admission_margin_bytes": 128 * 2**20,
        "projected_bytes": projected,
        "hard_bytes": 10 * 2**30,
        "filesystem_free_bytes": usage.free,
    })

    # Use only the resource metadata guard. No Phase files/processes are
    # modified; an overlap is retained as evidence and fails closed.
    sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
    import resource_isolation_evidence as evidence
    samples = []
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        samples.append(evidence.require_available(OUT, context="overnight pilot preflight"))
        time.sleep(0.5)
    write(DOC / "ISOLATION_PREFLIGHT.json", {
        "state": "PASS",
        "seconds": round(30.0, 3),
        "samples": len(samples),
        "stage_cpu_policy": "8-15",
        "phase_overlap": False,
    })
    write(DOC / "PREFLIGHT.json", {
        "state": "PASS_ZERO_PHYSICS",
        "native": 0,
        "physics": 0,
        "forward": 0,
        "backward": 0,
        "optimizer": 0,
        "manifest_sha256": sha(DOC / "INPUT_MANIFEST.json"),
        "storage_sha256": sha(DOC / "STORAGE_PREFLIGHT.json"),
        "isolation_sha256": sha(DOC / "ISOLATION_PREFLIGHT.json"),
        "elapsed_s": time.monotonic() - start,
        "launch_authorization": "PENDING_IMPLEMENTED_RUNNER_AND_EXPLICIT_RELEASE",
    })
    print(json.dumps(json.loads((DOC / "PREFLIGHT.json").read_text()), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
