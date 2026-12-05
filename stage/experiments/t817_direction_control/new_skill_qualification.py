"""Test whether the fixed common Actor already reaches both candidate tasks."""

import argparse
import os
import time

from g_seed0_pressure import CPU, PRIOR, ROOT, SOURCE, check_resources, modules


DOC = ROOT / "stage/docs/day_20261205/t817_direction_control/new_skill_qualification"
RUN = ROOT / "stage/runs/t817_direction_control/new_skill_qualification"
T792 = ROOT / "stage/docs/day_20261201/t792"
TASKS = ("t502_field_sector0_offset1", "t502_field_sector7_offset2")
CAPS = (34697, 64112)
SLOT = 1280 * 1024
SOURCE_BATCHES = (("fixed_batch_gate", "t792_fixed_batch_gate", 2026120101),
                  ("third_batch", "t792_third_batch", 2026120105))


def no_learning(*_args, **_kwargs):
    raise RuntimeError("Frozen qualification cannot update parameters")


def capacity():
    """Size the uncompressed Session envelope against the actual far archive schema."""
    import hashlib
    import io
    import json
    import numpy as np

    schemas = {}
    inputs, evidence = {}, []
    for doc, run, seed in SOURCE_BATCHES:
        folder = ROOT / "stage/runs" / run
        summary = json.loads((folder / "main.json").read_text())
        contract = json.loads((T792 / doc / "INPUT_CONTRACT.json").read_text())["tasks"]
        receipt = json.loads((T792 / doc / "EVIDENCE_REMOTE_RECEIPT.json").read_text())
        assert receipt["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
        batch = {task: contract[task] for task in TASKS}
        assert not inputs or inputs == batch
        inputs = batch
        for i, row in enumerate(summary["rows"][:4]):
            assert row["task"] == TASKS[i // 2] and row["seed"] == seed + i
            assert row["safe"] and row["record"] == f"episode_{i:02d}.npz"
            file = folder / row["record"]
            assert hashlib.sha256(file.read_bytes()).hexdigest() == row["raw_sha256"]
            with np.load(file, allow_pickle=False) as record:
                assert record["task"].item() == row["task"] and record["seed"].tolist() == [seed+i, -1]
                assert record["record_schema"].item() == "T792_SESSION_FULL_V1"
                evidence.append(dict(path=str(file.relative_to(ROOT)), sha256=row["raw_sha256"]))
                schemas[row["task"]] = {name: record[name].copy() for name in record.files}
    sized = {}
    for task, limit in zip(TASKS, CAPS, strict=True):
        template = schemas[task]
        assert inputs[task]["job"]["case"]["step_cap"] == limit
        current = len(template["states"])
        decisions = (limit+99)//100
        assert decisions >= current
        full = {name: np.zeros((value.shape[0]+decisions-current, *value.shape[1:]), value.dtype)
                if value.ndim and value.shape[0] in (current, current+1)
                else np.zeros_like(value) for name, value in template.items()}
        full["terminal_json"] = np.zeros(64 * 1024, dtype=np.uint8)
        full["capture_errors"] = np.zeros(16 * 1024, dtype=np.uint8)
        full["producer_error"] = np.zeros(16 * 1024, dtype=np.uint8)
        handle = io.BytesIO()
        np.savez(handle, **full)
        assert handle.tell() < SLOT
        sized[task] = dict(maximum_decisions=decisions, padded_record_bytes=handle.tell(), slot_bytes=SLOT)
    return dict(state="FULL_RECORD_SIZE_PASS", sizing=sized, archived_training_records=evidence), {"tasks": inputs}


def solve(audit):
    isolation = time.monotonic()
    while True:
        check_resources()
        if time.monotonic() - isolation >= 30:
            break
        time.sleep(0.5)
    started = time.monotonic()
    panel, logic, _, frozen = modules()
    p, learner = panel.P, logic.L
    torch = learner.torch
    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = no_learning
    auth = p.read(DOC / "AUTHORIZATION.json")
    sizing, jobs = capacity()
    assert sizing == p.read(DOC / "CAPACITY.json")
    assert p.read(PRIOR / "PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert p.read(DOC.with_name("independent_stress_panel") / "BACKUP_READBACK_RECEIPT.json")[
        "state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    trained = p.read(SOURCE / "main.json")
    actor = learner.make_actor()
    vector = logic.np.load(SOURCE / "rescue_parameters.npy", allow_pickle=False)
    assert vector.shape == (11906,) and p.sha(vector.tobytes()) == trained["rescue_parameters_sha256"]
    params = learner.M.L.variables(actor)
    assert torch.from_numpy(vector).dtype == params[0].dtype
    panel.margin.copy_vector(torch, params, torch.from_numpy(vector))
    actor.requires_grad_(False)
    assert actor.phash() == trained["rescue"]["policy_sha256"] == auth["parent_policy_sha256"]
    earlier = p.read(PRIOR / "main_result.json")
    assert len(earlier["rows"][1::2]) == 4
    assert all(row["policy_sha256"] == actor.phash() and row["safe"] for row in earlier["rows"][1::2])
    for record in jobs["tasks"].values():
        p.checked(dict(path=record["job"]["exact_snapshot"], sha256=record["reset_snapshot_sha256"]))
    witness = dict(parent_policy_sha256=actor.phash(), sizing=sizing, factory=frozen.install(logic))
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    deadline = min(auth["stop_epoch"], time.time() + max(0, auth["main_limit_s"]-(time.monotonic()-started)))
    rows = []
    if audit:
        assert jobs == p.read(RUN / "INPUT_CONTRACT.json")
        assert witness == p.read(RUN / "PREFLIGHT.json")
    else:
        p.save(RUN / "INPUT_CONTRACT.json", jobs)
        p.save(RUN / "PREFLIGHT.json", witness)
        logic.Native.start(CPU-8, deadline)
    try:
        for i, task in enumerate(TASKS):
            check_resources()
            job = jobs["tasks"][task]["job"]
            if not audit:
                assert panel.collect(logic, actor, task, job, i, deadline, cancel=True,
                                     check_resources=check_resources, record_slot=SLOT) == "ZERO_STEP_PASS"
                panel.collect(logic, actor, task, job, i, deadline,
                              check_resources=check_resources, record_slot=SLOT)
            result = panel.read_episode(logic, actor, RUN / f"episode_{i:02d}.npz", task, job, record_slot=SLOT)
            rows.append(result)
            if not audit:
                p.save(RUN / f"completed_{i:02d}.json", result)
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()
    check_resources()
    selected = next((row["task"] for row in rows if not row["safe"]), None)
    physics = sum(row["physics"] for row in rows)
    assert len(rows) == auth["max_native"] == 2 and physics <= auth["max_physics"] == sum(CAPS)
    state = "NEW_SKILL_CANDIDATE_QUALIFIED" if selected is not None else "PARENT_ALREADY_SAFE_ON_BOTH"
    summary = dict(state=state, parent_policy_sha256=actor.phash(), rows=rows, selected_training_candidate=selected,
                   native_runs=2, native_physics_steps=physics, accounting_commands=6, optimizer_steps=0,
                   extra_audit_physics_steps=0, elapsed_seconds=time.monotonic()-started,
                   isolation_sampled_seconds=started-isolation)
    p.save(RUN / ("audit_result.json" if audit else "main_result.json"), summary)


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--audit", action="store_true")
    modes.add_argument("--capacity", action="store_true")
    args = parser.parse_args()
    if args.capacity:
        check_resources()
        print(json.dumps(capacity()[0], indent=2, allow_nan=False))
        check_resources()
    else:
        solve(args.audit)
