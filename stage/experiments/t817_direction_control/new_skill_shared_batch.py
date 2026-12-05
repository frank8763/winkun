"""Collect the single common on-policy batch after deterministic qualification."""

import argparse
import os
import time

from g_seed0_pressure import CPU, ROOT, SOURCE, check_resources, modules
from independent_stress_batch import checkpoint, evidence
from new_skill_qualification import DOC as QUALIFICATION_DOC, RUN as QUALIFICATION_RUN, no_learning


DOC = QUALIFICATION_DOC.with_name("new_skill_shared_batch")
RUN = QUALIFICATION_RUN.with_name("new_skill_shared_batch")
TASK = "t502_field_sector0_offset1"
SEEDS = (2026120501, 2026120502, 2026120503, 2026120504)
SLOT = 768 * 1024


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
    assert auth["seeds"] == list(SEEDS)
    qualification = p.read(QUALIFICATION_RUN / "main_result.json")
    assert qualification["state"] == "NEW_SKILL_CANDIDATE_QUALIFIED"
    assert qualification["selected_training_candidate"] == TASK
    selected = next(row for row in qualification["rows"] if row["task"] == TASK)
    assert not selected["safe"] and selected["timeout"] and not selected["collision"]
    assert p.read(QUALIFICATION_RUN / "PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert p.read(QUALIFICATION_DOC / "BACKUP_READBACK_RECEIPT.json")["state"] == (
        "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED")
    state = checkpoint(logic, evidence(p), p)
    actor, value, _, _ = learner.make()
    vector = logic.np.load(SOURCE / "rescue_parameters.npy", allow_pickle=False)
    published = p.read(SOURCE / "main.json")
    assert vector.shape == (11906,) and p.sha(vector.tobytes()) == published["rescue_parameters_sha256"]
    params = learner.M.L.variables(actor)
    assert torch.from_numpy(vector).dtype == params[0].dtype
    panel.margin.copy_vector(torch, params, torch.from_numpy(vector))
    actor.requires_grad_(False)
    value.load_state_dict(state["value"])
    value.requires_grad_(False)
    actor_hash = actor.phash()
    assert actor_hash == published["rescue"]["policy_sha256"] == qualification["parent_policy_sha256"]
    jobs = {"tasks": {TASK: p.read(QUALIFICATION_RUN / "INPUT_CONTRACT.json")["tasks"][TASK]}}
    record_contract = jobs["tasks"][TASK]
    job = record_contract["job"]
    assert job["case"]["step_cap"] == 34697
    p.checked(dict(path=job["exact_snapshot"], sha256=record_contract["reset_snapshot_sha256"]))
    size = p.read(QUALIFICATION_DOC / "CAPACITY.json")["sizing"][TASK]["padded_record_bytes"]
    assert size < SLOT and SLOT*len(SEEDS) < auth["run_bytes_max"]
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    witness = dict(parent_policy_sha256=actor_hash, parent_value_sha256=learner.M.digest(state["value"]),
                   parent_actor_adam_sha256=learner.M.digest(state["actor_opt"]),
                   parent_value_adam_sha256=learner.M.digest(state["value_opt"]), factory=frozen.install(logic),
                   pooled_training_only=True, batch_seeds=list(SEEDS), padded_record_bytes=size)
    deadline = min(auth["stop_epoch"], time.time() + max(0, auth["main_limit_s"]-(time.monotonic()-started)))
    rows, records = [], []
    if audit:
        assert witness == p.read(RUN / "PREFLIGHT.json")
        assert jobs == p.read(RUN / "INPUT_CONTRACT.json")
    else:
        p.save(RUN / "PREFLIGHT.json", witness)
        p.save(RUN / "INPUT_CONTRACT.json", jobs)
        logic.Native.start(CPU-8, deadline)
    try:
        if not audit:
            assert panel.collect(logic, actor, TASK, job, 0, deadline, cancel=True,
                                 check_resources=check_resources, record_slot=SLOT) == "ZERO_STEP_PASS"
        for i, seed in enumerate(SEEDS):
            check_resources()
            if not audit:
                panel.collect(logic, actor, TASK, job, i, deadline, check_resources=check_resources,
                              record_slot=SLOT, policy_seed=seed)
            path = RUN / f"episode_{i:02d}.npz"
            outcome = panel.read_episode(logic, actor, path, TASK, job, record_slot=SLOT, policy_seed=seed)
            rows.append(dict(outcome, seed=seed, policy_sha256=actor_hash))
            records.append(panel.restore_record(logic, logic.load(path)))
            if not audit:
                p.save(RUN / f"completed_{i:02d}.json", rows[-1])
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()
    groups = panel.E.common_batch(learner, actor, value, records, rows)
    with torch.no_grad():
        advantages = [item[-1] for item in groups]
        ratio_delta = max(float((torch.exp(learner.density(learner.M.location(actor, features), raw) - old)-1).abs().max())
                          for features, raw, old, _, _ in groups)
        assert ratio_delta < 1e-10
        assert all(torch.isfinite(item).all().item() for item in advantages)
        advantage_range = [min(float(item.min()) for item in advantages), max(float(item.max()) for item in advantages)]
    succeeded = sum(row["safe"] for row in rows)
    physics = sum(row["physics"] for row in rows)
    assert len(rows) == auth["max_native"] == 4 and physics <= auth["max_physics"] == 138788
    check_resources()
    summary = dict(state="SHARED_BATCH_HAS_SAFE_EXPERIENCE" if succeeded else "SHARED_BATCH_NO_SAFE_EXPERIENCE",
                   safe=succeeded, actor_policy_sha256=actor_hash, rows=rows, advantage_range=advantage_range,
                   behavior_ratio_max_abs_from_one=ratio_delta, advantages_sha256=learner.M.digest(advantages),
                   native_runs=len(rows), native_physics_steps=physics, accounting_commands=7, optimizer_steps=0,
                   extra_audit_physics_steps=0, elapsed_seconds=time.monotonic()-started,
                   isolation_sampled_seconds=started-isolation)
    p.save(RUN / ("audit_result.json" if audit else "main_result.json"), summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    solve(parser.parse_args().audit)
