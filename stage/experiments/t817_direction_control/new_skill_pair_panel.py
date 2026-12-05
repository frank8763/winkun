"""Evaluate the two distinct frozen first-batch policies on three locked starts."""

import argparse
import os
import time

from g_seed0_pressure import CPU, PRIOR, check_resources, modules
from new_skill_pair_checkpoints import ARMS, DOC as CHECKPOINT_DOC, RUN as CHECKPOINT_RUN
from new_skill_qualification import DOC as QUAL_DOC, RUN as QUAL_RUN, no_learning


DOC = CHECKPOINT_DOC / "native"
RUN = CHECKPOINT_RUN.with_name("new_skill_pair_panel")
OLD = ("dev_task6_21", "hold_task6_06")
NEW = "t502_field_sector0_offset1"
TASKS = OLD + (NEW,)
CAPS = (23334, 23334, 34697)
SLOT = 768 * 1024


def solve(audit):
    isolation = time.monotonic()
    while time.monotonic() - isolation < 30:
        check_resources()
        time.sleep(0.5)
    started = time.monotonic()
    panel, logic, _, factory = modules()
    p, learner = panel.P, logic.L
    torch = learner.torch
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = no_learning
    auth = p.read(DOC / "AUTHORIZATION.json")
    recon = p.read(CHECKPOINT_RUN / "main_result.json")
    assert recon["state"] == "SAVED_PAIR_MATCHES_PRIOR_TRACE"
    assert p.read(CHECKPOINT_RUN / "PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert p.read(CHECKPOINT_DOC / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    assert len(set(recon["final_policy_sha256"].values())) == 2
    actors = {}
    for arm in ARMS:
        path = p.checked(dict(path=str(CHECKPOINT_RUN / f"{arm}.npy"),
                              sha256=recon["parameter_files_sha256"][arm]))
        actor = learner.make_actor()
        params = learner.M.L.variables(actor)
        vector = torch.from_numpy(logic.np.load(path, allow_pickle=False))
        assert vector.shape == (11906,) and vector.dtype == params[0].dtype
        panel.margin.copy_vector(torch, params, vector)
        actor.requires_grad_(False)
        assert actor.phash() == recon["final_policy_sha256"][arm] == auth["policy_sha256"][arm]
        actors[arm] = actor
    assert p.read(PRIOR / "PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    old_contract = p.read(PRIOR / "INPUT_CONTRACT.json")["tasks"]
    ref_old = p.read(PRIOR / "main_result.json")["rows"][1:4:2]
    assert tuple(row["task"] for row in ref_old) == OLD and all(row["safe"] for row in ref_old)
    assert p.read(QUAL_RUN / "PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert p.read(QUAL_DOC / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    pre_new = p.read(QUAL_RUN / "main_result.json")
    assert pre_new["selected_training_candidate"] == NEW
    assert {row["policy_sha256"] for row in ref_old} == {pre_new["parent_policy_sha256"]}
    ref_new = next(row for row in pre_new["rows"] if row["task"] == NEW)
    assert not ref_new["safe"] and ref_new["timeout"]
    new_contract = p.read(QUAL_RUN / "INPUT_CONTRACT.json")["tasks"][NEW]
    jobs = dict(tasks={task: old_contract[task] for task in OLD})
    jobs["tasks"][NEW] = new_contract
    assert tuple(jobs["tasks"]) == TASKS
    for task, cap in zip(TASKS, CAPS, strict=True):
        entry = jobs["tasks"][task]
        assert entry["job"]["case"]["step_cap"] == cap
        p.checked(dict(path=entry["job"]["exact_snapshot"], sha256=entry["reset_snapshot_sha256"]))
    short = p.read(QUAL_DOC / "CAPACITY.json")["sizing"][NEW]["padded_record_bytes"]
    old = panel.capacity(logic)["worst_record_bytes"]
    assert max(short, old) < SLOT
    witness = dict(policy_sha256={name: actor.phash() for name, actor in actors.items()},
                   padded_bytes_max=max(short, old), slot_bytes=SLOT, factory=factory.install(logic))
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    deadline = min(auth["stop_epoch"], time.time() + max(0, auth["main_limit_s"]-(time.monotonic()-started)))
    rows = []
    if audit:
        assert witness == p.read(RUN / "PREFLIGHT.json")
        assert jobs == p.read(RUN / "INPUT_CONTRACT.json")
    else:
        p.save(RUN / "PREFLIGHT.json", witness)
        p.save(RUN / "INPUT_CONTRACT.json", jobs)
        logic.Native.start(CPU-8, deadline)
    try:
        for task in TASKS:
            check_resources()
            job = jobs["tasks"][task]["job"]
            if not audit:
                assert panel.collect(logic, actors[ARMS[0]], task, job, 0, deadline, cancel=True,
                                     check_resources=check_resources, record_slot=SLOT) == "ZERO_STEP_PASS"
            for arm in ARMS:
                i = len(rows)
                if not audit:
                    panel.collect(logic, actors[arm], task, job, i, deadline,
                                  check_resources=check_resources, record_slot=SLOT)
                result = panel.read_episode(logic, actors[arm], RUN / f"episode_{i:02d}.npz", task, job,
                                            record_slot=SLOT)
                rows.append(dict(result, arm=arm, policy_sha256=actors[arm].phash()))
                if not audit:
                    p.save(RUN / f"completed_{i:02d}.json", rows[-1])
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()
    actual = sum(row["physics"] for row in rows)
    assert len(rows) == auth["max_native"] == 6 and actual <= auth["max_physics"] == 2*sum(CAPS)
    arms = {}
    for arm in ARMS:
        old_lost = [row["task"] for row in rows if row["task"] in OLD and row["arm"] == arm and not row["safe"]]
        new = next(row for row in rows if row["task"] == NEW and row["arm"] == arm)
        arms[arm] = dict(old_retained=len(OLD)-len(old_lost), old_lost=old_lost, new_acquired=new["safe"])
    check_resources()
    result = dict(state="TWO_ARM_PAIRED_DEVELOPMENT_COMPLETE", arms=arms, rows=rows,
        old_fewer_losses=len(arms["U"]["old_lost"])-len(arms["command_only"]["old_lost"]),
        parent_policy_sha256=pre_new["parent_policy_sha256"],
        native_runs=len(rows), native_physics_steps=actual, accounting_commands=len(rows)+len(TASKS)+2,
        extra_audit_physics_steps=0, optimizer_steps=0, elapsed_seconds=time.monotonic()-started,
        isolation_sampled_seconds=started-isolation)
    assert result["accounting_commands"] == auth["max_commands"] == 11
    p.save(RUN / ("audit_result.json" if audit else "main_result.json"), result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    solve(parser.parse_args().audit)
