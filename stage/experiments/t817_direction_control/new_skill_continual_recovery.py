"""Cold-audit the interrupted first round and complete only its two new-task evaluations."""

import argparse
import json
import os
import time

from g_seed0_pressure import CPU, check_resources, modules
from new_skill_continual_round import ARMS, NEW, SLOT, paths, solve
from new_skill_update_preflight import primitive


PRIOR_DOC, PRIOR_RUN = paths(1)
DOC = PRIOR_DOC / "recovery"
RUN = PRIOR_RUN.with_name(PRIOR_RUN.name + "_recovery")
AFTER_RESOURCE_CHECK = os.environ.get("STAGE_CONTINUAL_RECOVERY_AFTER_CHECK") == "1"
if AFTER_RESOURCE_CHECK:
    DOC = DOC / "after_resource_check"
    RUN = RUN.with_name(RUN.name + "_after_resource_check")
FROZEN_COMPLETION = os.environ.get("STAGE_CONTINUAL_FROZEN_COMPLETION") == "1"
if FROZEN_COMPLETION:
    assert not AFTER_RESOURCE_CHECK
    DOC = PRIOR_DOC / "frozen_completion"
    RUN = PRIOR_RUN.with_name(PRIOR_RUN.name + "_frozen_completion")


def recover(audit):
    isolation = time.monotonic()
    while time.monotonic()-isolation < 30:
        check_resources()
        time.sleep(0.5)
    started = time.monotonic()
    assert json.loads((PRIOR_DOC/"BACKUP_READBACK_RECEIPT.json").read_text())["state"] == (
        "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED")
    if FROZEN_COMPLETION:
        cold = PRIOR_RUN.with_name(PRIOR_RUN.name + "_cold_comparison")
        prefix = json.loads((cold/"COLD_COMPARISON.json").read_text())
        assert prefix["state"] == "TRAINING_AND_OLD_PREFIX_COMPARED"
        for checkpoint in prefix["checkpoints"].values():
            for component, comparison in checkpoint["component_differences"].items():
                assert comparison["max_numeric_abs_diff"] <= 1e-12
                assert comparison["nonnumeric_differences"] == (component == "policy_hash")
    elif audit:
        prefix = json.loads((RUN/"COLD_PREFIX_AUDIT.json").read_text())
    else:
        prefix = solve(1, True, prefix=True)
        with (RUN/"COLD_PREFIX_AUDIT.json").open("x") as f:
            json.dump(prefix, f, indent=2, allow_nan=False, default=primitive)
            f.write("\n")
    assert len(prefix["rows"]) == 12
    panel, logic, _, factory = modules()
    p, learner = panel.P, logic.L
    torch = learner.torch
    auth = p.read(DOC/"AUTHORIZATION.json")
    assert p.read(PRIOR_RUN/"PROGRESS.json")["state"] == "INCOMPLETE"
    inputs = p.read(PRIOR_RUN/"INPUT_CONTRACT.json")["tasks"]
    jobs = {"tasks": {NEW: inputs[NEW]}}
    job = inputs[NEW]["job"]
    actors = {}
    for name in ARMS:
        row = prefix["checkpoints"][name]
        file = p.checked(dict(path=str(PRIOR_RUN/f"{name}.pt"), sha256=row["file_sha256"]))
        saved = torch.load(file, map_location="cpu", weights_only=True)
        assert learner.M.digest(saved) == row["state_sha256"]
        actor = learner.make_actor()
        learner.set_adapters(actor, saved["adapters"])
        assert actor.phash() == row["policy_sha256"]
        actor.requires_grad_(False)
        actors[name] = actor
    record = p.checked(dict(path=str(PRIOR_RUN/"partial_12.npz"), sha256=prefix["partial"]["raw_sha256"]))
    partial = panel.restore_record(logic, logic.load(record))
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    deadline = min(auth["stop_epoch"], time.time()+max(0, auth["main_limit_s"]-(time.monotonic()-started)))
    witness = factory.install(logic)
    if audit:
        assert jobs == p.read(RUN/"INPUT_CONTRACT.json") and witness == p.read(RUN/"FROZEN_FACTORY.json")
    else:
        p.save(RUN/"INPUT_CONTRACT.json", jobs)
        p.save(RUN/"FROZEN_FACTORY.json", witness)
        logic.Native.start(CPU-8, deadline)
    rows = []
    try:
        if not audit:
            assert panel.collect(logic, actors["U"], NEW, job, 0, deadline, cancel=True,
                                 check_resources=check_resources, record_slot=SLOT) == "ZERO_STEP_PASS"
        for i, name in enumerate(ARMS):
            check_resources()
            actor = actors[name]
            if not audit:
                panel.collect(logic, actor, NEW, job, i, deadline, check_resources=check_resources, record_slot=SLOT)
            path = RUN/f"episode_{i:02d}.npz"
            row = panel.read_episode(logic, actor, path, NEW, job, record_slot=SLOT)
            if name == "U":
                full = panel.restore_record(logic, logic.load(path))
                n = prefix["partial"]["rows"]
                for field in ("states", "actions", "next_poses", "counts", "hidden_before", "hold_sha256", "logp"):
                    assert partial[field].tobytes() == full[field][:n].tobytes(), field
            rows.append(dict(row, arm=name, policy_sha256=actor.phash(), seed=None))
            if not audit:
                p.save(RUN/f"completed_{i:02d}.json", rows[-1])
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()
    verdicts = {row["arm"]: dict(prefix["verdicts"][row["arm"]], new_acquired=row["safe"]) for row in rows}
    added = sum(row["physics"] for row in rows)
    total = added+prefix["native_physics_steps"]+prefix["partial"]["steps"]
    assert len(rows) == 2 and added <= auth["max_physics"] and total <= auth["total_round_physics"]
    check_resources()
    return dict(state="CONTINUAL_ROUND_COMPLETE", round=1, verdicts=verdicts, rows=prefix["rows"]+rows,
        checkpoints=prefix["checkpoints"], traces=prefix["traces"], prefix_partial=prefix["partial"],
        prefix_commands_match=True, native_runs=2, native_physics_steps=added, accounting_commands=5,
        full_round_completed_native=14, full_round_attempts=15, full_round_physics=total,
        full_round_accounting_commands=23, optimizer_steps=0,
        actor_optimizer_steps=prefix["actor_optimizer_steps"], value_optimizer_steps=prefix["value_optimizer_steps"],
        cold_prefix_actor_replay_steps=0 if FROZEN_COMPLETION else prefix["actor_optimizer_steps"],
        cold_prefix_value_replay_steps=0 if FROZEN_COMPLETION else prefix["value_optimizer_steps"], extra_audit_physics_steps=0,
        elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=started-isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    audit = parser.parse_args().audit
    result = recover(audit)
    with (RUN/("audit_result.json" if audit else "main_result.json")).open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False, default=primitive)
        f.write("\n")
