"""Run two locked single-hold interventions on the archived seed-2 training failure."""

import argparse
import json
from pathlib import Path
import sys
import time

from preflight import ROOT, CPU
import resource_isolation


sys.path.insert(0, str(ROOT / "stage/experiments/t792_paired_noise"))
import seed3_branch as branch


RUN = ROOT / "stage/runs/t817_direction_control/seed2_training_fork"
DOC = ROOT / "stage/docs/day_20261205/t817_direction_control/seed2_training_fork"
ARCHIVE = DOC.parent / "ARCHIVE_AUDIT.json"
PARENT = ROOT / "stage/runs/t792_paired_noise_remaining_seeds_final/episode_02.npz"
PARENT_SHA = "05bc1ad73e8fb68cb2eb468852dffb97b3759e0968ba736a9cedaae8bae9a2e1"
SEED = [66920261120, 2]
CUT = 20
ARMS = ("t501_same_history", "seed3_command_delta")


def check_resources():
    resource_isolation.require_available()
    assert branch.os.sched_getaffinity(0) == {CPU}


def transfer_reference(reference, command, torch):
    """Keep the reference's causal recurrence and change only the readout at the cut."""
    original_step = reference.step

    def step(observation, hidden):
        executed, *rest = original_step(observation, hidden)
        if len(reference.tape) == CUT + 1:
            executed = torch.from_numpy(command.copy()).view_as(executed)
        return (executed, *rest)

    reference.step = step
    return reference


def prepare(logic):
    p, np, learner = branch.P, logic.np, logic.L
    design = p.read(p.MANIFEST)
    assert p.sha(p.MANIFEST.read_bytes()) == p.MANIFEST_SHA
    assert design["id"] == design["job"]["id"] == p.TASK == "dev_task6_20"
    assert design["job"]["case"]["step_cap"] == 23334 and design["sigma"] == [.05, .05]
    parent = logic.load(p.checked({"path": str(PARENT.relative_to(ROOT)), "sha256": PARENT_SHA}))
    assert parent["task"].item() == p.TASK and parent["seed"].tolist() == SEED
    assert int(parent["native_counts"].sum()) == 13189
    assert parent["end_flags"][-1].tolist() == [1, 0, 0]
    assert int(parent["native_counts"][:CUT].sum()) == CUT * 100
    logic.record_audit.structure(parent)
    p.checked(design["t501_behavior_model"])
    checkpoint = learner.torch.load(p.checked(design["candidate"]), map_location="cpu", weights_only=False)
    assert checkpoint["base"] == logic.C.LOCK
    candidate = learner.make_actor()
    learner.set_adapters(candidate, checkpoint["adapters"])
    assert candidate.phash() == checkpoint["policy_hash"] == parent["policy"].item()
    logic.record_audit.causal(parent, candidate, learner.torch)
    reference = learner.make_actor()
    assert reference.phash() == design["t501_behavior_policy_hash"]
    commands = branch.same_history(logic, parent, reference, candidate)
    assert logic.same(commands["candidate_command"], parent["actions"][CUT])
    assert logic.same(commands["candidate_hidden_before"], parent["hidden_before"][CUT])
    assert logic.same(commands["innovation"], parent["innovations"][CUT])
    row, = [r for r in p.read(ARCHIVE)["forks"] if r["seed"] == 3]
    assert row["first_fork_decision_zero_based"] == CUT
    assert row["baseline_terminal"]["collision"] and row["fork_terminal"]["success"]
    assert row["byte_identical_repeat_each_arm"]
    old = commands["candidate_command"]
    delta = np.asarray(row["actual_command_delta_drive_steer"], dtype="f8")
    transferred = (old.astype("f8") + delta).clip(-1, 1).astype("f4")
    references = (reference, transfer_reference(learner.make_actor(), transferred, learner.torch))
    proposals = (commands, branch.same_history(logic, parent, references[1], candidate))
    contract_inputs = dict(job=design["job"], initial_contract=design["initial_contract"],
                           reset_snapshot=design["reset_snapshot"])
    contract = branch.setup_contract(logic, contract_inputs)
    return candidate, checkpoint["adapters"], parent, references, proposals, contract


def solve(audit, repair):
    check_resources()
    isolation_start = time.monotonic()
    while time.monotonic() - isolation_start < 30:
        time.sleep(1)
        check_resources()
    started = time.monotonic()
    branch.OUT = RUN
    branch.SEED = SEED
    branch.CUT = CUT
    branch.PREFIX_STEPS = CUT * 100
    p = branch.P
    auth = p.read(DOC / "AUTHORIZATION.json")
    logic = branch.R.load_logic()
    if repair:
        import frozen_native_setup

        factory = frozen_native_setup.install(logic)
        if audit:
            assert factory == p.read(RUN / "NATIVE_CONFIGURATION.json")
        else:
            p.save(RUN / "NATIVE_CONFIGURATION.json", factory)
        original_preflight = ROOT / "stage/runs/t817_direction_control/seed2_training_fork/COMMAND_PREFLIGHT.json"
    candidate, weights, parent, references, proposals, contract = prepare(logic)
    distinct = len({parent["actions"][CUT].tobytes(),
                    *(q["reference_command"].tobytes() for q in proposals)}) == 3
    sizes = [branch.sizing(logic, parent, q) for q in proposals]
    preflight = dict(
        task=p.TASK, seed=SEED, fork_index=CUT, matching_prefix_physics=CUT * 100,
        original_command=parent["actions"][CUT].tolist(), possibly_replaced_commands={
            name: q["reference_command"].tolist() for name, q in zip(ARMS, proposals, strict=True)
        }, all_commands_distinct=distinct, slot_fixture_sizes=sizes,
    )
    if repair:
        assert preflight == p.read(original_preflight)
    end = min(auth["stop_epoch"], time.time() + max(0., auth["main_limit_s"] - (time.monotonic() - started)))

    class Clock:
        def time(self):
            now = time.time()
            if now >= end:
                raise TimeoutError("Training-fork main work cutoff")
            return now

    if audit:
        assert preflight == p.read(RUN / "COMMAND_PREFLIGHT.json")
    else:
        p.save(RUN / "COMMAND_PREFLIGHT.json", preflight)
    out = dict(state="NO_DISTINCT_COMMANDS", preflight=preflight, branches={}, replay=None,
               new_native_runs=0, native_physics_steps=0, accounting_commands=0,
               additional_audit_physics_steps=0, optimizer_steps=0)
    started_native = False
    if distinct:
        try:
            if audit:
                assert contract == p.read(RUN / "INPUT_CONTRACT.json")
                assert p.read(RUN / "RESET_PREFLIGHT.json") == {"state": "PASS", "physics": 0}
            else:
                p.save(RUN / "INPUT_CONTRACT.json", contract)
                logic.Native.start(CPU - 8, end)
                started_native = True
                check_resources()
                assert logic.Native.collect(0, weights, True) == "ZERO_STEP_PASS"
                p.save(RUN / "RESET_PREFLIGHT.json", {"state": "PASS", "physics": 0})
            records = []
            for index, name in enumerate(ARMS):
                check_resources()
                entry = (branch.collect(logic, index, references[index], weights, parent, proposals[index], Clock())
                         if started_native else logic.load(RUN / f"branch_{index}.npz"))
                records.append(entry)
                out["branches"][name] = branch.independently_check(logic, entry, parent, references[index], candidate)
            assert logic.same(records[0]["fork_integration"], records[1]["fork_integration"])
            out["state"] = "TWO_BRANCHES_NO_SAFE_GOAL"
            out["native_physics_steps"] = sum(q["physics"] for q in out["branches"].values())
            out["new_native_runs"] = len(records)
            winner = next((i for i, name in enumerate(ARMS) if out["branches"][name]["safe"]), None)
            if winner is not None:
                check_resources()
                again = (branch.collect(logic, 2, references[winner], weights, parent, proposals[winner], Clock())
                         if started_native else logic.load(RUN / "branch_2.npz"))
                score = branch.independently_check(logic, again, parent, references[winner], candidate)
                exact = again.keys() == records[winner].keys() and all(
                    logic.same(again[key], value) for key, value in records[winner].items()
                )
                out["replay"] = dict(arm=ARMS[winner], exact=exact, **score)
                out["state"] = "QUALIFIED_TRAINING_FORK" if exact and score["safe"] else "UNCONFIRMED_TRAINING_FORK"
                out["native_physics_steps"] += score["physics"]
                out["new_native_runs"] += 1
            out["accounting_commands"] = 3 + out["new_native_runs"]
        finally:
            if started_native:
                assert logic.Native.close() == branch.os.getpid()
    assert out["new_native_runs"] <= auth["max_native"] and out["native_physics_steps"] <= auth["max_physics"]
    assert out["accounting_commands"] <= auth["max_commands"]
    check_resources()
    out.update(elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=started-isolation_start)
    return out


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--audit", action="store_true")
    options.add_argument("--repair", action="store_true")
    arguments = options.parse_args()
    if arguments.repair:
        RUN = RUN.with_name("seed2_training_fork_runtime_repair")
        DOC = DOC / "runtime_repair"
    print(json.dumps(solve(arguments.audit, arguments.repair), indent=2, allow_nan=False))
