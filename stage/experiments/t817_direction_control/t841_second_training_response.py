"""Qualify paired responses on a distinct, previously mastered training root."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np

import supervise_model_validation as supervisor
import t838_common_u_entry_recovery as source
import t840_old_response_entry_recovery as first
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded


DOC = first.original.DOC.with_name("t841_second_training_response")
RUN = first.original.RUN.with_name("t841_second_training_response")
CUT = 66
TASK = source.original.prior.TASK
fork = first.original.fork


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Training response qualification permits only a frozen Actor")

    guard()
    for path in (source.DOC, first.DOC):
        assert sync.read(path / "EXECUTION.json")["audit_pass"]
        assert sync.read(path / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    row = sync.read(source.RUN / "main_result.json")["row"]
    reference = source.RUN / "episode_00.npz"
    assert row["task"] == TASK and row["safe"] and row["decisions"] == 2 * CUT + 1
    assert sync.file_sha(reference) == row["raw_sha256"]
    job = sync.read(source.RUN / "INPUT_CONTRACT.json")
    assert job["id"] == TASK and job["case"]["step_cap"] * 2 == auth["max_physics"]
    contract = dict(tasks={TASK: dict(job=job)})

    panel, logic, _, factory = first.original.coverage.study.modules()
    torch = logic.L.torch
    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
    _, actor, _ = first.original.coverage.load_source(logic.L, panel.P, "block-2")
    actor.requires_grad_(False)
    old = logic.load(first.original.PRIOR_RUN / "episode_00.npz")
    original = panel.restore_record(logic, logic.load(reference))
    assert actor.phash() == auth["policy_sha256"] == old["policy"].item() == original["policy"].item()
    assert not np.array_equal(old["initial"], original["initial"])
    separation = min(math.dist(a, b) for a in (old["poses"][0, :2], old["goal"])
                     for b in (original["poses"][0, :2], original["goal"]))
    assert separation > 3.8
    assert int(original["native_counts"][:CUT].sum()) == 6600
    output, matched = first.original.fixed_commands(original["actions"][CUT])
    rows = {}
    comparable, different = 0, 0
    if matched:
        panel.OUT = logic.C.OUT = logic.C.DOC = RUN
        runtime = factory.install(logic)
        assert runtime == sync.read(source.RUN / "RUNTIME_CONTRACT.json")
        fork.CUT, fork.ADDED = CUT, TASK
        if audit:
            assert sync.read(RUN / "INPUT_CONTRACT.json") == contract
            assert sync.read(RUN / "RUNTIME_CONTRACT.json") == runtime
            logic.Native.start = logic.Native.collect = forbid
        else:
            panel.P.save(RUN / "INPUT_CONTRACT.json", contract)
            panel.P.save(RUN / "RUNTIME_CONTRACT.json", runtime)
            logic.Native.start(first.original.coverage.study.CPU - 8, deadline)
        commands = []
        try:
            if not audit:
                assert panel.collect(logic, actor, TASK, job, 0, deadline, cancel=True,
                                     check_resources=guard, record_slot=first.original.coverage.study.SLOT) == "ZERO_STEP_PASS"
            for name, command in output.items():
                guard()
                target = RUN / f"{name}.npz"
                if not audit:
                    first.collect_with_default(logic, panel, actor, job, original, command, target, deadline)
                rows[name] = fork.verify(logic, panel, actor, job, original, command, target)
                commands.append(logic.load(target)["actions"][CUT + 1:])
                if not audit:
                    panel.P.save(RUN / f"completed_{name}.json", rows[name])
        finally:
            if not audit:
                assert logic.Native.close() == os.getpid()
        comparable = min(map(len, commands))
        different = int(np.any(commands[0][:comparable].view(np.uint32) !=
                               commands[1][:comparable].view(np.uint32), axis=1).sum())

    physics = sum(row["physics"] for row in rows.values())
    return dict(state="SECOND_TRAINING_RESPONSE_PAIR_COMPLETE" if matched else "COMMANDS_NOT_MATCHED",
                rows=rows, commands={name: cmd.tolist() for name, cmd in output.items()},
                cut_decision=CUT, paired_autonomous_rows=comparable, different_autonomous_rows=different,
                training_endpoint_separation_m=separation,
                family_qualified=bool(different and rows and all(row["safe"] for row in rows.values())),
                native_physics_steps=physics, optimizer_steps=0,
                duration_contract=dict(native=len(rows), physics=physics, commands=len(rows) + 3 if matched else 0),
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth, args.audit)
        role = "audit" if args.audit else "main"
        with (RUN / f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
