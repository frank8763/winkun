"""Qualify paired steering responses on one archived training-only old reset."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

import supervise_model_validation as supervisor
import t819_training_coverage as coverage
import t833_training_prefix_fork as fork
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded


DOC = coverage.DOC.with_name("t840_old_response_family")
RUN = coverage.RUN.with_name("t840_old_response_family")
PRIOR_DOC, PRIOR_RUN = coverage.paths(coverage.LABEL)
CUT = 95
TASK = coverage.TASK


def fixed_commands(original):
    output = {name: (original.astype(np.float64) + [0., sign * fork.DELTA]).clip(-1, 1).astype(np.float32)
              for name, sign in (("negative", -1), ("positive", 1))}
    matched = all(cmd[0] == original[0] and abs(abs(float(cmd[1]) - float(original[1])) - fork.DELTA) < 1e-6
                  for cmd in output.values())
    return output, matched


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Paired response qualification uses a frozen Actor")

    guard()
    assert sync.read(PRIOR_DOC / "EXECUTION.json")["audit_pass"]
    assert sync.read(PRIOR_DOC / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    control_row = sync.read(PRIOR_RUN / "main_result.json")["rows"][0]
    assert control_row["task"] == TASK and control_row["safe"] and control_row["model"] == "block-2"
    assert control_row["decisions"] == 2 * CUT + 1
    control = PRIOR_RUN / "episode_00.npz"
    assert sync.file_sha(control) == control_row["raw_sha256"]
    contract = sync.read(PRIOR_RUN / "INPUT_CONTRACT.json")
    assert tuple(contract["tasks"]) == (TASK,)
    job = contract["tasks"][TASK]["job"]
    assert job["case"]["step_cap"] * 2 == auth["max_physics"]
    assert sync.file_sha(Path(job["exact_snapshot"])) == auth["snapshot_sha256"]

    panel, logic, _, factory = coverage.study.modules()
    torch = logic.L.torch
    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
    _, actor, _ = coverage.load_source(logic.L, panel.P, "block-2")
    actor.requires_grad_(False)
    assert actor.phash() == auth["policy_sha256"] == control_row["policy_sha256"]
    original = panel.restore_record(logic, logic.load(control))
    assert int(original["native_counts"][:CUT].sum()) == 9500
    output, matched = fixed_commands(original["actions"][CUT])
    rows = {}
    comparable, different = 0, 0
    if matched:
        panel.OUT = logic.C.OUT = logic.C.DOC = RUN
        runtime = factory.install(logic)
        fork.CUT, fork.ADDED = CUT, TASK
        if audit:
            assert sync.read(RUN / "INPUT_CONTRACT.json") == contract
            assert sync.read(RUN / "RUNTIME_CONTRACT.json") == runtime
            logic.Native.start = logic.Native.collect = forbid
        else:
            panel.P.save(RUN / "INPUT_CONTRACT.json", contract)
            panel.P.save(RUN / "RUNTIME_CONTRACT.json", runtime)
            logic.Native.start(coverage.study.CPU - 8, deadline)
        actions = []
        try:
            if not audit:
                assert panel.collect(logic, actor, TASK, job, 0, deadline, cancel=True,
                                     check_resources=guard, record_slot=coverage.study.SLOT) == "ZERO_STEP_PASS"
            for name, command in output.items():
                guard()
                target = RUN / f"{name}.npz"
                if not audit:
                    fork.collect(logic, panel, actor, job, original, command, target, deadline)
                rows[name] = fork.verify(logic, panel, actor, job, original, command, target)
                actions.append(logic.load(target)["actions"][CUT + 1:])
                if not audit:
                    panel.P.save(RUN / f"completed_{name}.json", rows[name])
        finally:
            if not audit:
                assert logic.Native.close() == os.getpid()
        comparable = min(map(len, actions))
        different = int(np.any(actions[0][:comparable].view(np.uint32) !=
                               actions[1][:comparable].view(np.uint32), axis=1).sum())

    physics = sum(row["physics"] for row in rows.values())
    return dict(state="FIXED_OLD_RESPONSE_PAIR_COMPLETE" if matched else "COMMANDS_NOT_MATCHED",
                rows=rows, commands={name: cmd.tolist() for name, cmd in output.items()},
                cut_decision=CUT, paired_autonomous_rows=comparable, different_autonomous_rows=different,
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
