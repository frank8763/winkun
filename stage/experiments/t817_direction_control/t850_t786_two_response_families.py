"""Qualify two training response families under the same frozen T786."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np

import supervise_model_validation as supervisor
import t837_deterministic_donor_goal as short
import t840_old_response_entry_recovery as adapter
import t847_t786_old_training_nominal as old
import t849_t792_saved_recovery_provenance as provenance
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded


DOC = old.DOC.with_name("t850_t786_two_response_families")
RUN = old.RUN.with_name("t850_t786_two_response_families")
FAMILIES = (("old", old.TASK, old.DOC, old.RUN, 187, 93),
            ("short", short.TASK, short.DOC, short.RUN, 132, 65))
fork = adapter.original.fork


def source(spec):
    name, task, doc, run, decisions, cut = spec
    assert sync.read(doc / "EXECUTION.json")["audit_pass"]
    assert sync.read(doc / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    out = sync.read(run / "main_result.json")["row"]
    assert out["task"] == task and out["safe"] and out["decisions"] == decisions
    assert cut == (decisions - 1) // 2
    reference = run / "episode_00.npz"
    assert sync.file_sha(reference) == out["raw_sha256"]
    contract = sync.read(run / "INPUT_CONTRACT.json")
    job = contract["tasks"][task]["job"] if "tasks" in contract else contract
    assert job["id"] == task
    return name, task, reference, job, cut


def response_measure(traces, cut):
    first, second = traces
    start = cut + 1
    stop = min(len(first["actions"]), len(second["actions"]))
    a_times, b_times = (np.r_[0, d["native_counts"].astype(np.int64).cumsum()[:-1]] for d in traces)
    assert np.array_equal(a_times[start:stop], b_times[start:stop])
    if stop <= start:
        return 0, 0
    a = first["actions"][start:stop].view(np.uint32)
    b = second["actions"][start:stop].view(np.uint32)
    return stop - start, int(np.any(a != b, axis=1).sum())


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("T850 permits no optimizer and no audit physics")

    guard()
    assert sync.read(provenance.DOC / "EXECUTION.json")["audit_pass"]
    assert sync.read(provenance.DOC / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    assert sync.read(provenance.RUN / "main_result.json")["saved_development_joint_recovery"]
    sources = [source(spec) for spec in FAMILIES]
    contract = dict(tasks={task: dict(job=job) for _, task, _, job, _ in sources})
    assert 2 * sum(job["case"]["step_cap"] for _, _, _, job, _ in sources) == auth["max_physics"]
    study = short.study
    panel, logic, _, factory = study.modules()
    learner = logic.L
    torch = learner.torch
    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
    checkpoint = short.donor.DONOR
    assert sync.file_sha(checkpoint) == auth["checkpoint_sha256"]
    stored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert learner.M.digest(stored) == auth["checkpoint_state_sha256"]
    actor = learner.make_actor()
    learner.set_adapters(actor, stored["adapters"])
    actor.requires_grad_(False)
    assert actor.phash() == auth["policy_sha256"]

    nominal = [panel.restore_record(logic, logic.load(path)) for _, _, path, _, _ in sources]
    assert all(raw["policy"].item() == actor.phash() and not raw["stochastic"].any() and not raw["ownership"].any()
               for raw in nominal)
    assert not np.array_equal(nominal[0]["initial"], nominal[1]["initial"])
    separation = min(math.dist(a, b) for a in (nominal[0]["poses"][0, :2], nominal[0]["goal"])
                     for b in (nominal[1]["poses"][0, :2], nominal[1]["goal"]))
    assert separation > 3.8
    planned = []
    for (_, task, _, job, cut), raw in zip(sources, nominal, strict=True):
        assert int(raw["native_counts"][:cut].sum()) == cut * 100
        commands, matched = adapter.original.fixed_commands(raw["actions"][cut])
        planned.append((task, job, cut, raw, commands, matched))

    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    sampling = not audit and any(family[-1] for family in planned)
    if audit:
        assert sync.read(RUN / "INPUT_CONTRACT.json") == contract
        assert sync.read(RUN / "RUNTIME_CONTRACT.json") == runtime
        logic.Native.start = logic.Native.collect = forbid
    else:
        panel.P.save(RUN / "INPUT_CONTRACT.json", contract)
        panel.P.save(RUN / "RUNTIME_CONTRACT.json", runtime)
        if sampling:
            logic.Native.start(study.CPU - 8, deadline)

    families = []
    try:
        for (name, *_), (task, job, cut, raw, commands, matched) in zip(sources, planned, strict=True):
            rows, traces = {}, []
            pairs, different = 0, 0
            if matched:
                fork.CUT, fork.ADDED = cut, task
                if not audit:
                    assert panel.collect(logic, actor, task, job, 0, deadline, cancel=True,
                                         check_resources=guard, record_slot=study.SLOT) == "ZERO_STEP_PASS"
                for side, command in commands.items():
                    guard()
                    record = RUN / f"{name}_{side}.npz"
                    if not audit:
                        adapter.collect_with_default(logic, panel, actor, job, raw, command, record, deadline)
                    rows[side] = fork.verify(logic, panel, actor, job, raw, command, record)
                    traces.append(logic.load(record))
                    if not audit:
                        panel.P.save(RUN / f"completed_{name}_{side}.json", rows[side])
                pairs, different = response_measure(traces, cut)
            families.append(dict(name=name, task=task, cut_decision=cut, matched_command=matched,
                                 paired_autonomous_rows=pairs, different_autonomous_rows=different,
                                 qualified=bool(different and rows and all(row["safe"] for row in rows.values())),
                                 commands={key: value.tolist() for key, value in commands.items()}, rows=rows))
    finally:
        if sampling:
            assert logic.Native.close() == os.getpid()
    executed = [row for family in families for row in family["rows"].values()]
    physics = sum(row["physics"] for row in executed)
    calls = len(executed) + sum(family["matched_command"] for family in families) + (2 if executed else 0)
    assert physics <= auth["max_physics"] and calls <= auth["max_commands"] and len(executed) <= auth["max_native"]
    return dict(state="T786_TWO_TRAINING_RESPONSE_FAMILIES_COMPLETE", families=families,
                policy_sha256=actor.phash(), training_endpoint_separation_m=separation,
                both_families_qualified=all(family["qualified"] for family in families),
                native_physics_steps=physics, optimizer_steps=0,
                duration_contract=dict(native=len(executed), physics=physics, commands=calls),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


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
