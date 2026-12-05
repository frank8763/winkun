"""Qualify the T801 seed-0 pressure on the common verified 4/4 initial policy."""

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

from preflight import CPU, ROOT
import resource_isolation


RUN = ROOT / "stage/runs/t817_direction_control/g_seed0_pressure"
DOC = ROOT / "stage/docs/day_20261205/t817_direction_control/g_seed0_pressure"
PRIOR = RUN.with_name("independent_stress_panel")
SOURCE = RUN.with_name("independent_stress_polished")
T801 = ROOT / "stage/docs/day_20261205/t801_preupdate_native_retention"
OLD = ("dev_task6_21", "hold_task6_06")
RECENT = ("t502_field_sector2_offset1", "t502_field_sector5_offset1")


def check_resources():
    resource_isolation.require_available()
    assert os.sched_getaffinity(0) == {CPU}


def modules():
    import autonomous_margin_panel as panel
    import frozen_native_setup

    source = ROOT / "stage/experiments/t801_preupdate_native_retention/run.py"
    specification = importlib.util.spec_from_file_location("t801_locked_g_update", source)
    kernel = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(kernel)
    logic = panel.R.load_logic()
    return panel, logic, kernel, frozen_native_setup


def train(panel, logic, kernel, deadline, audit):
    import independent_stress_batch as stress

    p, learner = panel.P, logic.L
    torch = learner.torch
    initial = stress.checkpoint(logic, stress.evidence(p), p)
    actor, value, adam, value_adam = learner.make()
    learner.set_adapters(actor, initial["adapters"])
    vec = logic.np.load(SOURCE / "rescue_parameters.npy", allow_pickle=False)
    anchor = p.read(SOURCE / "main.json")["rescue"]
    sha = p.read(SOURCE / "main.json")["rescue_parameters_sha256"]
    assert vec.shape == (11906,) and hashlib.sha256(vec.tobytes()).hexdigest() == sha
    panel.margin.copy_vector(torch, learner.M.L.variables(actor), torch.from_numpy(vec.copy()))
    assert actor.phash() == anchor["policy_sha256"]
    value.load_state_dict(initial["value"])
    adam.load_state_dict(copy.deepcopy(initial["actor_opt"]))
    value_adam.load_state_dict(copy.deepcopy(initial["value_opt"]))
    before_adam = {int(s["step"]) for s in adam.state.values()}
    before_value = {int(s["step"]) for s in value_adam.state.values()}
    assert len(before_adam) == len(before_value) == 1

    jobs = panel.contract()
    prior = p.read(PRIOR / "main_result.json")
    assert p.read(PRIOR / "PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert jobs == p.read(PRIOR / "INPUT_CONTRACT.json")
    proven = prior["rows"][1::2]
    for i, (task, row) in enumerate(zip(OLD + RECENT, proven, strict=True)):
        assert row["task"] == task and row["safe"] and row["policy_sha256"] == actor.phash()
        path = p.checked(dict(path=str(PRIOR / f"episode_{2*i+1:02d}.npz"), sha256=row["raw_sha256"]))
        result = panel.read_episode(logic, actor, path, task, jobs["tasks"][task]["job"])
        assert all(row[k] == v for k, v in result.items())

    manifest = [row for row in p.read(T801 / "PREFLIGHT.json")["source_manifest"] if row["seed"] == 0]
    assert p.read(T801 / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_SHA_READBACK_VERIFIED"
    assert [row["task"] for row in manifest] == ["dev_task6_04", "dev_task7_14"]
    records = kernel.source_records(logic, 0)
    assert [row["source_sha256"] for row in records] == [row["sha256"] for row in manifest]
    types = [row["end_flags"][-1].tolist() for row in records]
    assert types == [[1, 0, 0], [0, 0, 1]]
    trace = []
    fixed = learner.M.L.fixed_hash(actor)
    for i in range(6):
        check_resources()
        assert time.time() < deadline
        weights = kernel.update_batch(logic, actor, value, adam, value_adam, records, "G", [0., 0.])
        trace.append(dict(batch=i+1, **weights, policy_sha256=actor.phash(),
                          actor_adam_sha256=learner.M.digest(adam.state_dict()),
                          value_adam_sha256=learner.M.digest(value_adam.state_dict())))
        if not audit:
            p.save(RUN / f"update_{i+1}.json", trace[-1])
    assert {int(s["step"]) for s in adam.state.values()} == {next(iter(before_adam))+6}
    assert {int(s["step"]) for s in value_adam.state.values()} == {next(iter(before_value))+96}
    assert learner.M.L.fixed_hash(actor) == fixed and actor.phash() != anchor["policy_sha256"]
    state = learner.checkpoint((actor, value, adam, value_adam))
    file = RUN / ("G_checkpoint_audit.pt" if audit else "G_checkpoint.pt")
    with file.open("xb") as f:
        torch.save(state, f)
    actor.requires_grad_(False)
    meta = dict(policy_sha256=actor.phash(), initial_policy_sha256=anchor["policy_sha256"],
                checkpoint_state_sha256=learner.M.digest(state), checkpoint_file_sha256=p.sha(file.read_bytes()),
                actor_steps=6, value_steps=96, source_manifest=manifest, batch_trace=trace)
    return actor, jobs, meta


def start_native(panel, logic, frozen, jobs, folder, deadline):
    p = panel.P
    p.save(folder / "INPUT_CONTRACT.json", jobs)
    p.save(folder / "NATIVE_CONFIGURATION.json", frozen.install(logic))
    logic.C.OUT = logic.C.DOC = panel.OUT = folder
    logic.Native.start(CPU - 8, deadline)
    check_resources()


def cold_repeat(task):
    assert task in OLD and (RUN / "G_CHECKPOINT.json").is_file()
    panel, logic, _, frozen = modules()
    request = panel.P.read(RUN / "COLD_REQUEST.json")
    assert request["task"] == task
    data = panel.P.read(RUN / "G_CHECKPOINT.json")
    learner = logic.L
    checkpoint = panel.P.checked(dict(path=str(RUN / "G_checkpoint.pt"), sha256=data["checkpoint_file_sha256"]))
    state = learner.torch.load(checkpoint, map_location="cpu", weights_only=True)
    actor = learner.make_actor()
    learner.set_adapters(actor, state["adapters"])
    actor.requires_grad_(False)
    assert actor.phash() == data["policy_sha256"]
    folder = RUN / "cold"
    folder.mkdir()
    jobs = panel.contract()
    start_native(panel, logic, frozen, jobs, folder, request["deadline"])
    try:
        panel.collect(logic, actor, task, jobs["tasks"][task]["job"], 0, request["deadline"],
                      check_resources=check_resources)
    finally:
        assert logic.Native.close() == os.getpid()
    return None


def solve(audit):
    check_resources()
    start = time.monotonic()
    while time.monotonic()-start < 30:
        time.sleep(1)
        check_resources()
    started = time.monotonic()
    panel, logic, kernel, frozen = modules()
    p = panel.P
    auth = p.read(DOC / "AUTHORIZATION.json")
    deadline = min(auth["stop_epoch"], time.time()+max(0, auth["audit_limit_s" if audit else "main_limit_s"] -
                                                      (time.monotonic()-started)))
    actor, jobs, trained = train(panel, logic, kernel, deadline, audit)
    panel.OUT = RUN
    sizing = panel.capacity(logic)
    rows, reset_count = [], 0
    if audit:
        assert trained == p.read(RUN / "G_CHECKPOINT.json")
    else:
        p.save(RUN / "G_CHECKPOINT.json", trained)
        p.save(RUN / "RECORD_CAPACITY.json", sizing)
        start_native(panel, logic, frozen, jobs, RUN, deadline)

    def check_task(task):
        nonlocal reset_count
        check_resources()
        index = len(rows)
        job = jobs["tasks"][task]["job"]
        if not audit:
            assert panel.collect(logic, actor, task, job, index, deadline, cancel=True,
                                 check_resources=check_resources) == "ZERO_STEP_PASS"
            panel.collect(logic, actor, task, job, index, deadline, check_resources=check_resources)
        reset_count += 1
        path = RUN / f"episode_{index:02d}.npz"
        result = panel.read_episode(logic, actor, path, task, job)
        rows.append(result)
        if not audit:
            p.save(RUN / f"completed_{index:02d}.json", result)

    first = None
    try:
        for task in OLD:
            check_task(task)
        first = next((r for r in rows if not r["safe"]), None)
        if first is not None:
            for task in RECENT:
                check_task(task)
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()
    repeat = None
    if first is not None:
        task = first["task"]
        index = OLD.index(task)
        if not audit:
            p.save(RUN / "COLD_REQUEST.json", dict(task=task, deadline=deadline, parent_sha256=first["raw_sha256"]))
            subprocess.run([sys.executable, __file__, "--cold-repeat", task],
                           check=True, timeout=max(.1, deadline-time.time()))
        candidate = RUN / "cold/episode_00.npz"
        result = panel.read_episode(logic, actor, candidate, task, jobs["tasks"][task]["job"])
        repeat = dict(result, exact=candidate.read_bytes() == (RUN/f"episode_{index:02d}.npz").read_bytes())
    verdict = "NO_OLD_LOSS_ON_CURRENT_PARENT"
    if first is not None:
        assert repeat is not None
        verdict = ("QUALIFIED_REPRODUCIBLE_G_FORGETTING"
                   if repeat["exact"] and not repeat["safe"] and all(r["safe"] for r in rows[2:])
                   else "G_PRESSURE_NOT_QUALIFIED")
    count = len(rows)+bool(repeat)
    physics = sum(row["physics"] for row in rows)+(repeat["physics"] if repeat else 0)
    assert count <= auth["max_native"] and physics <= auth["max_physics"]
    check_resources()
    return dict(state=verdict, rows=rows, cold_repeat=repeat, training=trained,
                native_runs=count, native_physics_steps=physics, optimizer_steps=102,
                extra_audit_physics_steps=0, zero_step_resets=reset_count,
                accounting_commands=count+reset_count+2+(2 if repeat else 0),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=started-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--cold-repeat", choices=OLD)
    args = parser.parse_args()
    if args.cold_repeat is not None:
        cold_repeat(args.cold_repeat)
    else:
        result = solve(args.audit)
        with (RUN / ("audit_result.json" if args.audit else "main_result.json")).open("x") as f:
            json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
