"""Establish the four fixed T786 baselines on the physically shifted layout."""

import argparse
import json
import os
from pathlib import Path
import time

from three_arm_backup import RECEIPT_STATE, sync
import t854_matched_finite_step as prior
import t859_explicit_scene_geometry as geometry


ROOT = geometry.ROOT
DOC = geometry.DOC.with_name("t860_wide_t786_baseline")
RUN = geometry.RUN.with_name("t860_wide_t786_baseline")
supervisor = geometry.supervisor
BASELINE = DOC.with_name("t845_t786_baseline_provenance")
BASELINE_RUN = RUN.with_name("t845_t786_baseline_provenance")
TASKS = geometry.original.EVAL
SLOT = 576*1024
RESET_FIELDS = ("scene_sha256", "integration_sha256", "initial120_sha256", "goal_xy")


def contracts(tasks, auth):
    expected = geometry.original.jobs(sync.read(geometry.DOC/"AUTHORIZATION.json"))
    result = sync.read(geometry.RUN/"main_result.json")
    assert result["qualified"] and result["qualified_count"] == 6
    jobs, narrow = {}, {}
    for task in tasks:
        item, wide = expected[task], result["rows"][task]
        original = item["original_identity"]
        assert wide["integration_sha256"] == original["integration_sha256"]
        assert wide["goal_xy"] == original["goal_xy"] and wide["cap"] == item["job"]["case"]["step_cap"]
        assert original["scene_sha256"] == auth["narrow_scene_sha256"]
        assert wide["scene_sha256"] == auth["wide_scene_sha256"]
        job = dict(item["job"], initial_contract={key: wide[key] for key in RESET_FIELDS})
        jobs[task], narrow[task] = {"job": job}, original
    return dict(tasks=jobs), narrow


def install_explicit_reset(logic, narrow, auth):
    worker = logic.Native.worker
    owner, module = worker["owner"], worker["module"]
    native_api = owner.E.N.K
    original_session = owner.Session

    def scene_session(job, native, create, witness, guard, physics, actor=None):
        module.ACTIVE["circle_shift_x_m"] = 0.
        session = owner.F.FieldSession(job, native, create, witness, guard, physics, actor)
        try:
            expected = narrow[job["id"]]
            assert session.scene == expected["scene_sha256"]
            assert prior.digest_array(session.initial) == expected["integration_sha256"]
            assert prior.digest_array(session.packet()) == expected["initial120_sha256"]
            assert session.goal.tolist() == expected["goal_xy"]
            guard()
            module.ACTIVE["circle_shift_x_m"] = auth["explicit_shift_m"]
            session.obs = module.widen(session.env, witness)
            session.scene = native_api.C.model_hash(session.env)
            initial = job["initial_contract"]
            assert session.scene == initial["scene_sha256"] == auth["wide_scene_sha256"]
            assert prior.digest_array(native_api.R.integration(session.env)) == initial["integration_sha256"]
            assert prior.digest_array(session.packet()) == initial["initial120_sha256"]
            assert session.goal.tolist() == initial["goal_xy"]
            assert session.steps == session.env.step_count == session.env.data.time == 0 and not session.rows
            assert session.cap == session.env.max_steps == job["case"]["step_cap"]
            return session
        except BaseException:
            session.close()
            raise

    owner.Session = scene_session
    return owner, original_session


def collect(panel, logic, actor, tasks, contract, narrow, auth, deadline, folder):
    cutoff = deadline-25

    def collect_guard():
        if time.time() >= cutoff:
            raise TimeoutError("Fixed wide-layout collection cutoff")
        prior.guarded(cutoff)

    file = folder/"COLLECTION.json"
    progress = dict(reset_attempted=[], reset_checks=[], attempted=[], cutoff=None)
    sync.save(file, progress)
    logic.Native.start(prior.study.CPU-8, cutoff)
    try:
        owner, original_session = install_explicit_reset(logic, narrow, auth)
        try:
            for task in tasks:
                collect_guard()
                progress["reset_attempted"].append(task)
                sync.save(file, progress)
                assert panel.collect(logic, actor, task, contract["tasks"][task]["job"], 0, deadline,
                                     cancel=True, check_resources=collect_guard, record_slot=SLOT) == "ZERO_STEP_PASS"
                progress["reset_checks"].append(task)
                sync.save(file, progress)
            for index, task in enumerate(tasks):
                collect_guard()
                progress["attempted"].append(index)
                sync.save(file, progress)
                panel.collect(logic, actor, task, contract["tasks"][task]["job"], index, deadline,
                              check_resources=collect_guard, record_slot=SLOT)
        except TimeoutError as exc:
            progress["cutoff"] = str(exc)
            sync.save(file, progress)
        finally:
            owner.Session = original_session
    finally:
        assert logic.Native.close() == os.getpid()
    return progress


def read_panel(panel, logic, actor, tasks, contract, progress, guard, folder):
    rows, missing = [], []
    physics = 0
    assert progress["attempted"] == list(range(len(progress["attempted"])))
    for index, task in enumerate(tasks):
        guard()
        job = contract["tasks"][task]["job"]
        path = folder/f"episode_{index:02d}.npz"
        if path.exists():
            assert index in progress["attempted"]
            row = panel.read_episode(logic, actor, path, task, job, record_slot=SLOT)
            rows.append(row)
            physics += row["physics"]
        else:
            partial = folder/f"partial_{index:02d}.npz"
            count = 0
            if partial.exists():
                count = int(logic.load(partial)["steps_charged"])
                assert 0 <= count <= job["case"]["step_cap"] and index in progress["attempted"]
            physics += count
            missing.append(dict(task=task, attempted=index in progress["attempted"], partial_steps=count,
                                raw_sha256=sync.file_sha(partial) if partial.exists() else None))
    commands = 2+len(progress["reset_attempted"])+len(progress["attempted"])
    return rows, missing, physics, commands


def solve(auth, audit):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time()+auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        prior.guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("The qualified wide-layout control is frozen")

    for folder in (geometry.DOC, BASELINE):
        assert sync.read(folder/"EXECUTION.json")["audit_pass"]
        assert sync.read(folder/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    assert auth["tasks"] == list(TASKS)
    prior_narrow = sync.read(BASELINE_RUN/"main_result.json")
    assert prior_narrow["after_policy_sha256"] == auth["t786"]["policy_sha256"]
    narrow_outcomes = [row["after"] for row in prior_narrow["paired"]]
    assert tuple(row["task"] for row in narrow_outcomes) == TASKS
    assert all(row["safe"] for row in narrow_outcomes)
    contract, narrow = contracts(TASKS, auth)
    assert sum(job["job"]["case"]["step_cap"] for job in contract["tasks"].values()) == auth["max_physics"]
    panel, logic, _, factory = prior.study.modules()
    learner, torch = logic.L, logic.L.torch
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = forbid
    actor, _ = prior.load_actor(learner, prior.PARENT, auth["t786"])
    actor.requires_grad_(False)
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    if audit:
        assert sync.read(RUN/"INPUT_CONTRACT.json") == contract
        assert sync.read(RUN/"RUNTIME_CONTRACT.json") == runtime
        logic.Native.start = logic.Native.collect = forbid
        progress = sync.read(RUN/"COLLECTION.json")
    else:
        sync.save(RUN/"INPUT_CONTRACT.json", contract)
        sync.save(RUN/"RUNTIME_CONTRACT.json", runtime)
        progress = collect(panel, logic, actor, TASKS, contract, narrow, auth, deadline, RUN)
    rows, missing, physics, commands = read_panel(panel, logic, actor, TASKS, contract, progress, guard, RUN)
    assert physics <= auth["max_physics"] and len(rows) <= auth["max_native"] and commands <= auth["max_commands"]
    assert actor.phash() == auth["t786"]["policy_sha256"]
    return dict(state="FROZEN_T786_WIDE_BASELINE_MEASURED", policy_sha256=actor.phash(),
                scene_sha256=auth["wide_scene_sha256"], rows=rows, missing=missing, collection=progress,
                narrow_outcomes=narrow_outcomes, qualified=not missing and all(row["safe"] for row in rows),
                native_physics_steps=physics, optimizer_steps=0,
                duration_contract=dict(native=len(rows), physics=physics, commands=commands, missing=len(missing),
                                       attempted=len(progress["attempted"])),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC, supervisor.RUN, supervisor.ENTRY = DOC, RUN, Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth, args.audit)
        role = "audit" if args.audit else "main"
        with (RUN/f"{role}_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
