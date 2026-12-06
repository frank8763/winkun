"""Compare the two qualified T857 policies on the four fixed evaluation resets."""

import argparse
import io
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from three_arm_backup import RECEIPT_STATE, sync
import t857_matched_finite_residual_correction as qualified


ROOT = qualified.ROOT
DOC = qualified.DOC.with_name("t858_frozen_response_panel")
RUN = qualified.RUN.with_name("t858_frozen_response_panel")
prior, supervisor = qualified.prior, qualified.supervisor
ARMS = ("ordinary", "response_weighted")
TASKS = ("dev_task6_21", "hold_task6_06", "t502_field_sector2_offset1", "t502_field_sector5_offset1")
REQUESTS = tuple((task, arm) for task in TASKS for arm in ARMS)
RECORD_SLOT = 576*1024


def get_candidates(learner, auth, result, audit):
    from outcome_margin import copy_vector

    torch = learner.torch
    actors, evidence = {}, {}
    for arm in ARMS:
        actor, _ = prior.load_actor(learner, prior.W_PRIME, auth["w_prime"])
        variables = tuple(learner.M.L.variables(actor))
        origin = torch.nn.utils.parameters_to_vector(variables).detach().clone()
        expected = result["arms"][arm]["iterations"][-1]
        delta_path = qualified.RUN/f"main_{arm}_2_delta.npy"
        delta = np.load(delta_path, allow_pickle=False)
        assert expected["passed"] and prior.digest_array(delta) == expected["delta_sha256"]
        copy_vector(torch, variables, origin+torch.from_numpy(delta))
        actual = (torch.nn.utils.parameters_to_vector(variables).detach()-origin).numpy()
        assert prior.digest_array(actual) == expected["delta_sha256"]
        assert abs(math.hypot(*actual)-auth["dose"]) <= 1e-11
        assert actor.phash() == expected["policy_sha256"]
        file = RUN/f"{arm}_frozen.pt"
        adapters = learner.adapters(actor)
        if not audit:
            buffer = io.BytesIO()
            torch.save(dict(adapters=adapters, policy_sha256=actor.phash()), buffer)
            with file.open("xb") as stream:
                stream.write(buffer.getbuffer())
        reloaded = torch.load(file, map_location="cpu", weights_only=True)
        assert learner.M.digest(reloaded["adapters"]) == learner.M.digest(adapters)
        learner.set_adapters(actor, reloaded["adapters"])
        assert actor.phash() == reloaded["policy_sha256"] == expected["policy_sha256"]
        actors[arm] = actor.requires_grad_(False)
        evidence[arm] = dict(policy_sha256=actor.phash(), delta_sha256=expected["delta_sha256"],
                             file_sha256=sync.file_sha(file))
    assert actors[ARMS[0]].phash() != actors[ARMS[1]].phash()
    return actors, evidence


def assessment(rows, baseline):
    outcomes = {(row["task"], row["arm"]): row for row in rows}
    if len(outcomes) != len(REQUESTS):
        return dict(state="CENSORED_PANEL", incremental_joint_success=None)
    recovery = {arm: [task for task in TASKS[:2] if not baseline[task]["safe"]
                      and outcomes[task, arm]["safe"]] for arm in ARMS}
    new_retained = {arm: [task for task in TASKS[2:] if outcomes[task, arm]["safe"]] for arm in ARMS}
    direct = outcomes[TASKS[0], ARMS[0]]["safe"], outcomes[TASKS[0], ARMS[1]]["safe"]
    additional = set(recovery[ARMS[1]])-set(recovery[ARMS[0]])
    no_lost_old = all(outcomes[task, ARMS[1]]["safe"] for task in TASKS[:2]
                      if baseline[task]["safe"] or outcomes[task, ARMS[0]]["safe"])
    new_contact = any(outcomes[task, ARMS[1]]["collision"] and not baseline[task]["collision"]
                      for task in TASKS)
    return dict(state="COMPLETE_PANEL", old_recovered=recovery, retained_new=new_retained,
                loss_task_safe_by_arm=list(direct), response_new_contact=new_contact,
                incremental_joint_success=bool(additional and no_lost_old and not new_contact
                                               and len(new_retained[ARMS[1]]) == 2))


def solve(auth, audit):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    end = min(auth["stop_epoch"], time.time()+auth["audit_limit_s" if audit else "main_limit_s"])
    collect_until = end-30

    def guard():
        prior.guarded(end)

    def collect_guard():
        if time.time() >= collect_until:
            raise TimeoutError("Fixed T858 collection cutoff")
        prior.guarded(collect_until)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("The frozen T858 evaluator cannot learn or run native work in audit")

    assert sync.read(qualified.DOC/"EXECUTION.json")["audit_pass"]
    assert sync.read(qualified.DOC/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    frozen = sync.read(qualified.RUN/"main_result.json")
    assert frozen["paired_gate"] and auth["ordered_requests"] == [list(row) for row in REQUESTS]
    evidence = sync.read(prior.PROOF)
    assert evidence["baseline_task_order"] == list(TASKS)
    baseline = {row["task"]: row for row in evidence["panels"]["W"]}
    assert baseline[TASKS[0]]["collision"] and all(baseline[task]["safe"] for task in TASKS[1:])
    source = sync.read(prior.T792/"INPUT_CONTRACT.json")["tasks"]
    contract = {"tasks": {task: {"job": source[task]["job"]} for task in TASKS}}
    assert sum(contract["tasks"][task]["job"]["case"]["step_cap"] for task, _ in REQUESTS) == auth["max_physics"]
    panel, logic, _, factory = prior.study.modules()
    learner, torch = logic.L, logic.L.torch
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = forbid
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    actors, candidates = get_candidates(learner, auth, frozen, audit)
    progress_file = RUN/"COLLECTION.json"
    if audit:
        assert sync.read(RUN/"INPUT_CONTRACT.json") == contract
        assert sync.read(RUN/"RUNTIME_CONTRACT.json") == runtime
        logic.Native.start = logic.Native.collect = forbid
        progress = sync.read(progress_file)
    else:
        sync.save(RUN/"INPUT_CONTRACT.json", contract)
        sync.save(RUN/"RUNTIME_CONTRACT.json", runtime)
        progress = dict(reset_attempted=[], reset_checks=[], attempted=[], cutoff=None)
        sync.save(progress_file, progress)
        logic.Native.start(prior.study.CPU-8, collect_until)
        try:
            for task in TASKS:
                collect_guard()
                job = contract["tasks"][task]["job"]
                progress["reset_attempted"].append(task)
                sync.save(progress_file, progress)
                assert panel.collect(logic, actors[ARMS[0]], task, job, 0, end, cancel=True,
                                     check_resources=collect_guard, record_slot=RECORD_SLOT) == "ZERO_STEP_PASS"
                progress["reset_checks"].append(task)
                sync.save(progress_file, progress)
            for index, (task, arm) in enumerate(REQUESTS):
                collect_guard()
                progress["attempted"].append(index)
                sync.save(progress_file, progress)
                job = contract["tasks"][task]["job"]
                panel.collect(logic, actors[arm], task, job, index, end,
                              check_resources=collect_guard, record_slot=RECORD_SLOT)
        except TimeoutError as exc:
            progress["cutoff"] = str(exc)
            sync.save(progress_file, progress)
        finally:
            assert logic.Native.close() == os.getpid()
    rows, missing = [], []
    physics = 0
    assert progress["attempted"] == list(range(len(progress["attempted"])))
    for index, (task, arm) in enumerate(REQUESTS):
        guard()
        path = RUN/f"episode_{index:02d}.npz"
        if path.exists():
            assert index in progress["attempted"]
            job = contract["tasks"][task]["job"]
            row = panel.read_episode(logic, actors[arm], path, task, job, record_slot=RECORD_SLOT)
            rows.append(dict(row, arm=arm, policy_sha256=actors[arm].phash()))
            physics += row["physics"]
        else:
            partial = RUN/f"partial_{index:02d}.npz"
            count = 0
            if partial.exists():
                record = logic.load(partial)
                count = int(record["steps_charged"])
                job = contract["tasks"][task]["job"]
                assert 0 <= count <= job["case"]["step_cap"] and index in progress["attempted"]
            physics += count
            missing.append(dict(task=task, arm=arm, attempted=index in progress["attempted"],
                                charged_partial_steps=count,
                                raw_sha256=sync.file_sha(partial) if partial.exists() else None))
    commands = 2+len(progress["reset_attempted"])+len(progress["attempted"])
    assert len(rows) <= auth["max_native"] and physics <= auth["max_physics"] and commands <= auth["max_commands"]
    return dict(state="FROZEN_MATCHED_RETROSPECTIVE_PANEL", candidates=candidates, rows=rows, missing=missing,
                decision=assessment(rows, baseline), baseline_archive=list(baseline.values()),
                collection=progress, optimizer_steps=0, native_physics_steps=physics,
                duration_contract=dict(native=len(rows), physics=physics, commands=commands,
                                       missing=len(missing), attempted=len(progress["attempted"])),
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
