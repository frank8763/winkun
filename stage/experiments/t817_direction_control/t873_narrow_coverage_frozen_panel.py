"""Prespecified three-arm narrow-layout retention and coverage evaluation."""

import argparse
import io
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from three_arm_backup import RECEIPT_STATE, sync
import t858_frozen_response_panel as reference
import t872_narrow_coverage_finite_comparison as finite


DOC = finite.DOC.with_name("t873_narrow_coverage_frozen_panel")
RUN = finite.RUN.with_name("t873_narrow_coverage_frozen_panel")
prior, supervisor = finite.prior, finite.supervisor
ARMS, TASKS = finite.ARMS, reference.TASKS
REQUESTS = tuple((task,arm) for task in TASKS for arm in ARMS)
SLOT = reference.RECORD_SLOT


def load_candidates(learner, auth, result, audit):
    from outcome_margin import copy_vector

    torch = learner.torch
    flat = torch.nn.utils.parameters_to_vector
    actors,evidence = {},{}
    for arm in ARMS:
        actor,_ = prior.load_actor(learner,prior.W_PRIME,auth["w_prime"])
        params = tuple(learner.M.L.variables(actor))
        origin = flat(params).detach().clone()
        expected = result["arms"][arm]["corrections"][-1]
        delta = np.load(finite.RUN/f"main_{arm}_2_delta.npy",allow_pickle=False)
        assert expected["passed"] and prior.digest_array(delta) == expected["delta_sha256"]
        assert auth["candidates"][arm] == expected["policy_sha256"]
        copy_vector(torch,params,origin+torch.from_numpy(delta))
        actual = (flat(params).detach()-origin).numpy()
        assert prior.digest_array(actual) == expected["delta_sha256"]
        assert abs(math.hypot(*actual)-auth["dose"]) <= 1e-11
        assert actor.phash() == expected["policy_sha256"]
        file = RUN/f"{arm}_frozen.pt"
        adapters = learner.adapters(actor)
        if not audit:
            stream = io.BytesIO()
            torch.save(dict(adapters=adapters,policy_sha256=actor.phash()),stream)
            with file.open("xb") as output:
                output.write(stream.getbuffer())
        saved = torch.load(file,map_location="cpu",weights_only=True)
        assert learner.M.digest(saved["adapters"]) == learner.M.digest(adapters)
        learner.set_adapters(actor,saved["adapters"])
        assert actor.phash() == saved["policy_sha256"] == expected["policy_sha256"]
        actors[arm] = actor.requires_grad_(False)
        evidence[arm] = dict(policy_sha256=actor.phash(),delta_sha256=expected["delta_sha256"],
                             file_sha256=sync.file_sha(file))
    return actors,evidence


def assess(rows, baseline):
    by_request = {(row["task"],row["arm"]):row for row in rows}
    if len(by_request) != len(REQUESTS):
        return dict(state="CENSORED_PANEL",coverage_increment=None,response_increment=None)
    loss = TASKS[0]

    def compare(before, after):
        additional = not by_request[loss,before]["safe"] and by_request[loss,after]["safe"]
        retained = all(by_request[task,after]["safe"] for task in TASKS[1:])
        collision = any(by_request[task,after]["collision"] and not baseline[task]["collision"] for task in TASKS)
        return additional and retained and not collision

    return dict(state="COMPLETE_PANEL",
                old_loss_recovered={arm:by_request[loss,arm]["safe"] for arm in ARMS},
                old_retained={arm:by_request[TASKS[1],arm]["safe"] for arm in ARMS},
                new_retained={arm:sum(by_request[task,arm]["safe"] for task in TASKS[2:]) for arm in ARMS},
                coverage_increment=compare("nominal","perturbed"),
                response_increment=compare("perturbed","response_weighted"))


def collect(panel,logic,actors,contract,deadline,guard):
    path = RUN/"COLLECTION.json"
    progress = dict(reset_attempted=[],reset_checks=[],attempted=[],cutoff=None)
    sync.save(path,progress)
    guard()
    logic.Native.start(prior.study.CPU-8,deadline-35)
    try:
        for task in TASKS:
            guard()
            job = contract["tasks"][task]["job"]
            progress["reset_attempted"].append(task)
            sync.save(path,progress)
            assert panel.collect(logic,actors[ARMS[0]],task,job,0,deadline,cancel=True,
                                 check_resources=guard,record_slot=SLOT) == "ZERO_STEP_PASS"
            progress["reset_checks"].append(task)
            sync.save(path,progress)
        for number,(task,arm) in enumerate(REQUESTS):
            guard()
            progress["attempted"].append(number)
            sync.save(path,progress)
            panel.collect(logic,actors[arm],task,contract["tasks"][task]["job"],number,deadline,
                          check_resources=guard,record_slot=SLOT)
    except TimeoutError as exc:
        progress["cutoff"] = str(exc)
        sync.save(path,progress)
    finally:
        assert logic.Native.close() == os.getpid()
    return progress


def read_panel(panel,logic,actors,contract,progress,guard):
    rows,missing,physics = [],[],0
    assert progress["attempted"] == list(range(len(progress["attempted"])))
    for number,(task,arm) in enumerate(REQUESTS):
        guard()
        path = RUN/f"episode_{number:02d}.npz"
        job = contract["tasks"][task]["job"]
        attempted = number in progress["attempted"]
        if path.exists():
            assert attempted
            row = panel.read_episode(logic,actors[arm],path,task,job,record_slot=SLOT)
            rows.append(dict(row,arm=arm,policy_sha256=actors[arm].phash()))
            physics += row["physics"]
        else:
            partial = RUN/f"partial_{number:02d}.npz"
            count = int(logic.load(partial)["steps_charged"]) if partial.exists() else 0
            assert 0 <= count <= job["case"]["step_cap"] and (attempted or not partial.exists())
            physics += count
            missing.append(dict(task=task,arm=arm,attempted=attempted,charged_partial_steps=count,
                                raw_sha256=sync.file_sha(partial) if partial.exists() else None))
    commands = 2+len(progress["reset_attempted"])+len(progress["attempted"])
    return rows,missing,physics,commands


def solve(auth,audit):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"],time.time()+limit)

    def guard():
        prior.guarded(deadline)

    def collect_guard():
        if time.time() >= deadline-35:
            raise TimeoutError("Fixed narrow coverage collection cutoff")
        prior.guarded(deadline-35)

    def forbid(*_args,**_kwargs):
        raise RuntimeError("Frozen panel permits no gradients, optimizer or audit physics")

    for folder in (finite.DOC,prior.PROVENANCE,reference.DOC):
        assert sync.read(folder/"EXECUTION.json")["audit_pass"]
        assert sync.read(folder/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    result = sync.read(finite.RUN/"main_result.json")
    assert result["all_arms_qualified"] and auth["requests"] == [list(row) for row in REQUESTS]
    evidence = sync.read(prior.PROOF)
    assert evidence["baseline_task_order"] == list(TASKS)
    baseline = {row["task"]:row for row in evidence["panels"]["W"]}
    assert baseline[TASKS[0]]["collision"] and all(baseline[task]["safe"] for task in TASKS[1:])
    registered = sync.read(prior.T792/"INPUT_CONTRACT.json")["tasks"]
    contract = {"tasks":{task:{"job":registered[task]["job"]} for task in TASKS}}
    assert sum(contract["tasks"][task]["job"]["case"]["step_cap"] for task,_ in REQUESTS) == auth["max_physics"]

    panel,logic,_,factory = prior.study.modules()
    learner,torch = logic.L,logic.L.torch
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = forbid
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    actors,candidates = load_candidates(learner,auth,result,audit)
    if audit:
        assert sync.read(RUN/"INPUT_CONTRACT.json") == contract
        assert sync.read(RUN/"RUNTIME_CONTRACT.json") == runtime
        logic.Native.start = logic.Native.collect = forbid
        progress = sync.read(RUN/"COLLECTION.json")
    else:
        sync.save(RUN/"INPUT_CONTRACT.json",contract)
        sync.save(RUN/"RUNTIME_CONTRACT.json",runtime)
        progress = collect(panel,logic,actors,contract,deadline,collect_guard)
    rows,missing,physics,commands = read_panel(panel,logic,actors,contract,progress,guard)
    assert len(rows) <= auth["max_native"] and physics <= auth["max_physics"] and commands <= auth["max_commands"]
    return dict(state="FROZEN_NARROW_COVERAGE_PANEL_MEASURED", candidates=candidates,rows=rows,missing=missing,
                decision=assess(rows,baseline),baseline_archive=list(baseline.values()),collection=progress,
                optimizer_steps=0,native_physics_steps=physics,
                duration_contract=dict(native=len(rows),physics=physics,commands=commands,
                                       missing=len(missing),attempted=len(progress["attempted"])),
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC,supervisor.RUN,supervisor.ENTRY = DOC,RUN,Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth,args.audit)
        role = "audit" if args.audit else "main"
        with (RUN/f"{role}_result.json").open("x") as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write("\n")
