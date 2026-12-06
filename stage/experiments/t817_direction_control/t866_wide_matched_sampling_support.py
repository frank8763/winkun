"""Compare the two already registered sampled continuations at the shifted geometry."""

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

from three_arm_backup import RECEIPT_STATE, sync
import t860_wide_t786_baseline as wide
import t865_narrow_training_root_reference as narrow_reference


DOC = narrow_reference.DOC.with_name("t866_wide_matched_sampling_support")
RUN = narrow_reference.RUN.with_name("t866_wide_matched_sampling_support")
SOURCE = RUN.with_name("t852_independent_seed_pressure")
SOURCE_DOC = DOC.with_name(SOURCE.name)
TASKS = narrow_reference.TASKS
supervisor = wide.supervisor


def source_rows(auth):
    source_auth = sync.read(SOURCE_DOC/"AUTHORIZATION.json")
    checkpoint = auth["t786"]
    assert source_auth["parent_checkpoint_sha256"] == checkpoint["file_sha256"]
    assert source_auth["parent_state_sha256"] == checkpoint["state_sha256"]
    assert source_auth["parent_policy_sha256"] == checkpoint["policy_sha256"]
    ledger = sync.read(SOURCE/"INPUT_CONTRACT.json")
    requests = ledger["requests"]
    selected = [(task, next(i for i, request in enumerate(requests) if request[0] == task)) for task in TASKS]
    assert [index for _, index in selected] == auth["source_indices"]
    result = sync.read(SOURCE/"main_result.json")["training"]
    sources = {}
    for task, index in selected:
        seed = requests[index][1]
        path = SOURCE/f"episode_{index:02d}.npz"
        row = result[index]
        job = ledger["tasks"][task]["job"]
        assert row["seed"] == seed and row["task"] == task and row["safe"]
        assert sync.file_sha(path) == row["raw_sha256"]
        assert job["initial_contract"]["scene_sha256"] == auth["narrow_scene_sha256"]
        sources[task] = dict(seed=seed, file=path, job=job, result=row)
    assert [source["seed"] for source in sources.values()] == auth["seeds"]
    return sources


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time()+limit)

    def guard():
        wide.prior.guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Matched sampling support is a frozen comparison")

    for folder in (wide.geometry.DOC, wide.DOC.with_name("t864_wide_training_root_qualification"),
                   narrow_reference.DOC, SOURCE_DOC):
        assert sync.read(folder/"EXECUTION.json")["audit_pass"]
        assert sync.read(folder/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    assert auth["training_root_order"] == list(TASKS) and set(TASKS).isdisjoint(wide.TASKS)
    sources = source_rows(auth)
    contract, narrow = wide.contracts(TASKS, auth)
    assert sum(row["job"]["case"]["step_cap"] for row in contract["tasks"].values()) == auth["max_physics"]
    for task, info in sources.items():
        job = info["job"]
        assert narrow[task] == job["initial_contract"]
        assert all(contract["tasks"][task]["job"][key] == job[key] for key in ("case", "exact_snapshot"))

    panel, logic, _, factory = wide.prior.study.modules()
    learner, torch = logic.L, logic.L.torch
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = forbid
    actor, _ = wide.prior.load_actor(learner, wide.prior.PARENT, auth["t786"])
    actor.requires_grad_(False)
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    wide.SLOT = auth["record_slot_bytes"]
    runtime = factory.install(logic)
    historical_runtime = sync.read(SOURCE/"RUNTIME_CONTRACT.json")
    assert runtime == historical_runtime

    def collect_sampled(logic, actor, task, *args, **kwargs):
        seed = None if kwargs.get("cancel") else sources[task]["seed"]
        return panel.collect(logic, actor, task, *args, policy_seed=seed, **kwargs)

    narrow_rows, source_innovations = [], {}
    for task, info in sources.items():
        guard()
        row = panel.read_episode(logic, actor, info["file"], task, info["job"],
                                 record_slot=wide.SLOT, policy_seed=info["seed"])
        narrow_result = dict(row, seed=info["seed"])
        assert narrow_result == info["result"]
        narrow_rows.append(narrow_result)
        source_innovations[task] = logic.load(info["file"])["innovations"]

    def read_sampled(logic, actor, path, task, job, **kwargs):
        seed = sources[task]["seed"]
        row = panel.read_episode(logic, actor, path, task, job, policy_seed=seed, **kwargs)
        shifted = logic.load(path)["innovations"]
        historical = source_innovations[task]
        common = min(len(shifted), len(historical))
        assert common and logic.same(shifted[:common], historical[:common])
        return dict(row, seed=seed, matching_innovation_rows=common)

    sampled = SimpleNamespace(collect=collect_sampled, read_episode=read_sampled)
    if audit:
        assert sync.read(RUN/"INPUT_CONTRACT.json") == contract
        assert sync.read(RUN/"RUNTIME_CONTRACT.json") == runtime
        logic.Native.start = logic.Native.collect = forbid
        progress = sync.read(RUN/"COLLECTION.json")
    else:
        sync.save(RUN/"INPUT_CONTRACT.json", contract)
        sync.save(RUN/"RUNTIME_CONTRACT.json", runtime)
        progress = wide.collect(sampled, logic, actor, TASKS, contract, narrow, auth, deadline, RUN)
    rows, missing, physics, commands = wide.read_panel(sampled, logic, actor, TASKS, contract, progress, guard, RUN)
    assert physics <= auth["max_physics"] and len(rows) <= auth["max_native"] and commands <= auth["max_commands"]
    assert actor.phash() == auth["t786"]["policy_sha256"]
    return dict(state="MATCHED_SAMPLING_SUPPORT_MEASURED", policy_sha256=actor.phash(),
                scene_sha256=auth["wide_scene_sha256"], rows=rows, missing=missing, collection=progress,
                narrow_rows=narrow_rows, qualified=not missing and all(row["safe"] for row in rows),
                native_physics_steps=physics, optimizer_steps=0,
                duration_contract=dict(native=len(rows), physics=physics, commands=commands, missing=len(missing),
                                       attempted=len(progress["attempted"])),
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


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
