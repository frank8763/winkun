"""Evaluate the two unchanged T858 frozen policies on the qualified wide layout."""

import argparse
import json
from pathlib import Path
import time

from three_arm_backup import RECEIPT_STATE, sync
import t858_frozen_response_panel as narrow
import t860_wide_t786_baseline as wide
import t862_layout_trace_comparison as traces


ROOT = wide.ROOT
DOC = wide.DOC.with_name("t863_frozen_wide_transfer")
RUN = wide.RUN.with_name("t863_frozen_wide_transfer")
supervisor = wide.supervisor
ARMS = narrow.ARMS
TASKS = wide.TASKS


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time()+auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        wide.prior.guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("The cross-layout comparison is evaluation-only")

    for folder in (narrow.DOC, wide.DOC, traces.DOC):
        assert sync.read(folder/"EXECUTION.json")["audit_pass"]
        assert sync.read(folder/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    reference = sync.read(narrow.RUN/"main_result.json")
    assert not reference["missing"] and len(reference["rows"]) == 8 and all(row["safe"] for row in reference["rows"])
    assert auth["arms"] == list(ARMS) and auth["task_order"] == list(TASKS)
    control = sync.read(wide.RUN/"main_result.json")
    assert not control["qualified"] and not control["missing"]
    contract, narrow_identities = wide.contracts(TASKS, auth)
    assert 2*sum(entry["job"]["case"]["step_cap"] for entry in contract["tasks"].values()) == auth["max_physics"]
    panel, logic, _, factory = wide.prior.study.modules()
    learner, torch = logic.L, logic.L.torch
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = forbid
    runtime = factory.install(logic)
    if audit:
        assert sync.read(RUN/"INPUT_CONTRACT.json") == contract
        assert sync.read(RUN/"RUNTIME_CONTRACT.json") == runtime
        logic.Native.start = logic.Native.collect = forbid
    else:
        sync.save(RUN/"INPUT_CONTRACT.json", contract)
        sync.save(RUN/"RUNTIME_CONTRACT.json", runtime)
    arms = {}
    physics = commands = completed = 0
    for arm in ARMS:
        guard()
        payload = narrow.RUN/f"{arm}_frozen.pt"
        expected = reference["candidates"][arm]
        assert auth["candidates"][arm] == expected and sync.file_sha(payload) == expected["file_sha256"]
        actor, _ = wide.prior.load_actor(learner, wide.prior.W_PRIME, auth["w_prime"])
        saved = torch.load(payload, map_location="cpu", weights_only=True)
        learner.set_adapters(actor, saved["adapters"])
        assert actor.phash() == saved["policy_sha256"] == expected["policy_sha256"]
        actor.requires_grad_(False)
        folder = RUN/arm
        panel.OUT = logic.C.OUT = logic.C.DOC = folder
        if audit:
            assert sync.read(folder/"INPUT_CONTRACT.json") == contract
            progress = sync.read(folder/"COLLECTION.json")
        else:
            folder.mkdir()
            sync.save(folder/"INPUT_CONTRACT.json", contract)
            arm_deadline = min(deadline, time.time()+auth["arm_collection_limit_s"])
            progress = wide.collect(panel, logic, actor, TASKS, contract, narrow_identities, auth, arm_deadline, folder)
        rows, missing, charged, calls = wide.read_panel(panel, logic, actor, TASKS, contract, progress, guard, folder)
        assert actor.phash() == expected["policy_sha256"]
        arms[arm] = dict(rows=rows, missing=missing, collection=progress, policy_sha256=actor.phash(),
                         safe_old=sum(row["safe"] and row["task"] in TASKS[:2] for row in rows),
                         safe_new=sum(row["safe"] and row["task"] in TASKS[2:] for row in rows))
        physics += charged
        commands += calls
        completed += len(rows)
    assert physics <= auth["max_physics"] and completed <= auth["max_native"] and commands <= auth["max_commands"]
    return dict(state="T858_FROZEN_WIDE_TRANSFER_MEASURED", arms=arms, t786_wide_control=control["rows"],
                narrow_reference=reference["rows"], scene_sha256=auth["wide_scene_sha256"],
                native_physics_steps=physics, optimizer_steps=0,
                duration_contract=dict(native=completed, physics=physics, commands=commands,
                                       missing=sum(len(row["missing"]) for row in arms.values())),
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
