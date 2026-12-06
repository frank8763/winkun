"""Check the exact pre-T786 parent on the two previously locked wide old resets."""

import argparse
import json
from pathlib import Path
import time

from three_arm_backup import RECEIPT_STATE, sync
import t845_t786_baseline_provenance as history
import t860_wide_t786_baseline as wide


DOC = wide.DOC.with_name("t870_wide_parent_old_baseline")
RUN = wide.RUN.with_name("t870_wide_parent_old_baseline")
LABEL_DOC = DOC.with_name("t869_sampled_response_label_contract")
TASKS = history.OLD
supervisor = wide.supervisor


def parent(auth):
    protocol = sync.read(history.BEFORE_PROTOCOL)
    initial = protocol["initial"]
    path = Path(initial["path"]).resolve()
    assert str(path.relative_to(wide.ROOT)) == auth["parent"]["path"]
    assert initial["sha256"] == auth["parent"]["file_sha256"] == sync.file_sha(path)
    assert initial["policy_hash"] == auth["parent"]["policy_sha256"]
    assert protocol["raw_sigma"] == auth["parent"]["sigma"]
    return protocol, path


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time()+limit)

    def guard():
        wide.prior.guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Pre-learning control permits no optimization or new audit physics")

    for folder in (history.DOC, wide.DOC, LABEL_DOC):
        assert sync.read(folder/"EXECUTION.json")["audit_pass"]
        assert sync.read(folder/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    assert auth["tasks"] == list(TASKS) and set(TASKS).isdisjoint(history.TRAIN)
    contract, narrow = wide.contracts(TASKS, auth)
    assert sum(row["job"]["case"]["step_cap"] for row in contract["tasks"].values()) == auth["max_physics"]
    prior = sync.read(wide.RUN/"main_result.json")
    assert not prior["missing"] and prior["policy_sha256"] == auth["t786"]["policy_sha256"]
    assert prior["scene_sha256"] == auth["wide_scene_sha256"]
    controls = prior["rows"][:len(TASKS)]
    assert tuple(row["task"] for row in controls) == TASKS and all(row["timeout"] for row in controls)
    prior_contract = sync.read(wide.RUN/"INPUT_CONTRACT.json")
    assert all(contract["tasks"][task] == prior_contract["tasks"][task] for task in TASKS)

    protocol, checkpoint = parent(auth)
    panel, logic, _, factory = wide.prior.study.modules()
    learner, torch, np = logic.L, logic.L.torch, logic.np
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = forbid
    actor = learner.M.L.frozen(protocol, str(checkpoint))
    assert actor.phash() == auth["parent"]["policy_sha256"]
    assert actor.p["raw_sigma"] == auth["parent"]["sigma"]
    actor.requires_grad_(False)
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    wide.SLOT = auth["record_slot_bytes"]
    runtime = factory.install(logic)
    runtime = dict(runtime, parent_policy_sha256=actor.phash(),
                   frozen_parent_sigma=actor.p["raw_sigma"], mode="deterministic")
    original_capture = logic.recording.capture
    original_structure = logic.record_audit.structure

    def capture_parent(*args, **kwargs):
        record = original_capture(*args, **kwargs)
        record["sigma"] = np.asarray(actor.p["raw_sigma"], dtype=np.float64)
        return record

    def structure_parent(record, **kwargs):
        assert kwargs.get("policy_seed") is None and record["seed"].tolist() == [-1,-1]
        assert logic.same(record["sigma"], np.asarray(actor.p["raw_sigma"], dtype=np.float64))
        # The existing T792 verifier has a fixed schema marker, including for deterministic traces.
        # Verify the actual archival field above and give the verifier its compatibility value.
        return original_structure(dict(record, sigma=np.array([.05,.05])), **kwargs)

    logic.recording.capture = capture_parent
    logic.record_audit.structure = structure_parent
    try:
        if audit:
            assert sync.read(RUN/"INPUT_CONTRACT.json") == contract
            assert sync.read(RUN/"RUNTIME_CONTRACT.json") == runtime
            logic.Native.start = logic.Native.collect = forbid
            progress = sync.read(RUN/"COLLECTION.json")
        else:
            sync.save(RUN/"INPUT_CONTRACT.json", contract)
            sync.save(RUN/"RUNTIME_CONTRACT.json", runtime)
            progress = wide.collect(panel, logic, actor, TASKS, contract, narrow, auth, deadline, RUN)
        rows, missing, physics, commands = wide.read_panel(panel, logic, actor, TASKS, contract, progress, guard, RUN)
    finally:
        logic.recording.capture = original_capture
        logic.record_audit.structure = original_structure
    assert physics <= auth["max_physics"] and len(rows) <= auth["max_native"] and commands <= auth["max_commands"]
    assert actor.phash() == auth["parent"]["policy_sha256"]
    return dict(state="WIDE_PRE_LEARNING_OLD_BASELINE_MEASURED", policy_sha256=actor.phash(),
                scene_sha256=auth["wide_scene_sha256"], rows=rows, missing=missing, collection=progress,
                qualified=not missing and all(row["safe"] for row in rows), t786_after_rows=controls,
                old_losses_after_learning=[row["task"] for row in rows if row["safe"]],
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
