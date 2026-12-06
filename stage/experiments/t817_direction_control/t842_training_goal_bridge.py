"""Qualify a fixed midpoint goal on the verified training-only T829 reset."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import supervise_model_validation as supervisor
import t838_common_u_entry_recovery as short
from t823_fixed_new_reset import reset_identity
from t840_old_response_entry_recovery import inherited_job
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded


donor = short.original.prior.donor
DOC = donor.DOC.with_name("t842_training_goal_bridge")
RUN = donor.RUN.with_name("t842_training_goal_bridge")
TASK = "t842_training_shifted_sector7_midpoint"


def build():
    training = sync.read(donor.TRAINING)
    assert training["state"] == "TRAINING_RESET_IDENTITIES_INDEPENDENTLY_VERIFIED"
    full = training["tasks"][donor.ADDED]["job"]
    reached = sync.read(short.RUN / "INPUT_CONTRACT.json")
    assert full["fullfield_start_pose"] == reached["fullfield_start_pose"]
    assert full["initial_contract"]["integration_sha256"] == reached["initial_contract"]["integration_sha256"]
    assert full["exact_snapshot"] == reached["exact_snapshot"]
    assert full["case"] == reached["case"] and full["case"]["step_cap"] == 34697
    assert full["circle_shift_x_m"] == reached["circle_shift_x_m"]
    middle = [(a + b) * .5 for a, b in zip(reached["fullfield_goal_xy"], full["fullfield_goal_xy"], strict=True)]
    assert all(abs(x) < 7 for x in middle)
    start = full["fullfield_start_pose"][:2]
    assert math.dist(start, reached["fullfield_goal_xy"]) < math.dist(start, middle) < math.dist(start, full["fullfield_goal_xy"])
    job = dict(full, id=TASK, source_reset_id=TASK, fullfield_goal_xy=middle)
    del job["initial_contract"]
    return job, full["initial_contract"], reached["initial_contract"]


def solve(auth, audit):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth["audit_limit_s" if audit else "main_limit_s"])

    def guard():
        guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Bridge qualification cannot update, or step during identity measurement")

    guard()
    assert sync.read(short.DOC / "EXECUTION.json")["audit_pass"]
    assert sync.read(short.DOC / "REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    assert sync.read(short.RUN / "main_result.json")["row"]["safe"]
    draft, full_identity, short_identity = build()
    assert sync.read(DOC / "RESET_DRAFT.json") == draft
    contract = dict(tasks={TASK: dict(job=draft)})
    panel, logic, _, factory = donor.study.modules()
    learner = logic.L
    torch = learner.torch
    torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    if audit:
        assert sync.read(RUN / "INPUT_CONTRACT.json") == contract
        assert sync.read(RUN / "RUNTIME_CONTRACT.json") == runtime
        logic.Native.start = logic.Native.collect = forbid
    else:
        panel.P.save(RUN / "INPUT_CONTRACT.json", contract)
        panel.P.save(RUN / "RUNTIME_CONTRACT.json", runtime)
        logic.Native.start(donor.study.CPU - 8, deadline)

    def load_actor(path, expected):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        actor = learner.make_actor()
        learner.set_adapters(actor, saved["adapters"])
        assert actor.phash() == expected
        return actor.requires_grad_(False)

    rows = []
    try:
        if audit:
            identity = sync.read(RUN / "RESET_IDENTITY.json")
        else:
            identity = reset_identity(logic, panel.P, None, inherited_job(draft, logic.Native.worker), guard, forbid)
            panel.P.save(RUN / "RESET_IDENTITY.json", identity)
        assert identity["scene_sha256"] == full_identity["scene_sha256"] == short_identity["scene_sha256"]
        assert identity["integration_sha256"] == full_identity["integration_sha256"]
        assert identity["initial120_sha256"] not in (full_identity["initial120_sha256"], short_identity["initial120_sha256"])
        assert identity["goal_xy"] == draft["fullfield_goal_xy"]
        job = dict(draft, initial_contract=identity)
        policies = (("U", short.original.prior.pairing.PARENT / "U.pt", auth["u_policy_sha256"]),
                    ("T786", donor.DONOR, auth["donor_policy_sha256"]))
        for i, (name, path, expected) in enumerate(policies):
            guard()
            actor = load_actor(path, expected)
            if not audit:
                panel.collect(logic, actor, TASK, job, i, deadline, check_resources=guard, record_slot=donor.study.SLOT)
            row = panel.read_episode(logic, actor, RUN / f"episode_{i:02d}.npz", TASK, job, record_slot=donor.study.SLOT)
            rows.append(dict(row, arm=name))
            if not audit:
                panel.P.save(RUN / f"completed_{i:02d}.json", rows[-1])
            if row["safe"]:
                break
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()

    physics = sum(row["physics"] for row in rows)
    return dict(state="FIXED_TRAINING_BRIDGE_COMPLETE", rows=rows, reset_identity=identity,
                donor_only_training_label=len(rows) == 2 and rows[1]["safe"],
                native_physics_steps=physics, optimizer_steps=0,
                duration_contract=dict(native=len(rows), physics=physics, commands=len(rows) + 3),
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for option in ("supervise", "audit", "draft"):
        mode.add_argument(f"--{option}", action="store_true")
    args = parser.parse_args()
    if args.draft:
        print(json.dumps(build()[0], indent=2, allow_nan=False))
    else:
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
