"""Measure the exact T501 parent on two fixed, independently identified resets."""

import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

from three_arm_backup import RECEIPT_STATE, sync
import t870_wide_parent_old_baseline as prior_parent
import t881_off_axis_scene_identity as scene_base
import t881_off_axis_scene_identity_recovery as scene


DOC = scene.DOC.with_name("t882_off_axis_parent_old_baseline")
RUN = scene.RUN.with_name(DOC.name)
supervisor = scene.supervisor
wide, TASKS = prior_parent.wide, prior_parent.TASKS


def get_contract(auth):
    assert sync.read(scene.DOC/"EXECUTION.json")["audit_pass"]
    assert sync.read(scene.DOC/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    identity = sync.read(scene.RUN/"main_result.json")
    assert identity["qualified"] and identity["qualified_count"] == 6
    assert identity["delta_xy_m"] == auth["delta_xy_m"]
    old = scene_base.original.jobs(sync.read(scene.DOC/"AUTHORIZATION.json"))
    contract, originals = {}, {}
    for task in TASKS:
        fixed = identity["rows"][task]
        expected = old[task]["original_identity"]
        assert fixed["integration_sha256"] == expected["integration_sha256"]
        assert fixed["goal_xy"] == expected["goal_xy"] and fixed["scene_sha256"] == auth["scene_sha256"]
        assert fixed["step_cap"] == old[task]["job"]["case"]["step_cap"]
        contract[task] = dict(job=dict(old[task]["job"],
                                      initial_contract={key:fixed[key] for key in wide.RESET_FIELDS}))
        originals[task] = expected
    return dict(tasks=contract), originals


def install_reset(logic, originals, auth):
    import mujoco

    sys.path.insert(0, str(scene.ROOT/"stage/experiments/t761_shared_native_transfer"))
    from t761_geometry import refit_world

    worker = logic.Native.worker
    owner, module = worker["owner"], worker["module"]
    old_session = owner.Session
    native = owner.E.N.K
    delta = logic.np.asarray(auth["delta_xy_m"],dtype=logic.np.float64)

    def shifted(job, native_api, create, witness, guard, physics, actor=None):
        module.ACTIVE["circle_shift_x_m"] = 0.
        session = owner.F.FieldSession(job, native_api, create, witness, guard, physics, actor)
        try:
            original = originals[job["id"]]
            initial = job["initial_contract"]
            assert session.scene == original["scene_sha256"]
            assert scene_base.original.sha(session.initial.tobytes()) == original["integration_sha256"]
            assert scene_base.original.sha(session.packet().tobytes()) == original["initial120_sha256"]
            assert session.goal.tolist() == original["goal_xy"]
            guard()
            scene.translate(session,witness,native,delta,mujoco,logic.np,refit_world)
            assert session.scene == initial["scene_sha256"] == auth["scene_sha256"]
            assert scene_base.original.sha(native.R.integration(session.env).tobytes()) == initial["integration_sha256"]
            assert scene_base.original.sha(session.packet().tobytes()) == initial["initial120_sha256"]
            assert session.goal.tolist() == initial["goal_xy"]
            assert session.steps == session.env.step_count == session.env.data.time == 0 and not session.rows
            assert session.cap == session.env.max_steps == job["case"]["step_cap"]
            assert not session.env._collision()
            return session
        except BaseException:
            session.close()
            raise

    owner.Session = shifted
    return owner, old_session


def solve(auth, audit):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"],time.time()+limit)

    def guard():
        wide.prior.guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("The T501 baseline is frozen and audit permits no physics")

    assert auth["tasks"] == list(TASKS)
    contract, originals = get_contract(auth)
    assert sum(item["job"]["case"]["step_cap"] for item in contract["tasks"].values()) == auth["max_physics"]
    protocol, checkpoint = prior_parent.parent(auth)
    panel, logic, _, factory = wide.prior.study.modules()
    learner, torch, np = logic.L, logic.L.torch, logic.np
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = forbid
    actor = learner.M.L.frozen(protocol,str(checkpoint)).requires_grad_(False)
    assert actor.phash() == auth["parent"]["policy_sha256"]
    assert actor.p["raw_sigma"] == auth["parent"]["sigma"]
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = dict(factory.install(logic),parent_policy_sha256=actor.phash(),
                   frozen_parent_sigma=actor.p["raw_sigma"],mode="deterministic")
    old_capture, old_structure = logic.recording.capture, logic.record_audit.structure

    def capture_parent(*args, **kwargs):
        record = old_capture(*args, **kwargs)
        record["sigma"] = np.asarray(actor.p["raw_sigma"],dtype=np.float64)
        return record

    def structure_parent(record, **kwargs):
        assert kwargs.get("policy_seed") is None and record["seed"].tolist() == [-1,-1]
        assert logic.same(record["sigma"],np.asarray(actor.p["raw_sigma"],dtype=np.float64))
        return old_structure(dict(record,sigma=np.array([.05,.05])), **kwargs)

    with patch.object(logic.recording,"capture",capture_parent), patch.object(logic.record_audit,"structure",structure_parent):
        with patch.multiple(wide,SLOT=auth["record_slot_bytes"],install_explicit_reset=install_reset):
            if audit:
                assert sync.read(RUN/"INPUT_CONTRACT.json") == contract
                assert sync.read(RUN/"RUNTIME_CONTRACT.json") == runtime
                logic.Native.start = logic.Native.collect = forbid
                progress = sync.read(RUN/"COLLECTION.json")
            else:
                sync.save(RUN/"INPUT_CONTRACT.json",contract)
                sync.save(RUN/"RUNTIME_CONTRACT.json",runtime)
                progress = wide.collect(panel,logic,actor,TASKS,contract,originals,auth,deadline,RUN)
            rows,missing,physics,commands = wide.read_panel(panel,logic,actor,TASKS,contract,progress,guard,RUN)
    for row in missing:
        if row["attempted"] and row["raw_sha256"] is None:
            row["partial_steps"] = None
    assert physics <= auth["max_physics"] and len(rows) <= auth["max_native"] and commands <= auth["max_commands"]
    assert actor.phash() == auth["parent"]["policy_sha256"]
    return dict(state="OFF_AXIS_PRE_LEARNING_OLD_BASELINE_MEASURED",policy_sha256=actor.phash(),
                scene_sha256=auth["scene_sha256"],rows=rows,missing=missing,collection=progress,
                qualified=len(rows)==len(TASKS) and all(row["safe"] for row in rows),
                native_physics_steps=physics,optimizer_steps=0,
                duration_contract=dict(native=len(rows),physics=physics,commands=commands,attempted=len(progress["attempted"])),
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
