"""Qualify only the two fixed training replay roots on the audited off-axis scene."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

from three_arm_backup import RECEIPT_STATE, sync
import t881_off_axis_scene_identity as base
import t881_off_axis_scene_identity_recovery as layout


ROOT = base.ROOT
DOC = layout.DOC.with_name("t883_off_axis_replay_roots_identity")
RUN = layout.RUN.with_name(DOC.name)
ROLE_PROOF = DOC.with_name("t882_off_axis_parent_old_baseline_recovery")/"NEXT_ROLE_METADATA.json"
TASKS = ("dev_task6_20", "t834_training_prefix_3")
supervisor = base.supervisor


def contracts(auth):
    roles = sync.read(ROLE_PROOF)
    assert auth["tasks"] == list(TASKS) == list(roles["replay_sources"])
    assert auth["scene_sha256"] == roles["scene_sha256"]
    assert not (set(TASKS) & set(roles["ppo_roots"] + roles["evaluation_roots"]))
    assert roles["initial_integration_hashes_unique"] == 8
    assert roles["replay_goals_shared_with_evaluation"] == auth["shared_goal_roles"]
    out = {}
    for task, row in roles["replay_sources"].items():
        source = sync.read(ROOT/row["contract_path"])
        registered = source["tasks"][task]["job"] if "tasks" in source else source
        expected = row["narrow_identity"]
        assert registered["id"] == task and registered["initial_contract"] == expected
        assert registered["case"]["step_cap"] == row["step_cap"]
        assert expected["scene_sha256"] == auth["narrow_scene_sha256"]
        snapshot = Path(registered["exact_snapshot"]).resolve()
        assert str(snapshot.relative_to(ROOT)) in auth["inputs_sha256"]
        assert sync.file_sha(snapshot) == auth["inputs_sha256"][str(snapshot.relative_to(ROOT))]
        job = {k:v for k,v in registered.items() if k not in ("initial_contract", "expected_initial120_sha256")}
        job["circle_shift_x_m"] = 0.
        out[task] = dict(job=job, original_identity=expected)
    return out


def solve(auth, audit):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"],time.time()+limit)

    def guard():
        if time.time() >= deadline:
            raise TimeoutError("Fixed training roots identity deadline")
        supervisor.check_resources()

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Training roots qualification only permits initialization")

    assert sync.read(layout.DOC/"EXECUTION.json")["audit_pass"]
    assert sync.read(layout.DOC/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    scene = sync.read(layout.RUN/"main_result.json")
    assert scene["qualified"] and scene["qualified_count"] == 6
    assert scene["delta_xy_m"] == auth["delta_xy_m"]
    assert {row["scene_sha256"] for row in scene["rows"].values()} == {auth["scene_sha256"]}
    locked = contracts(auth)
    assert len(locked) == auth["max_resets_per_role"] == 2

    import mujoco
    from g_seed0_pressure import modules

    sys.path.insert(0, str(ROOT/"stage/experiments/t761_shared_native_transfer"))
    from t761_geometry import refit_world

    guard()
    panel, logic, _, factory = modules()
    np, torch = logic.np, logic.L.torch
    delta = np.asarray(auth["delta_xy_m"],dtype=np.float64)
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = forbid
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = forbid
    assert mujoco.get_mjcb_control() is None
    output = RUN/("audit_worker" if audit else "main_worker")
    output.mkdir()
    panel.OUT = logic.C.OUT = logic.C.DOC = output
    sync.save(output/"INPUT_CONTRACT.json", dict(tasks=locked))
    runtime = factory.install(logic)
    guard()
    logic.Native.start(6,deadline)
    rows = {}
    try:
        assert logic.Native.worker["actor"] is None
        with patch.object(base,"translate",layout.translate):
            for task, item in locked.items():
                guard()
                try:
                    row = base.measure(logic.Native.worker,item,auth,delta,mujoco,np,
                                       refit_world,guard,forbid)
                    assert row["scene_sha256"] == auth["scene_sha256"]
                    rows[task] = row
                except AssertionError as exc:
                    origin = traceback.extract_tb(exc.__traceback__)[-1]
                    rows[task] = dict(rejected=str(exc) or origin.line,source=Path(origin.filename).name)
    finally:
        assert logic.Native.close() == os.getpid()
    guard()
    valid = [row for row in rows.values() if "scene_sha256" in row]
    integrations = {row["integration_sha256"] for row in scene["rows"].values()}
    integrations.update(row["integration_sha256"] for row in valid)
    qualified = len(integrations) == 8 and len(valid) == len(locked)
    assert mujoco.get_mjcb_control() is None
    return dict(state="OFF_AXIS_TRAINING_REPLAY_ROOTS_IDENTITY_MEASURED",qualified=qualified,
                qualified_count=len(valid),distinct_initial_integrations=len(integrations),rows=rows,
                scene_sha256=auth["scene_sha256"],delta_xy_m=auth["delta_xy_m"],
                shared_goal_roles=auth["shared_goal_roles"],runtime=runtime,mujoco_version=mujoco.__version__,
                native_physics_steps=0,optimizer_steps=0,model_calls=0,
                duration_contract=dict(native=0,physics=0,commands=0,resets=len(rows)),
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
