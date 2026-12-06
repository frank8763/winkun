"""Qualify the fixed Stage cylinder shift on six preregistered reset roles."""

import argparse
import json
import os
from pathlib import Path
import time
import traceback

from three_arm_backup import RECEIPT_STATE, sync
import t851_zero_offset_scene_identity as original


ROOT = original.ROOT
DOC = original.DOC.with_name("t859_explicit_scene_geometry")
RUN = original.RUN.with_name("t859_explicit_scene_geometry")
PRIOR = original.DOC.with_name("t858_frozen_response_panel")
supervisor = original.supervisor


def measure(worker, job, expected, auth, mujoco, np, guard, forbid):
    module = worker["module"]
    module.ACTIVE = dict(worker["original"], circle_shift_x_m=0.)
    session = worker["owner"].F.FieldSession(job, worker["native"], worker["create"],
                                             worker["wrapper"], guard, forbid)
    try:
        env = session.env
        obstacle = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "real_circle_obs_9")
        assert obstacle >= 0 and int(env.model.geom_bodyid[obstacle]) == 0
        before = env.data.geom_xpos[obstacle].copy()
        assert session.scene == expected["scene_sha256"] == auth["narrow_scene_sha256"]
        assert original.sha(session.initial.tobytes()) == expected["integration_sha256"]
        assert original.sha(session.packet().tobytes()) == expected["initial120_sha256"]
        assert session.goal.tolist() == expected["goal_xy"]
        guard()
        # The geometry mutation is explicit, after both legacy reset paths.
        module.ACTIVE["circle_shift_x_m"] = auth["explicit_shift_m"]
        session.obs = module.widen(env, worker["wrapper"])
        native = worker["owner"].E.N.K
        scene = native.C.model_hash(env)
        after = env.data.geom_xpos[obstacle].copy()
        integration = native.R.integration(env)
        packet = session.packet()
        assert scene == auth["wide_scene_sha256"] and scene != session.scene
        np.testing.assert_allclose(after-before, [auth["explicit_shift_m"], 0., 0.], rtol=0, atol=1e-12)
        assert np.array_equal(integration, session.initial) and env.goal_xy.tolist() == expected["goal_xy"]
        assert session.steps == env.step_count == env.data.time == 0 and not session.rows
        assert not env._collision() and env.max_steps == session.cap == job["case"]["step_cap"]
        return dict(scene_sha256=scene, integration_sha256=original.sha(integration.tobytes()),
                    initial120_sha256=original.sha(packet.tobytes()), goal_xy=env.goal_xy.tolist(),
                    original_circle_xyz=before.tolist(), wide_circle_xyz=after.tolist(),
                    collision=False, cap=session.cap, integration=integration.tolist(), observation=packet.tolist())
    finally:
        session.close()


def solve(auth, audit):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    end = min(auth["stop_epoch"], time.time()+limit)

    def guard():
        if time.time() >= end:
            raise TimeoutError("T859 reset deadline")
        supervisor.check_resources()

    def forbid(*_args, **_kwargs):
        raise RuntimeError("T859 permits initialization only")

    assert sync.read(PRIOR/"EXECUTION.json")["audit_pass"]
    assert sync.read(PRIOR/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    assert auth["explicit_shift_m"] == original.read(original.COURSE)["circle_shift_x_m"] == .6
    locked = original.jobs(auth)
    assert len(locked) == auth["resets_per_role"] == 6
    import mujoco
    from g_seed0_pressure import modules

    panel, logic, _, factory = modules()
    torch = logic.L.torch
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
    logic.Native.start(6, end)
    rows = {}
    try:
        assert logic.Native.worker["actor"] is None
        for name, item in locked.items():
            guard()
            try:
                rows[name] = measure(logic.Native.worker, item["job"], item["original_identity"],
                                     auth, mujoco, logic.np, guard, forbid)
            except AssertionError as exc:
                where = traceback.extract_tb(exc.__traceback__)[-1]
                rows[name] = dict(rejected=str(exc) or where.line, source=Path(where.filename).name)
    finally:
        assert logic.Native.close() == os.getpid()
    guard()
    qualified_count = sum("scene_sha256" in row for row in rows.values())
    return dict(state="EXPLICIT_SHIFT_IDENTITY_MEASURED", qualified=qualified_count == len(locked),
                qualified_count=qualified_count, rows=rows, runtime=runtime, mujoco_version=mujoco.__version__,
                model_calls=0, native_physics_steps=0, optimizer_steps=0,
                duration_contract=dict(native=0, physics=0, commands=0, resets=len(rows)),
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
