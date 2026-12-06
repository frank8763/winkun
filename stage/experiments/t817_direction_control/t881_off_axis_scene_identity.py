"""Qualify one previously specified XY geometry rule on the fixed Stage split."""

import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
import time
import traceback

from three_arm_backup import RECEIPT_STATE, sync
import t859_explicit_scene_geometry as prior


ROOT = prior.ROOT
DOC = prior.DOC.with_name("t881_off_axis_scene_identity")
RUN = prior.RUN.with_name(DOC.name)
LAYOUT_SOURCE = ROOT/"stage/docs/weekend_20261127_29/t755/PROPOSED_JOBS.json"
supervisor = prior.supervisor
original = prior.original
CIRCLE = "real_circle_obs_9"


def translate(session, witness, native, delta, mujoco, np, refit_world):
    env, model = session.env, session.env.model
    geom_kind = mujoco.mjtObj.mjOBJ_GEOM
    ids = [idx for idx in range(model.ngeom)
           if (mujoco.mj_id2name(model, geom_kind, idx) or "").startswith("real_circle_obs_")]
    assert len(ids) == 1 and mujoco.mj_id2name(model, geom_kind, ids[0]) == CIRCLE
    geom = ids[0]
    before = model.geom_pos.copy()
    before_world = env.data.geom_xpos[geom].copy()
    sizes = model.geom_size.copy()
    masks = model.geom_contype.copy(), model.geom_conaffinity.copy()
    integration = native.R.integration(env).copy()
    hp, hg, ht = witness.get(env)
    model.geom_pos[geom, :2] += delta
    refit_world(model, ids)
    state = mujoco.mjtState.mjSTATE_INTEGRATION
    mujoco.mj_setState(model, env.data, integration, state)
    mujoco.mj_forward(model, env.data)
    mujoco.mj_setState(model, env.data, integration, state)
    assert np.array_equal(integration, native.R.integration(env))
    unchanged = np.arange(model.ngeom) != geom
    assert np.array_equal(model.geom_pos[unchanged], before[unchanged])
    assert np.array_equal(model.geom_size, sizes)
    assert np.array_equal(model.geom_contype, masks[0]) and np.array_equal(model.geom_conaffinity, masks[1])
    translated_world = env.data.geom_xpos[geom].copy()
    np.testing.assert_allclose(translated_world-before_world, np.r_[delta, 0.], rtol=0., atol=1e-12)
    start, count = (int(model.body_bvhadr[0]), int(model.body_bvhnum[0]))
    leaf = [idx for idx in range(start, start+count)
            if model.bvh_nodeid[idx] == geom and (model.bvh_child[idx] == -1).all()]
    assert len(leaf) == 1 and np.array_equal(model.bvh_aabb[leaf[0], :3], translated_world)

    lidar = env._lidar48()
    frame = env._history_frame(lidar, *env._goal_state()[1:])
    for history in env.history:
        history[:8] = frame[:8]
    witness.events[id(env)] = deque([(history, pose.copy(), goal.copy(), float(clock))
                                     for history, pose, goal, clock in zip(env.history, hp, hg, ht, strict=True)],
                                    maxlen=48)
    session.obs = np.asarray(env._observation(update_history=False), np.float32)
    session.scene = native.C.model_hash(env)
    return before_world, translated_world


def measure(worker, item, auth, delta, mujoco, np, refit_world, guard, forbid):
    job, expected = item["job"], item["original_identity"]
    module = worker["module"]
    owner = worker["owner"]
    native = owner.E.N.K
    module.ACTIVE = dict(worker["original"], circle_shift_x_m=0.)
    session = owner.F.FieldSession(job, worker["native"], worker["create"], worker["wrapper"], guard, forbid)
    try:
        env = session.env
        baseline = session.packet()
        assert session.q is None and not session.hidden.any() and not session.rows
        assert session.scene == expected["scene_sha256"] == auth["narrow_scene_sha256"]
        assert original.sha(session.initial.tobytes()) == expected["integration_sha256"]
        assert original.sha(baseline.tobytes()) == expected["initial120_sha256"]
        assert session.goal.tolist() == expected["goal_xy"] and not env._collision()
        guard()
        before, after = translate(session, worker["wrapper"], native, delta, mujoco, np, refit_world)
        packet = session.packet()
        goal = env.goal_xy
        geom = env.model.geom(CIRCLE).id
        assert np.linalg.norm(after[:2]-goal) > env.model.geom_size[geom, 0] + .35
        assert session.scene not in (auth["narrow_scene_sha256"], auth["wide_scene_sha256"])
        assert np.array_equal(native.R.integration(env), session.initial)
        assert env.goal_xy.tolist() == session.goal.tolist() == expected["goal_xy"]
        assert session.steps == env.step_count == env.data.time == 0 and not session.rows
        assert not env._collision() and env.max_steps == session.cap == job["case"]["step_cap"]
        assert packet.shape == (120,) and packet.dtype == np.float32 and np.isfinite(packet).all()
        return dict(scene_sha256=session.scene,integration_sha256=expected["integration_sha256"],
                    initial120_sha256=original.sha(packet.tobytes()),goal_xy=goal.tolist(),
                    circle_before_xyz=before.tolist(),circle_after_xyz=after.tolist(),
                    original_observation_changed_columns=int((baseline.view(np.uint32) != packet.view(np.uint32)).sum()),
                    step_cap=session.cap,collision=False,integration=session.initial.tolist(),observation=packet.tolist())
    finally:
        session.close()


def solve(auth, audit):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time()+limit)

    def guard():
        if time.time() >= deadline:
            raise TimeoutError("Fixed scene identity cutoff")
        supervisor.check_resources()

    def forbid(*_args, **_kwargs):
        raise RuntimeError("Only zero-step identity initialization is permitted")

    assert sync.read(prior.DOC/"EXECUTION.json")["audit_pass"]
    assert sync.read(prior.DOC/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    rule = auth["layout_rule"]
    assert rule == sync.read(LAYOUT_SOURCE)["layout_rules"]["heldout_A"]
    locked = original.jobs(auth)
    assert len(locked) == auth["max_resets_per_role"] == 6

    import mujoco
    from g_seed0_pressure import modules

    sys.path.insert(0, str(ROOT/"stage/experiments/t761_shared_native_transfer"))
    from t761_geometry import refit_world

    guard()
    panel, logic, _, factory = modules()
    np, torch = logic.np, logic.L.torch
    delta = np.random.default_rng(rule["seed"]).uniform(-rule["translation_bound_m"],
                                                      rule["translation_bound_m"], (1, 2))[0]
    assert (delta != 0.).all()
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
    logic.Native.start(6, deadline)
    rows = {}
    try:
        assert logic.Native.worker["actor"] is None
        for task, item in locked.items():
            guard()
            try:
                rows[task] = measure(logic.Native.worker, item, auth, delta, mujoco, np, refit_world, guard, forbid)
            except AssertionError as exc:
                origin = traceback.extract_tb(exc.__traceback__)[-1]
                rows[task] = dict(rejected=str(exc) or origin.line, source=Path(origin.filename).name)
    finally:
        assert logic.Native.close() == os.getpid()
    guard()
    valid = [row for row in rows.values() if "scene_sha256" in row]
    disjoint = len({(row["integration_sha256"],tuple(row["goal_xy"])) for row in valid}) == len(locked)
    qualified = disjoint and len({row["scene_sha256"] for row in valid}) == 1
    assert mujoco.get_mjcb_control() is None
    return dict(state="OFF_AXIS_SCENE_IDENTITY_MEASURED",qualified=qualified,qualified_count=len(valid),
                reset_pairs_disjoint=disjoint,rows=rows,delta_xy_m=delta.tolist(),runtime=runtime,
                mujoco_version=mujoco.__version__,model_calls=0,native_physics_steps=0,optimizer_steps=0,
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
