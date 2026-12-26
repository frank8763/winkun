"""Verify the native reset of a locked Stage two-cylinder northeast layout."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_alternating_cylinders_zero_step as legacy

runner, core, field = legacy.runner, legacy.core, legacy.field
DOC = runner.DOC.with_name("northeast_reentry_two_post_zero_step")
RUN = runner.RUN.with_name(DOC.name)
LOWER = (-7., -7.)
UPPER = (9., 9.)


def open_training_session(session_type, worker, job, root, guard, charge, audit):
    import mujoco
    from t665_native import Base
    import t881_off_axis_scene_identity_recovery as scene

    sys.path.insert(0, str(core.ROOT / "stage/experiments/t761_shared_native_transfer"))
    from t761_geometry import refit_world

    native = worker["owner"].E.N.K
    witness = worker["wrapper"]
    assert job["stage_field_xy"] == [list(LOWER), list(UPPER)]
    factory = field.field_factory(Base.F.BASE_TASK, native, witness, mujoco)
    with patch.multiple(field, LOWER=LOWER, UPPER=UPPER), patch.object(native.R, "task_env", factory):
        session = core.open_session(session_type, worker, job, guard, charge)
    try:
        before = core.inspect_reset(session)
        old, moved = {}, {}
        env = session.env
        for post in root["posts"]:
            guard()
            name = post["name"]
            geom = env.model.geom(name).id
            delta = np.asarray(post["xy"]) - env.data.geom_xpos[geom, :2]
            with patch.object(scene.original, "CIRCLE", name):
                original, translated = scene.translate(session, witness, native, delta, mujoco, np, refit_world)
            old[name], moved[name] = original.tolist(), translated.tolist()
        return session, before, old, moved, None
    except BaseException:
        session.close()
        raise


def inspect(session, worker, before, original, moved, root, static, atlas, height, auth, role, folder, guard):
    import mujoco

    env = session.env
    native = worker["owner"].E.N.K
    audit = role == "audit"
    after = core.inspect_reset(session)
    integral = native.R.integration(env).copy()
    assert before["scene_sha256"] == atlas["identity"]["scene_sha256"]
    assert before["integration_sha256"] == after["integration_sha256"] == core.sha(integral.tobytes())
    assert core.same(integral, session.initial) and after["goal_xy"] == before["goal_xy"] == root["goal"]
    np.testing.assert_allclose(after["actual_execution_pose"], [*root["start"], root["start_yaw_rad"]],
                               rtol=0., atol=1e-10)
    assert session.steps == env.step_count == env.data.time == 0 and not session.rows
    assert session.cap == env.max_steps == root["cap"]
    obstacles = dict(atlas["obstacles"])
    for post in root["posts"]:
        name = post["name"]
        assert original[name] == obstacles[name]["position"]
        np.testing.assert_allclose(moved[name], [*post["xy"], original[name][2]], rtol=0., atol=1e-12)
        obstacles[name] = dict(obstacles[name], position=moved[name])
    assert obstacles == legacy.inventory.geometry(env, mujoco, audit)
    first, second = (post["name"] for post in root["posts"])
    controls = legacy.contact_controls(env, env.model.geom(first).id, mujoco)
    contacts = {first: controls.pop("box_robot_contacts"),
                second: legacy.second_post_control(env, env.model.geom(second).id, mujoco)}
    qpos = env.data.qpos.copy()
    cols = [int(env.model.jnt_qposadr[env.model.joint(f"fr3_joint{i}").id]) for i in range(1, 8)]
    assert cols == list(range(13, 20)) and int(env.model.jnt_qposadr[0]) == 0
    domain = legacy.domain_violations(qpos, cols, np.asarray(height["reference_joint_positions"]),
                                      height["domain"], audit)
    footprint = legacy.initial_body(env, mujoco, root, obstacles, audit)
    boundary_gap = min((np.asarray(footprint["world_xy_lower_m"]) - LOWER).min(),
                       (UPPER - np.asarray(footprint["world_xy_upper_m"])).min())
    observation = session.packet().copy()
    assert observation.shape == (120,) and observation.dtype == np.float32 and np.isfinite(observation).all()
    assert core.same(observation[:48], env._lidar48()) and not observation[117:119].any()
    x, y, yaw = after["actual_execution_pose"]
    dx, dy = np.asarray(root["goal"]) - [x, y]
    bearing = math.atan2(dy, dx) - yaw
    target = [math.hypot(dx, dy)/10, math.sin(bearing), math.cos(bearing),
              (math.cos(yaw)*dx + math.sin(yaw)*dy)/10, (-math.sin(yaw)*dx + math.cos(yaw)*dy)/10]
    np.testing.assert_allclose(observation[48:53], target, rtol=0., atol=2e-6)
    rays = legacy.ray_readback(observation, after["actual_execution_pose"], obstacles, mujoco, audit)
    probe = static["echoes"][first][0]
    actual = rays[probe["ray"]]
    roles = legacy.match_role(root, after, legacy.eval_registry(auth), .65, audit)
    hi = UPPER[0]
    beyond = math.nextafter(hi, math.inf)
    with patch.multiple(field, LOWER=LOWER, UPPER=UPPER):
        boundary = field.boundary_summary([(hi, hi), (beyond, hi), (hi, beyond)], audit)
    gates = dict(no_contact=not env._collision(), boundary=boundary_gap > 0.,
                 boundary_scoring=boundary["first_by_side"] == dict(west=None, south=None, east=1, north=2),
                 posture=not domain, ground=controls["all_wheels_supported"], both_posts=all(contacts.values()),
                 distinct_scene=after["scene_sha256"] not in auth["known_scenes"],
                 distinct_integration=after["integration_sha256"] not in auth["known_integrals"],
                 role=not roles["exact"] and not roles["joint_near"], rays=all(r["verified"] for r in rays),
                 first_return=actual["predicted_surface"] == first
                 and abs(actual["measured_m"] - probe["distance_m"]) <= 2e-6)
    guard()
    assert core.inspect_reset(session) == after and core.same(integral, native.R.integration(env))
    core.write(folder / "ZERO_STEP.json", dict(reset=after, integral=integral.tolist(),
                                             observation=observation.tolist(), qpos=qpos.tolist()))
    return dict(gates=gates, qualified=all(gates.values()), reset=after, before=before, moved=moved, ground=controls,
                contacts=contacts, domain_violations=domain, boundary_gap_m=round(float(boundary_gap), 8),
                boundary_readback=boundary, rays=rays, first_post_return=actual, evaluation_metadata=roles)


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    deadline = progress["roles_deadline_epoch"]
    guard = runner.front.make_guard(deadline - 5, audit=True)
    root = core.read(core.ROOT / auth["root_file"])
    static, atlas, height = (core.read(core.ROOT / auth[key][role]) for key in
                             ("static", "geometry", "height_domain"))
    assert static["static_qualified"] and static["admit"] == "full" and static["root"] == root["id"]
    assert root["split"] == "training_only" and atlas["identity"] == height["identity"]
    job, = core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"] = [*root["start"], root["start_yaw_rad"]]
    job["stage_field_xy"] = [root["field_xy_m"]["lower"], root["field_xy_m"]["upper"]]
    from g_seed0_pressure import modules
    import mujoco

    _, logic, _, factory = modules()
    torch = logic.L.torch
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = core.forbid
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    folder = RUN / f"{role}_factory"
    folder.mkdir()
    runtime, session_type, worker = core.setup_native(logic, factory, folder, deadline)
    try:
        assert worker["actor"] is None
        session, before, old, moved, _ = open_training_session(
            session_type, worker, job, root, guard, core.forbid, role == "audit")
        try:
            result = inspect(session, worker, before, old, moved, root, static, atlas, height, auth, role, folder, guard)
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    return dict(state="STAGE_NORTHEAST_REENTRY_TWO_POST_ZERO_STEP_AUDITED",
                root=root["id"], field=job["stage_field_xy"], runtime=runtime, **result,
                native_initializations=1, native=0, native_physics_steps=0, model_calls=0,
                sampling_calls=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
