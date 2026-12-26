"""Check the fixed west-extension training reset before any policy decision."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_west_extension_reset_contract as field
import memory_weighted_training_geometry_inventory as inventory
from memory_weighted_north_inner_southbound_zero_step import initial_body
from memory_weighted_northeast_cluster_zero_step import ray_readback
from memory_weighted_remaining_endpoint_role_audit import eval_registry, match_role

runner, core = field.runner, field.core
DOC = runner.DOC.with_name("west_extension_southbound_zero_step")
RUN = runner.RUN.with_name(DOC.name)


def open_training_session(session_type, worker, job, root, guard, charge):
    """Build the one registered rectangular-field reset and relocate its cylinder."""
    import mujoco
    from t665_native import Base
    import t881_off_axis_scene_identity_recovery as scene

    sys.path.insert(0, str(core.ROOT / "stage/experiments/t761_shared_native_transfer"))
    from t761_geometry import refit_world

    native = worker["owner"].E.N.K
    witness = worker["wrapper"]
    factory = field.field_factory(Base.F.BASE_TASK, native, witness, mujoco)
    with patch.object(native.R, "task_env", factory):
        session = core.open_session(session_type, worker, job, guard, charge)
    try:
        before = core.inspect_reset(session)
        env = session.env
        name = root["obstacle"]
        assert name == "real_circle_obs_3"
        geom = env.model.geom(name).id
        delta = np.asarray(root["obstacle_xy"]) - env.data.geom_xpos[geom, :2]
        guard()
        with patch.object(scene.original, "CIRCLE", name):
            original, position = scene.translate(session, witness, native, delta, mujoco, np, refit_world)
        return session, before, original.tolist(), position.tolist()
    except BaseException:
        session.close()
        raise


def locked_job(root):
    job, = core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"] = [*root["start"], root["start_yaw_rad"]]
    job["stage_field_xy"] = [root["field_xy_m"]["lower"], root["field_xy_m"]["upper"]]
    return job


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    deadline = progress["roles_deadline_epoch"]
    guard = runner.front.make_guard(deadline - 5, audit=True)
    audit = role == "audit"
    root = core.read(core.ROOT / auth["root_file"])
    static = core.read(core.ROOT / auth["static"][role])
    atlas = core.read(core.ROOT / auth["atlas"][role])
    assert static["static_qualified"] and static["root"] == root["id"] and root["split"] == "training_only"
    job = locked_job(root)
    from g_seed0_pressure import modules
    import mujoco

    _, logic, _, factory = modules()
    torch = logic.L.torch
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    logic.L.make_actor = lambda: None
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = core.forbid
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    folder = RUN / f"{role}_factory"
    folder.mkdir()
    runtime, session_type, worker = core.setup_native(logic, factory, folder, deadline)
    try:
        assert worker["actor"] is None
        session, before, old_position, position = open_training_session(session_type, worker, job, root, guard, core.forbid)
        try:
            after = core.inspect_reset(session)
            env = session.env
            native = worker["owner"].E.N.K
            integration = native.R.integration(env).copy()
            assert after["integration_sha256"] == before["integration_sha256"] == core.sha(integration.tobytes())
            assert core.same(integration, session.initial)
            np.testing.assert_allclose(after["actual_execution_pose"], job["fullfield_start_pose"], atol=1e-10, rtol=0.)
            assert after["goal_xy"] == before["goal_xy"] == root["goal"]
            assert before["scene_sha256"] == atlas["identity"]["scene_sha256"]
            assert after["scene_sha256"] not in auth["known_scenes"]
            assert session.steps == env.step_count == env.data.time == 0 and not session.rows
            assert session.cap == env.max_steps == root["cap"]
            np.testing.assert_allclose(position, static["geometry"]["moved_obstacle_xyz"], atol=1e-12, rtol=0.)
            original = atlas["obstacles"]
            name = root["obstacle"]
            assert original[name]["position"] == old_position
            changed = inventory.geometry(env, mujoco, audit)
            assert changed == dict(original, **{name: dict(original[name], position=position)})
            observation = session.packet().copy()
            assert observation.shape == (120,) and observation.dtype == np.float32 and np.isfinite(observation).all()
            assert core.same(observation[:48], env._lidar48()) and not observation[117:119].any()
            x, y, yaw = after["actual_execution_pose"]
            dx, dy = np.array(root["goal"]) - [x, y]
            bearing = math.atan2(dy, dx) - yaw
            expected = [math.hypot(dx, dy)/10, math.sin(bearing), math.cos(bearing),
                        (math.cos(yaw)*dx + math.sin(yaw)*dy)/10, (-math.sin(yaw)*dx + math.cos(yaw)*dy)/10]
            np.testing.assert_allclose(observation[48:53], expected, rtol=0., atol=2e-6)
            rays = ray_readback(observation, after["actual_execution_pose"], changed, mujoco, audit)
            beam = static["geometry"]["first_return"]
            actual = rays[beam["beam"]]
            footprint = initial_body(env, mujoco, root, changed, audit)
            lower, upper = map(np.asarray, job["stage_field_xy"])
            boundary_gap = float(min((np.asarray(footprint["world_xy_lower_m"])-lower).min(),
                                     (upper-np.asarray(footprint["world_xy_upper_m"])).min()))
            roles = match_role(root, after, eval_registry(auth), .65, audit)
            gates = dict(no_contact=not env._collision(), boundary=boundary_gap > 0.,
                         distinct_integration=after["integration_sha256"] not in auth["known_integrals"],
                         role=not roles["exact"] and not roles["joint_near"],
                         all_rays=all(row["verified"] for row in rays),
                         first_return=actual["predicted_surface"] == name and
                         abs(actual["measured_m"] - beam["distance_m"]) <= 2e-6)
            guard()
            assert core.inspect_reset(session) == after and core.same(integration, native.R.integration(env))
            core.write(folder/"ZERO_STEP.json", dict(reset=after, integral=integration.tolist(),
                                                     observation=observation.tolist()))
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    return dict(state="STAGE_WEST_EXTENSION_SOUTHBOUND_ZERO_STEP_AUDITED", root=root["id"],
                qualified=all(gates.values()), gates=gates, before=before, reset=after,
                field=job["stage_field_xy"], original_obstacle_xyz=old_position, moved_obstacle_xyz=position,
                boundary_gap_m=round(boundary_gap, 8), rays=rays, evaluation_metadata=roles, runtime=runtime,
                native_initializations=1,native=0,native_physics_steps=0,model_calls=0,sampling_calls=0,
                optimizer_steps=0,acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role = sys.argv[1]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
