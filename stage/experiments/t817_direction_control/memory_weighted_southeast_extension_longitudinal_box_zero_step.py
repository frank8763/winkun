"""Verify the fixed south-extension reset using zero-time Stage state."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_training_geometry_inventory as inventory
import memory_weighted_west_extension_reset_contract as field
from memory_weighted_drive_domain_stop_contract import domain_violations
from memory_weighted_north_inner_southbound_zero_step import initial_body
from memory_weighted_northeast_cluster_zero_step import ray_readback
from memory_weighted_remaining_endpoint_role_audit import eval_registry, match_role

runner, core = field.runner, field.core
DOC = runner.DOC.with_name("southeast_extension_longitudinal_box_zero_step")
RUN = runner.RUN.with_name(DOC.name)


def refit_translated_box(model, geom, mujoco, audit):
    assert mujoco.__version__ == "3.9.0"
    assert model.geom_bodyid[geom] == 0 and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX
    assert np.array_equal(model.geom_quat[geom], [1., 0., 0., 0.])
    assert np.array_equal(model.geom_aabb[geom, :3], [0., 0., 0.])
    first, count = int(model.body_bvhadr[0]), int(model.body_bvhnum[0])
    nodes = model.bvh_child[first:first+count]
    leaves = np.flatnonzero(np.all(nodes == -1, axis=1) & (model.bvh_nodeid[first:first+count] == geom))
    leaf, = leaves.tolist()
    model.bvh_aabb[first+leaf, :3] = model.geom_pos[geom]
    node = leaf
    ancestors = []
    while node:
        parent, = np.flatnonzero(np.any(nodes == node, axis=1)).tolist()
        assert parent < node
        children = model.bvh_aabb[first+nodes[parent]]
        assert len(children) == 2 and np.all(nodes[parent] >= 0)
        lows, highs = children[:, :3] - children[:, 3:], children[:, :3] + children[:, 3:]
        lower = lows.min(axis=0)
        upper = highs.max(axis=0)
        center = (lower + upper)/2
        half = np.nextafter(np.maximum(center-lower, upper-center), np.inf)
        model.bvh_aabb[first+parent] = np.r_[center, half]
        if audit:
            for low, high in zip(lows, highs, strict=True):
                assert np.all(center-half <= low+1e-12) and np.all(center+half >= high-1e-12)
        node = parent
        ancestors.append(parent)
    assert ancestors and ancestors[-1] == 0
    return dict(world_leaf=first+leaf, ancestors=ancestors)


def contact_controls(env, geom, mujoco):
    model = env.model
    floor, = [i for i in range(model.ngeom) if model.geom_bodyid[i] == 0
              and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE
              and (model.geom_contype[i] or model.geom_conaffinity[i])]
    wheel_geoms = {
        i for i in range(model.ngeom)
        if model.body(int(model.geom_bodyid[i])).name.endswith("_wheel")
        and (model.geom_contype[i] or model.geom_conaffinity[i])
    }
    assert len(wheel_geoms) == 4
    ground, box = mujoco.MjData(model), mujoco.MjData(model)
    ground.qpos[:] = env.data.qpos
    ground.qpos[2] = .18
    box.qpos[:] = env.data.qpos
    box.qpos[:2] = env.data.geom_xpos[geom, :2]
    mujoco.mj_forward(model, ground)
    mujoco.mj_forward(model, box)
    assert ground.time == box.time == env.data.time == 0.
    support = set()
    box_hits = set()
    for row in ground.contact[:ground.ncon]:
        pair = {int(row.geom1), int(row.geom2)}
        if floor in pair:
            support.update(pair & wheel_geoms)
    for row in box.contact[:box.ncon]:
        pair = {int(row.geom1), int(row.geom2)}
        if geom in pair:
            box_hits.update(i for i in pair - {geom} if model.geom_bodyid[i] in env.robot_body_ids)
    return dict(ground_id=floor, ground_wheel_contacts=sorted(support), box_robot_contacts=sorted(box_hits),
                all_wheels_supported=support == wheel_geoms)


def open_training_session(session_type, worker, job, root, guard, charge, audit):
    import mujoco
    from t665_native import Base
    import t881_off_axis_scene_identity_recovery as scene

    native = worker["owner"].E.N.K
    witness = worker["wrapper"]
    lower, upper = map(tuple, job["stage_field_xy"])
    assert lower == (-7., -9.) and upper == (7., 7.)
    factory = field.field_factory(Base.F.BASE_TASK, native, witness, mujoco)
    with patch.multiple(field, LOWER=lower, UPPER=upper), patch.object(native.R, "task_env", factory):
        session = core.open_session(session_type, worker, job, guard, charge)
    try:
        before = core.inspect_reset(session)
        env = session.env
        name = root["obstacle"]
        geom = env.model.geom(name).id
        delta = np.asarray(root["obstacle_xy"]) - env.data.geom_xpos[geom, :2]
        bvh = {}

        def refit(model, changed):
            assert changed == [geom]
            bvh.update(refit_translated_box(model, geom, mujoco, audit))

        guard()
        with patch.object(scene.original, "CIRCLE", name):
            old, moved = scene.translate(session, witness, native, delta, mujoco, np, refit)
        return session, before, old.tolist(), moved.tolist(), bvh
    except BaseException:
        session.close()
        raise


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    deadline = progress["roles_deadline_epoch"]
    guard = runner.front.make_guard(deadline-5, audit=True)
    audit = role == "audit"
    root = core.read(core.ROOT / auth["root_file"])
    static = core.read(core.ROOT / auth["static"][role])
    atlas = core.read(core.ROOT / auth["geometry"][role])
    height = core.read(core.ROOT / auth["height_domain"][role])
    assert static["static_qualified"] and static["admit"] == "conditioned" and static["root"] == root["id"]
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
        session, before, old, moved, bvh = open_training_session(session_type, worker, job, root, guard, core.forbid, audit)
        try:
            after = core.inspect_reset(session)
            env = session.env
            native = worker["owner"].E.N.K
            integral = native.R.integration(env).copy()
            assert before["scene_sha256"] == atlas["identity"]["scene_sha256"]
            assert after["scene_sha256"] not in auth["known_scenes"]
            assert core.same(integral, session.initial)
            assert before["integration_sha256"] == after["integration_sha256"] == core.sha(integral.tobytes())
            np.testing.assert_allclose(after["actual_execution_pose"], job["fullfield_start_pose"], rtol=0., atol=1e-10)
            assert after["goal_xy"] == before["goal_xy"] == root["goal"]
            assert session.steps == env.step_count == env.data.time == 0 and not session.rows
            assert session.cap == env.max_steps == root["cap"]
            name = root["obstacle"]
            original = atlas["obstacles"]
            assert original[name]["position"] == old
            np.testing.assert_allclose(moved, static["new_obstacle_xyz"], rtol=0., atol=1e-12)
            obstacles = inventory.geometry(env, mujoco, audit)
            assert obstacles == dict(original, **{name: dict(original[name], position=moved)})
            assert int(env.model.jnt_qposadr[0]) == 0 and env.model.jnt_bodyid[0] == 1
            cols = [int(env.model.jnt_qposadr[env.model.joint(f"fr3_joint{i}").id]) for i in range(1, 8)]
            assert cols == [13, 14, 15, 16, 17, 18, 19]
            qpos = env.data.qpos.copy()
            violations = domain_violations(qpos, cols, np.array(height["reference_joint_positions"]), height["domain"], audit)
            footprint = initial_body(env, mujoco, root, obstacles, audit)
            lower, upper = map(np.asarray, job["stage_field_xy"])
            boundary_gap = float(min((np.asarray(footprint["world_xy_lower_m"])-lower).min(),
                                     (upper-np.asarray(footprint["world_xy_upper_m"])).min()))
            controls = contact_controls(env, env.model.geom(name).id, mujoco)
            observation = session.packet().copy()
            assert observation.shape == (120,) and observation.dtype == np.float32 and np.isfinite(observation).all()
            assert core.same(observation[:48], env._lidar48()) and not observation[117:119].any()
            x, y, yaw = after["actual_execution_pose"]
            dx, dy = np.array(root["goal"]) - [x, y]
            bearing = math.atan2(dy, dx) - yaw
            expected = [math.hypot(dx, dy)/10, math.sin(bearing), math.cos(bearing),
                        (math.cos(yaw)*dx + math.sin(yaw)*dy)/10, (-math.sin(yaw)*dx + math.cos(yaw)*dy)/10]
            np.testing.assert_allclose(observation[48:53], expected, rtol=0., atol=2e-6)
            rays = ray_readback(observation, after["actual_execution_pose"], obstacles, mujoco, audit)
            hit = static["early_right_returns"][0]
            beam = dict(beam=hit["ray"], distance_m=hit["distance_m"])
            actual = rays[beam["beam"]]
            roles = match_role(root, after, eval_registry(auth), .65, audit)
            gates = dict(no_contact=not env._collision(), boundary=boundary_gap > 0., posture=not violations,
                         ground=controls["all_wheels_supported"], box_bvh=bool(controls["box_robot_contacts"]),
                         distinct_integration=after["integration_sha256"] not in auth["known_integrals"],
                         role=not roles["exact"] and not roles["joint_near"], rays=all(row["verified"] for row in rays),
                         first_return=actual["predicted_surface"] == name and
                         abs(actual["measured_m"]-beam["distance_m"]) <= 2e-6)
            guard()
            assert core.inspect_reset(session) == after and core.same(integral, native.R.integration(env))
            core.write(folder/"ZERO_STEP.json", dict(reset=after, integral=integral.tolist(),
                                                     observation=observation.tolist(), qpos=qpos.tolist()))
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    return dict(state="STAGE_SOUTHEAST_EXTENSION_LONGITUDINAL_BOX_ZERO_STEP_AUDITED", root=root["id"],
                qualified=all(gates.values()), gates=gates, before=before, reset=after,
                field=job["stage_field_xy"], moved_obstacle_xyz=moved, bvh=bvh, contacts=controls,
                domain_violations=violations, base_z_m=float(qpos[2]), boundary_gap_m=round(boundary_gap, 8),
                rays=rays, evaluation_metadata=roles, runtime=runtime,
                native_initializations=1, native=0, native_physics_steps=0, model_calls=0,
                sampling=0, optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN / f"{role}_result.json", solve(auth, role))
