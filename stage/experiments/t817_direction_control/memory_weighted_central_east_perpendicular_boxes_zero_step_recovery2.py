"""Zero-step qualification of the central eastbound three-box training root."""

import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_southeast_same_side_box_post_eastbound_zero_step as baseline
from memory_weighted_east_outer_northbound_opposed_box_then_post_zero_step import evaluation_identities
from memory_weighted_parallel_stage_pause import pause_on_overlap
import memory_weighted_east_outer_northbound_opposed_box_then_post_zero_step_recovery as resume

runner, core, original = baseline.runner, baseline.core, baseline.original
DOC = baseline.DOC.with_name("central_east_perpendicular_boxes_zero_step_recovery2")
RUN = baseline.RUN.with_name(DOC.name)
LOWER, UPPER = (-9., -10.), (7., 7.)
matching_leaves = baseline.matching_leaves


def boundary_controls(audit):
    with patch.multiple(baseline, LOWER=LOWER, UPPER=UPPER):
        return baseline.boundary_controls(audit)


def open_training_session(session_type, worker, job, root, guard, charge, audit, *, evidence_folder=None):
    """Install the declared geometry before the declared collision-checked reset."""
    import mujoco
    from t665_native import Base

    evidence_folder = Path(evidence_folder) if evidence_folder is not None else RUN / ("audit_factory" if audit else "main_factory")
    evidence_folder = evidence_folder.resolve()
    assert evidence_folder.is_relative_to(core.BASE_RUN) and evidence_folder.is_dir()
    native, witness = worker["owner"].E.N.K, worker["wrapper"]
    construction = {}
    old, moved = {}, {}

    def staged_base(create, task):
        guard()
        env, observation, actual = Base.F.BASE_TASK(create, task)
        model = env.model
        construction["original_scene_sha256"] = native.C.model_hash(env)
        original_geometries = original.inventory.geometry(env, mujoco, audit)
        construction["original_geometries"] = original_geometries
        positions = model.geom_pos.copy()
        sizes = model.geom_size.copy()
        contype, conaffinity = model.geom_contype.copy(), model.geom_conaffinity.copy()
        initial = native.R.integration(env).copy()
        changed_ids = []
        for name, change in root["obstacles"].items():
            guard()
            assert change["kind"] == "box"
            geom = model.geom(name).id
            assert model.geom_bodyid[geom] == 0
            old[name] = env.data.geom_xpos[geom].copy().tolist()
            model.geom_pos[geom, :2] = change["xy"]
            baseline.refit_translated_box(model, geom, mujoco, audit)
            changed_ids.append(geom)
        mask = np.ones(model.ngeom, dtype=bool)
        mask[changed_ids] = False
        assert np.array_equal(model.geom_pos[mask], positions[mask])
        assert np.array_equal(model.geom_size, sizes)
        assert np.array_equal(model.geom_contype, contype)
        assert np.array_equal(model.geom_conaffinity, conaffinity)
        assert core.same(initial, native.R.integration(env))
        construction["changed_geom_ids"] = changed_ids
        construction["unchanged_sizes_masks_other_positions"] = True
        return env, observation, actual

    factory = baseline.field.field_factory(staged_base, native, witness, mujoco)
    with patch.multiple(baseline.field, LOWER=LOWER, UPPER=UPPER), patch.object(native.R, "task_env", factory):
        session = core.open_session(session_type, worker, job, guard, charge)
    try:
        for name, change in root["obstacles"].items():
            geom = session.env.model.geom(name).id
            moved[name] = session.env.data.geom_xpos[geom].copy().tolist()
            np.testing.assert_allclose(moved[name][:2], change["xy"], rtol=0., atol=1e-12)
        assert not session.env._collision()
        assert session.steps == session.env.step_count == session.env.data.time == 0
        session.construction_evidence = construction
        core.write(evidence_folder / "CONSTRUCTION.json", construction)
        return session, core.inspect_reset(session), old, moved
    except BaseException:
        session.close()
        raise


def inspect(session, worker, before, old, moved, root, source, atlas, height, auth, audit, folder, guard):
    import mujoco

    env,native = session.env,worker["owner"].E.N.K
    after = core.inspect_reset(session)
    integral = native.R.integration(env).copy()
    construction = session.construction_evidence
    assert construction["original_scene_sha256"] == atlas["identity"]["scene_sha256"]
    assert construction["original_geometries"] == atlas["obstacles"]
    assert before["scene_sha256"] == after["scene_sha256"]
    assert before["integration_sha256"]==after["integration_sha256"]==core.sha(integral.tobytes())
    assert core.same(integral,session.initial) and after["goal_xy"]==before["goal_xy"]==root["goal"]
    np.testing.assert_allclose(after["actual_execution_pose"],[*root["start"],root["start_yaw_rad"]],rtol=0.,atol=1e-10)
    assert session.steps==env.step_count==env.data.time==0 and not session.rows
    assert session.cap==env.max_steps==root["cap"] and env.model.opt.timestep==.002
    expected = dict(atlas["obstacles"])
    for name,change in root["obstacles"].items():
        assert old[name]==expected[name]["position"]
        np.testing.assert_allclose(moved[name],[*change["xy"],old[name][2]],rtol=0.,atol=1e-12)
        expected[name] = dict(expected[name],position=moved[name])
    obstacles = original.inventory.geometry(env,mujoco,audit)
    assert obstacles==expected
    leaves = matching_leaves(env,root["obstacles"])
    box, second_box, post = root["obstacles"]
    ground = original.contact_controls(env,env.model.geom(box).id,mujoco)
    contacts = {box: ground.pop("box_robot_contacts"),
                second_box: original.second_post_control(env, env.model.geom(second_box).id, mujoco),
                post: original.second_post_control(env, env.model.geom(post).id, mujoco)}

    qpos = env.data.qpos.copy()
    columns = [int(env.model.jnt_qposadr[env.model.joint(f"fr3_joint{i}").id]) for i in range(1,8)]
    assert columns==list(range(13,20)) and int(env.model.jnt_qposadr[0])==0
    violations = original.domain_violations(qpos,columns,np.asarray(height["reference_joint_positions"]),
                                            height["domain"],audit)
    body = original.initial_body(env,mujoco,root,obstacles,audit)
    boundary = float(min((np.asarray(body["world_xy_lower_m"])-LOWER).min(),
                         (UPPER-np.asarray(body["world_xy_upper_m"])).min()))
    packet = session.packet().copy()
    assert packet.shape==(120,) and packet.dtype==np.float32 and np.isfinite(packet).all()
    assert core.same(packet[:48],env._lidar48()) and not packet[117:119].any()
    x,y,yaw = after["actual_execution_pose"]
    dx,dy = np.asarray(root["goal"])-[x,y]
    bearing = math.atan2(dy,dx)-yaw
    expected_goal = [math.hypot(dx,dy)/10,math.sin(bearing),math.cos(bearing),
                     (math.cos(yaw)*dx+math.sin(yaw)*dy)/10,(-math.sin(yaw)*dx+math.cos(yaw)*dy)/10]
    np.testing.assert_allclose(packet[48:53],expected_goal,rtol=0.,atol=2e-6)
    rays = original.ray_readback(packet,after["actual_execution_pose"],obstacles,mujoco,audit)
    initial = source["packets"][0]
    distance, beam = initial["first"][box]
    target_return = rays[beam]
    role_match = original.match_role(root,after,original.eval_registry(auth),.65,audit)
    gates = dict(ground=ground["all_wheels_supported"],contacts=all(contacts.values()),
                 empty_initial_contact=not env._collision(),boundary=boundary>=.30,posture=not violations,
                 distinct_scene=after["scene_sha256"] not in auth["known_scenes"],
                 distinct_integration=after["integration_sha256"] not in auth["known_integrals"],
                 role=not role_match["exact"] and not role_match["joint_near"],
                 rays=all(row["verified"] for row in rays),
                 early_box=target_return["predicted_surface"]==box and abs(target_return["measured_m"]-distance)<=2e-6,
                 later_right_box_absent=not any(row["predicted_surface"]==post and -80.<=row["bearing_deg"]<=-15.
                                          and row["measured_m"]<=2.20 for row in rays))
    wall_distance, wall_beam = initial["first"][second_box]
    wall_ray = rays[wall_beam]
    gates["early_right_wall"] = (wall_ray["predicted_surface"] == second_box
        and -80. <= wall_ray["bearing_deg"] <= -15.
        and abs(wall_ray["measured_m"] - wall_distance) <= 2e-6)
    gates["static_packet_agreement"] = all(
        row["ray"] == index and row["bearing_deg"] == bearing and row["predicted_surface"] == surface
        and abs(row["measured_m"] - metres) <= 2e-6
        for row, (index, bearing, surface, metres) in zip(rays, initial["beams"], strict=True))
    role = "audit" if audit else "main"
    envelope = core.read(core.ROOT / auth["envelope"][role])
    lo, hi = (np.asarray(envelope["bounds"]["all_geometries"][key]) for key in ("lower_m", "upper_m"))
    world_lo, world_hi = np.asarray(root["start"]) + lo, np.asarray(root["start"]) + hi
    gates["inside_static_body_bounds"] = bool(
        np.all(np.asarray(body["world_xy_lower_m"]) >= world_lo)
        and np.all(np.asarray(body["world_xy_upper_m"]) <= world_hi))
    guard()
    assert core.inspect_reset(session)==after and core.same(integral,native.R.integration(env))
    core.write(folder/"ZERO_STEP.json",dict(reset=after,integral=integral.tolist(),observation=packet.tolist(),qpos=qpos.tolist()))
    return dict(gates=gates,qualified=all(gates.values()),before=before,reset=after,moved=moved,
                collision_tree_leaves=leaves,contacts=contacts,ground=ground,domain_violations=violations,
                boundary_m=round(boundary,8),boundary_scoring=boundary_controls(audit),
                body=body,rays=rays,early_box_return=target_return,evaluation_metadata=role_match,
                construction=construction)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    root = core.read(core.ROOT / auth["root_file"])
    assert root["field_xy_m"] == {"lower": list(LOWER), "upper": list(UPPER)}
    assert root["start_yaw_rad"] == 0. and len(root["obstacles"]) == 3
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()), patch.multiple(
        baseline, RUN=RUN, LOWER=LOWER, UPPER=UPPER, inspect=inspect,
        open_training_session=open_training_session
    ), patch.object(original, "eval_registry", evaluation_identities):
        if role == "supervise":
            with patch.multiple(resume, RUN=RUN, DOC=DOC, ENTRY=Path(__file__).resolve()):
                with patch.multiple(runner.supervisor, RUN=RUN, DOC=DOC, ENTRY=Path(__file__).resolve(),
                                    ENTRY_ARGS=("main",), PAUSE_ON_OVERLAP=True):
                    resume.supervise(auth)
        else:
            assert role == "main"
            result = baseline.solve(auth, role)
            result["state"] = "STAGE_CENTRAL_EAST_PERPENDICULAR_BOXES_ZERO_STEP_AUDITED"
            core.write(RUN / f"{role}_result.json", result)
