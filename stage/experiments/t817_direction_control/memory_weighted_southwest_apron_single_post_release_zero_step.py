"""Qualify the locked southwest single-post reset without advancing physics."""

import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_southeast_same_side_box_post_eastbound_zero_step as baseline
import memory_weighted_southwest_transverse_box_tip_zero_step as southwest

runner, core, field = baseline.runner, baseline.core, baseline.field
DOC = runner.DOC.with_name("southwest_apron_single_post_release_zero_step")
RUN = runner.RUN.with_name(DOC.name)
LOWER, UPPER = southwest.LOWER, southwest.UPPER


def open_training_session(session_type, worker, job, root, guard, charge, audit):
    obstacle = root["obstacle"]
    assert obstacle == "real_circle_obs_6"
    native_root = dict(root, obstacles={obstacle: dict(xy=root["obstacle_xy"], kind="cylinder")})
    with patch.multiple(baseline, LOWER=LOWER, UPPER=UPPER):
        return baseline.open_training_session(session_type, worker, job, native_root, guard, charge, audit)


def inspect(session, worker, before, old, moved, root, source, atlas, height, auth, audit, folder, guard):
    import mujoco

    original = baseline.original
    env, native = session.env, worker["owner"].E.N.K
    after = core.inspect_reset(session)
    integral = native.R.integration(env).copy()
    assert before["scene_sha256"] == atlas["identity"]["scene_sha256"]
    assert before["integration_sha256"] == after["integration_sha256"] == core.sha(integral.tobytes())
    assert core.same(integral, session.initial) and after["goal_xy"] == before["goal_xy"] == root["goal"]
    np.testing.assert_allclose(after["actual_execution_pose"], [*root["start"], root["start_yaw_rad"]],
                               rtol=0., atol=1e-10)
    assert session.steps == env.step_count == env.data.time == 0 and not session.rows
    assert session.cap == env.max_steps == root["cap"] and env.model.opt.timestep == .002
    post = root["obstacle"]
    expected = dict(atlas["obstacles"])
    assert old[post] == expected[post]["position"]
    np.testing.assert_allclose(moved[post], [*root["obstacle_xy"], old[post][2]], rtol=0., atol=1e-12)
    expected[post] = dict(expected[post], position=moved[post])
    obstacles = original.inventory.geometry(env, mujoco, audit)
    assert obstacles == expected
    leaves = baseline.matching_leaves(env, (post,))
    ground = original.contact_controls(env, env.model.geom(post).id, mujoco)

    qpos = env.data.qpos.copy()
    columns = [int(env.model.jnt_qposadr[env.model.joint(f"fr3_joint{i}").id]) for i in range(1, 8)]
    assert columns == list(range(13, 20)) and int(env.model.jnt_qposadr[0]) == 0
    violations = original.domain_violations(qpos, columns, np.asarray(height["reference_joint_positions"]),
                                            height["domain"], audit)
    body = original.initial_body(env, mujoco, root, obstacles, audit)
    boundary = float(min((np.asarray(body["world_xy_lower_m"]) - LOWER).min(),
                         (UPPER - np.asarray(body["world_xy_upper_m"])).min()))

    packet = session.packet().copy()
    assert packet.shape == (120,) and packet.dtype == np.float32 and np.isfinite(packet).all()
    assert core.same(packet[:48], env._lidar48()) and not packet[117:119].any()
    x, y, yaw = after["actual_execution_pose"]
    dx, dy = np.asarray(root["goal"]) - [x, y]
    bearing = math.atan2(dy, dx) - yaw
    expected_goal = [math.hypot(dx, dy)/10, math.sin(bearing), math.cos(bearing),
                     (math.cos(yaw)*dx + math.sin(yaw)*dy)/10, (-math.sin(yaw)*dx + math.cos(yaw)*dy)/10]
    np.testing.assert_allclose(packet[48:53], expected_goal, rtol=0., atol=2e-6)
    rays = original.ray_readback(packet, after["actual_execution_pose"], obstacles, mujoco, audit)
    beam, distance = source["echoes"][0][post]
    first_return = rays[beam]
    role_match = original.match_role(root, after, original.eval_registry(auth), .65, audit)
    with patch.multiple(baseline, LOWER=LOWER, UPPER=UPPER):
        boundary_scoring = baseline.boundary_controls(audit)
    gates = dict(ground=ground["all_wheels_supported"], post_contact_probe=bool(ground["box_robot_contacts"]),
                 empty_initial_contact=not env._collision(), boundary=boundary >= .30, posture=not violations,
                 distinct_scene=after["scene_sha256"] not in auth["known_scenes"],
                 distinct_integration=after["integration_sha256"] not in auth["known_integrals"],
                 role=not role_match["exact"] and not role_match["joint_near"],
                 rays=all(row["verified"] for row in rays), boundary_scoring=True,
                 early_post=first_return["predicted_surface"] == post
                 and abs(first_return["measured_m"] - distance) <= 2e-6)
    guard()
    assert core.inspect_reset(session) == after and core.same(integral, native.R.integration(env))
    core.write(folder / "ZERO_STEP.json", dict(reset=after, integral=integral.tolist(),
                                             observation=packet.tolist(), qpos=qpos.tolist()))
    return dict(gates=gates, qualified=all(gates.values()), before=before, reset=after, moved=moved,
                collision_tree_leaves=leaves, ground=ground, domain_violations=violations,
                boundary_m=round(boundary, 8), boundary_scoring=boundary_scoring, body=body,
                rays=rays, early_post_return=first_return, evaluation_metadata=role_match)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()), patch.multiple(
        baseline, RUN=RUN, open_training_session=open_training_session, inspect=inspect,
    ):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            result = baseline.solve(auth, role)
            result["state"] = "STAGE_SOUTHWEST_APRON_SINGLE_POST_RELEASE_ZERO_STEP_AUDITED"
            core.write(RUN / f"{role}_result.json", result)
