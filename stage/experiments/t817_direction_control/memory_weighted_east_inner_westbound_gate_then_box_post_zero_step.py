"""Zero-step identity of the locked westbound gate then box/post source."""

import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_midband_post_then_wall_gate_zero_step as construction
from memory_weighted_parallel_stage_pause import pause_on_overlap

baseline, original = construction.baseline, construction.original
runner, core = baseline.runner, baseline.core
DOC = construction.DOC.with_name("east_inner_westbound_gate_then_box_post_zero_step")
RUN = construction.RUN.with_name(DOC.name)
ENTRY = Path(__file__).resolve()
LOWER, UPPER = (-7., -9.), (9., 7.)


def open_training_session(session_type, worker, job, root, guard, charge, audit, *, evidence_folder=None):
    with patch.multiple(construction, RUN=RUN, LOWER=LOWER, UPPER=UPPER):
        return construction.open_training_session(session_type, worker, job, root, guard, charge,
                                                  audit, evidence_folder=evidence_folder)


def boundary_controls(audit):
    with patch.multiple(baseline, LOWER=LOWER, UPPER=UPPER):
        return baseline.boundary_controls(audit)


def inspect(session, worker, before, old, moved, root, source, atlas, height, auth, audit, folder, guard):
    import mujoco

    env, native = session.env, worker["owner"].E.N.K
    after = core.inspect_reset(session)
    integral = native.R.integration(env).copy()
    constructed = session.construction_evidence
    assert constructed["original_scene_sha256"] == atlas["identity"]["scene_sha256"]
    assert constructed["original_geometries"] == atlas["obstacles"]
    assert before["scene_sha256"] == after["scene_sha256"]
    assert before["integration_sha256"] == after["integration_sha256"] == core.sha(integral.tobytes())
    assert core.same(integral, session.initial) and after["goal_xy"] == before["goal_xy"] == root["goal"]
    np.testing.assert_allclose(after["actual_execution_pose"], [*root["start"], root["start_yaw_rad"]], rtol=0., atol=1e-10)
    assert session.steps == env.step_count == env.data.time == 0 and not session.rows
    assert session.cap == env.max_steps == root["cap"] and env.model.opt.timestep == .002
    expected = dict(atlas["obstacles"])
    for name, change in root["obstacles"].items():
        assert old[name] == expected[name]["position"]
        np.testing.assert_allclose(moved[name], [*change["xy"], old[name][2]], rtol=0., atol=1e-12)
        expected[name] = dict(expected[name], position=moved[name])
    obstacles = original.inventory.geometry(env, mujoco, audit)
    assert obstacles == expected
    leaves = baseline.matching_leaves(env, root["obstacles"])
    first_wall = root["early_gate_surfaces"][0]
    ground = original.contact_controls(env, env.model.geom(first_wall).id, mujoco)
    contacts = {first_wall: ground.pop("box_robot_contacts")}
    contacts.update({name: original.second_post_control(env, env.model.geom(name).id, mujoco)
                     for name in root["obstacles"] if name != first_wall})
    qpos = env.data.qpos.copy()
    columns = [int(env.model.jnt_qposadr[env.model.joint(f"fr3_joint{i}").id]) for i in range(1, 8)]
    assert columns == list(range(13, 20)) and int(env.model.jnt_qposadr[0]) == 0
    violations = original.domain_violations(qpos, columns, np.asarray(height["reference_joint_positions"]),
                                          height["domain"], audit)
    body = original.initial_body(env, mujoco, root, obstacles, audit)
    boundary = float(min((np.asarray(body["world_xy_lower_m"])-LOWER).min(),
                         (UPPER-np.asarray(body["world_xy_upper_m"])).min()))
    packet = session.packet().copy()
    assert packet.shape == (120,) and packet.dtype == np.float32 and np.isfinite(packet).all()
    assert core.same(packet[:48], env._lidar48()) and not packet[117:119].any()
    x, y, yaw = after["actual_execution_pose"]
    dx, dy = np.asarray(root["goal"])-[x, y]
    bearing = math.atan2(dy, dx)-yaw
    expected_goal = [math.hypot(dx, dy)/10, math.sin(bearing), math.cos(bearing),
                     (math.cos(yaw)*dx+math.sin(yaw)*dy)/10, (-math.sin(yaw)*dx+math.cos(yaw)*dy)/10]
    np.testing.assert_allclose(packet[48:53], expected_goal, rtol=0., atol=2e-6)
    rays = original.ray_readback(packet, after["actual_execution_pose"], obstacles, mujoco, audit)
    initial = source["packets"][0]
    role_match = original.match_role(root, after, original.eval_registry(auth), .65, audit)
    gates = dict(ground=ground["all_wheels_supported"], contacts=all(contacts.values()),
        empty_initial_contact=not env._collision(), boundary=boundary >= .30, posture=not violations,
        distinct_scene=after["scene_sha256"] not in auth["known_scenes"],
        distinct_integration=after["integration_sha256"] not in auth["known_integrals"],
        role=not role_match["exact"] and not role_match["joint_near"], rays=all(r["verified"] for r in rays))
    early_returns = {}
    for name in root["early_gate_surfaces"] + ["real_circle_obs_10"]:
        distance, beam = initial["first"][name]
        row = rays[beam]; early_returns[name] = row
        side = root["obstacles"][name]["side"]
        gates["early_" + name] = row["predicted_surface"] == name and 15. <= side*row["bearing_deg"] <= 80. \
            and abs(row["measured_m"]-distance) <= 2e-6
    box = "real_rect_obs_9"
    gates["later_box_absent_initially"] = not any(r["predicted_surface"] == box
        and 15. <= root["obstacles"][box]["side"]*r["bearing_deg"] <= 80.
        and r["measured_m"] <= 2.20 for r in rays)
    gates["static_packet_agreement"] = all(r["ray"] == i and r["bearing_deg"] == bearing
        and r["predicted_surface"] == surface and abs(r["measured_m"]-metres) <= 2e-6
        for r, (i, bearing, surface, metres) in zip(rays, initial["beams"], strict=True))
    role = "audit" if audit else "main"
    envelope = core.read(core.ROOT / auth["envelope"][role])
    lo, hi = (np.asarray(envelope["bounds"]["all_geometries"][k]) for k in ("lower_m", "upper_m"))
    world_lo, world_hi = np.asarray(root["start"])-hi, np.asarray(root["start"])-lo
    gates["inside_static_body_bounds"] = bool(np.all(np.asarray(body["world_xy_lower_m"]) >= world_lo)
        and np.all(np.asarray(body["world_xy_upper_m"]) <= world_hi))
    guard()
    assert core.inspect_reset(session) == after and core.same(integral, native.R.integration(env))
    core.write(folder / "ZERO_STEP.json", dict(reset=after, integral=integral.tolist(),
                                             observation=packet.tolist(), qpos=qpos.tolist()))
    return dict(gates=gates, qualified=all(gates.values()), before=before, reset=after, moved=moved,
        collision_tree_leaves=leaves, contacts=contacts, ground=ground, domain_violations=violations,
        boundary_m=round(boundary, 8), boundary_scoring=boundary_controls(audit), body=body, rays=rays,
        early_returns=early_returns, evaluation_metadata=role_match, construction=constructed)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role, = sys.argv[1:]
    root = core.read(core.ROOT / auth["root_file"])
    assert root["field_xy_m"] == {"lower": list(LOWER), "upper": list(UPPER)}
    assert root["start_yaw_rad"] == math.pi and len(root["obstacles"]) == 5
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY), patch.multiple(
        baseline, RUN=RUN, LOWER=LOWER, UPPER=UPPER, inspect=inspect,
        open_training_session=open_training_session
    ), patch.object(original, "eval_registry", construction.evaluation_identities):
        if role == "supervise":
            with pause_on_overlap(runner, RUN): runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            result = baseline.solve(auth, role)
            result["state"] = "STAGE_EAST_INNER_WESTBOUND_GATE_THEN_BOX_POST_ZERO_STEP_AUDITED"
            core.write(RUN / f"{role}_result.json", result)
