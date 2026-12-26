"""Certify the fixed offset-grid initial state and original first observation."""

import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_offset_grid_topology_zero as previous
import memory_weighted_east_midband_post_then_wall_gate_zero_step as construction
import memory_weighted_next_root_round as cycle
import memory_weighted_south_inner_terminal_wall_static as static


DOC, RUN = cycle.DOC / (static.NAME + "_zero_step"), cycle.RUN / (static.NAME + "_zero_step")
ENTRY = Path(__file__).resolve()
baseline, original, core = previous.baseline, previous.original, previous.core
def field_bounds(root):
    return tuple(root["field_xy_m"]["lower"]), tuple(root["field_xy_m"]["upper"])


def open_training_session(session_type, worker, job, root, guard, charge, audit, *, evidence_folder=None):
    folder = evidence_folder or RUN / ("audit_factory" if audit else "main_factory")
    assert folder.is_dir()
    cycle.write(folder / "RESET_INTENT.json", dict(root=root["id"], seed=root["seed"], cap=root["cap"]))
    lower, upper = field_bounds(root)
    with patch.multiple(construction, RUN=RUN, LOWER=lower, UPPER=upper):
        return construction.open_training_session(session_type, worker, job, root, guard, charge, audit,
                                                  evidence_folder=folder)


def inspect(session, worker, before, old, moved, root, source, atlas, height, auth, audit, folder, guard):
    import mujoco

    env, native = session.env, worker["owner"].E.N.K
    after = core.inspect_reset(session)
    integral = native.R.integration(env).copy()
    built = session.construction_evidence
    assert built["original_scene_sha256"] == atlas["identity"]["scene_sha256"]
    assert built["original_geometries"] == atlas["obstacles"]
    assert before == after and after["integration_sha256"] == core.sha(integral.tobytes())
    assert core.same(integral, session.initial) and after["goal_xy"] == root["goal"]
    np.testing.assert_allclose(after["actual_execution_pose"], [*root["start"], root["start_yaw_rad"]],
                               rtol=0., atol=1e-10)
    assert session.cap == env.max_steps == root["cap"] and env.model.opt.timestep == root["physics_step_s"]
    assert session.steps == env.step_count == env.data.time == 0 and not session.rows
    expected = dict(atlas["obstacles"])
    for name, change in root["obstacles"].items():
        assert old[name] == expected[name]["position"]
        np.testing.assert_allclose(moved[name], [*change["xy"], old[name][2]], rtol=0., atol=1e-12)
        expected[name] = dict(expected[name], position=moved[name])
    obstacles = original.inventory.geometry(env, mujoco, audit)
    assert obstacles == expected and len(obstacles) == 21
    leaves = baseline.matching_leaves(env, root["obstacles"])
    box = next(name for name, shape in root["obstacles"].items() if shape["kind"] == "box")
    ground = original.contact_controls(env, env.model.geom(box).id, mujoco)
    contacts = {box: ground.pop("box_robot_contacts")}
    contacts.update({name: original.second_post_control(env, env.model.geom(name).id, mujoco)
                     for name in root["obstacles"] if name != box})
    qpos = env.data.qpos.copy()
    columns = [int(env.model.jnt_qposadr[env.model.joint(f"fr3_joint{i}").id]) for i in range(1, 8)]
    assert columns == list(range(13, 20)) and int(env.model.jnt_qposadr[0]) == 0
    posture = original.domain_violations(qpos, columns, np.asarray(height["reference_joint_positions"]),
                                         height["domain"], audit)
    body = original.initial_body(env, mujoco, root, obstacles, audit)
    lo, hi = (np.asarray(body[k]) for k in ("world_xy_lower_m", "world_xy_upper_m"))
    lower, upper = field_bounds(root)
    boundary = float(min((lo-lower).min(), (upper-hi).min()))
    packet = session.packet().copy()
    assert packet.shape == (120,) and packet.dtype == np.float32 and np.isfinite(packet).all()
    assert core.same(packet[:48], env._lidar48()) and not packet[117:119].any()
    x, y, yaw = after["actual_execution_pose"]
    dx, dy = np.asarray(root["goal"])-[x, y]
    bearing = math.atan2(dy, dx)-yaw
    goal = [math.hypot(dx, dy)/10, math.sin(bearing), math.cos(bearing),
            (math.cos(yaw)*dx+math.sin(yaw)*dy)/10, (-math.sin(yaw)*dx+math.cos(yaw)*dy)/10]
    np.testing.assert_allclose(packet[48:53], goal, rtol=0., atol=2e-6)
    rays = original.ray_readback(packet, after["actual_execution_pose"], obstacles, mujoco, audit)
    initial = source["packets"][0]
    registry = original.eval_registry(auth)
    match = original.match_role(root, after, registry, .65, audit)
    envelope = cycle.read(cycle.ROOT / auth["envelope"]["audit" if audit else "main"])
    bounds = envelope["bounds"]["all_geometries"]
    start = np.asarray(root["start"])
    body_lo, body_hi = static.grid.rotate_bounds(np.asarray([bounds["lower_m"]]),
                                                np.asarray([bounds["upper_m"]]), root["direction"])
    gates = dict(ground=ground["all_wheels_supported"], contacts=all(contacts.values()),
        empty_initial_contact=not env._collision(), boundary=boundary >= .30, posture=not posture,
        distinct_scene=after["scene_sha256"] not in auth["known_scenes"],
        distinct_integration=after["integration_sha256"] not in auth["known_integrals"],
        role=not match["exact"] and not match["joint_near"], rays=all(r["verified"] for r in rays),
        static_packet_agreement=all(r["ray"] == i and r["bearing_deg"] == angle
            and r["predicted_surface"] == name and abs(r["measured_m"]-distance) <= 2e-6
            for r, (i, angle, name, distance) in zip(rays, initial["beams"], strict=True)),
        inside_static_body_bounds=bool((lo >= start+body_lo[0]).all()
                                       and (hi <= start+body_hi[0]).all()))
    early = {}
    for name in root["early_surfaces"]:
        distance, number = initial["first"][name]
        early[name] = ray = rays[number]
        side = root["obstacles"][name]["side"]
        gates[name+"_early"] = (ray["predicted_surface"] == name and 15. <= side*ray["bearing_deg"] <= 80.
                                 and abs(ray["measured_m"]-distance) <= 2e-6)
    for name in root["late_surfaces"]:
        side = root["obstacles"][name]["side"]
        gates[name+"_absent_initially"] = not any(
            r["predicted_surface"] == name and 15. <= side*r["bearing_deg"] <= 80.
            and r["measured_m"] <= 2.20 for r in rays)
    guard()
    assert core.inspect_reset(session) == after and core.same(integral, native.R.integration(env))
    with patch.multiple(baseline, LOWER=lower, UPPER=upper):
        scoring = baseline.boundary_controls(audit)
    cycle.write(folder / "ZERO_STEP.json", dict(reset=after, integral=integral.tolist(),
                                                observation=packet.tolist(), qpos=qpos.tolist()))
    return dict(gates=gates, qualified=all(gates.values()), before=before, reset=after, moved=moved,
                collision_tree_leaves=leaves, contacts=contacts, ground=ground, domain_violations=posture,
                boundary_m=round(boundary, 8), boundary_scoring=scoring, body=body, rays=rays,
                early_returns=early, evaluation_metadata=match, construction=built)


def solve(auth, role):
    root = cycle.read(static.ROOT_FILE)
    lower, upper = field_bounds(root)
    with patch.multiple(baseline, RUN=RUN, LOWER=lower, UPPER=upper, inspect=inspect,
                        open_training_session=open_training_session), patch.object(
                            original, "eval_registry", construction.evaluation_identities):
        result = baseline.solve(auth, role)
    result["state"] = "STAGE_SOUTH_INNER_TERMINAL_WALL_ZERO_STEP_AUDITED"
    return result


def register():
    cycle.verified_close(static.DOC)
    resume = static.DOC / "TRANSPORT_RESUME_LAUNCH.json"
    if resume.exists():
        assert cycle.exited(cycle.read(resume))["Result"] == "success"
        cycle.verified_index(static.DOC, [resume])
    cycle.verified_close(previous.DOC)
    assert cycle.read(static.RUN / "main_result.json")["static_qualified"]
    template = cycle.read(previous.DOC / "AUTHORIZATION.json")
    config = {k: template[k] for k in ("geometry", "envelope", "height_domain", "evaluation_ids",
                                       "known_scenes", "known_integrals")}
    old = [previous.RUN / f"{role}_result.json" for role in ("main", "audit")]
    for path in old:
        reset = cycle.read(path)["reset"]
        config["known_scenes"] = sorted(set(config["known_scenes"]) | {reset["scene_sha256"]})
        config["known_integrals"] = sorted(set(config["known_integrals"]) | {reset["integration_sha256"]})
    results = {role: static.RUN / f"{role}_result.json" for role in ("main", "audit")}
    static_files = [static.ROOT_FILE, *results.values(), static.DOC / "EXECUTION.json"]
    inputs = {cycle.ROOT / p for p in template["inputs_sha256"]}
    inputs |= {*old, *static_files, previous.DOC / "AUTHORIZATION.json", *cycle.verified_index(previous.DOC, old),
               *cycle.verified_index(static.DOC, static_files)}
    config.update(root_file=str(static.ROOT_FILE.relative_to(cycle.ROOT)),
                  static={role: str(p.relative_to(cycle.ROOT)) for role,p in results.items()})
    if resume.exists():
        inputs.add(resume)
    cycle.register(DOC, RUN, ENTRY, "stage-memory-weighted-south-inner-terminal-wall-zero", config, inputs, zero=True)


def findings(result, status):
    title = "# 南内带单侧末段墙的原生零步\n\n"
    if result is None:
        return title + "科学块未完成，保留初始化意图、原始日志和缺测。 [执行](EXECUTION.json)\n"
    assert (RUN/"main_factory/ZERO_STEP.json").read_bytes() == (RUN/"audit_factory/ZERO_STEP.json").read_bytes()
    status["qualification_state"] = "ZERO_STEP_PASS_PENDING_ENDPOINTS" if result["qualified"] else "CLOSED_ZERO_STEP_FAILURE"
    failed = [k for k,v in result["gates"].items() if not v]
    if failed:
        cycle.write(DOC / "CLOSED_ROOT.json", dict(root=cycle.read(static.ROOT_FILE),
                    state="CLOSED_ZERO_STEP_FAILURE", failed=failed))
    n = len(result["gates"])
    return (title + f"通过 {n-len(failed)}/{n} 门。实际全车场界余量 {result['boundary_m']:.8f} 米。"
            "主冷各一次初始化，完整初始积分、首包和判定逐字节一致。零回合、物理步、模型前向和学习。"
            f"失败门为 {failed}。 [执行](EXECUTION.json)\n")


if __name__ == "__main__":
    role, = sys.argv[1:]
    with patch.object(cycle, "READBACK", static.screen.screen.volume.ENTRY):
        if role == "register":
            register()
        elif role == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif role == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, role, solve)
