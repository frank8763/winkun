"""Check the declared eastbound reset and its full local observation at zero steps."""

import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_inner_staggered_posts_static as static
import memory_weighted_east_inner_westbound_gate_then_box_post_zero_step as previous
import memory_weighted_next_root_round as cycle


DOC, RUN = cycle.DOC / (static.NAME + "_zero_step"), cycle.RUN / (static.NAME + "_zero_step")
ENTRY = Path(__file__).resolve()
baseline, original, core = previous.baseline, previous.original, previous.core
LOWER, UPPER = previous.LOWER, previous.UPPER


def open_training_session(session_type, worker, job, root, guard, charge, audit, *, evidence_folder=None):
    if evidence_folder is None:
        evidence_folder = RUN / ("audit_factory" if audit else "main_factory")
    return previous.open_training_session(session_type, worker, job, root, guard, charge, audit,
                                          evidence_folder=evidence_folder)


def inspect(session, worker, before, old, moved, root, source, atlas, height, auth, audit, folder, guard):
    import mujoco

    env, native = session.env, worker["owner"].E.N.K
    after = core.inspect_reset(session)
    integral = native.R.integration(env).copy()
    construction = session.construction_evidence
    assert construction["original_scene_sha256"] == atlas["identity"]["scene_sha256"]
    assert construction["original_geometries"] == atlas["obstacles"]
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
    box = root["terminal_box"]
    ground = original.contact_controls(env, env.model.geom(box).id, mujoco)
    contacts = {box: ground.pop("box_robot_contacts")}
    contacts.update({n: original.second_post_control(env, env.model.geom(n).id, mujoco)
                     for n in root["obstacles"] if n != box})
    qpos = env.data.qpos.copy()
    columns = [int(env.model.jnt_qposadr[env.model.joint(f"fr3_joint{i}").id]) for i in range(1, 8)]
    assert columns == list(range(13, 20)) and int(env.model.jnt_qposadr[0]) == 0
    posture = original.domain_violations(qpos, columns, np.asarray(height["reference_joint_positions"]),
                                         height["domain"], audit)
    body = original.initial_body(env, mujoco, root, obstacles, audit)
    world_lo, world_hi = (np.asarray(body[k]) for k in ("world_xy_lower_m", "world_xy_upper_m"))
    boundary = float(min((world_lo-LOWER).min(), (UPPER-world_hi).min()))
    packet = session.packet().copy()
    assert packet.shape == (120,) and packet.dtype == np.float32 and np.isfinite(packet).all()
    assert core.same(packet[:48], env._lidar48()) and not packet[117:119].any()
    x, y, yaw = after["actual_execution_pose"]
    dx, dy = np.asarray(root["goal"])-[x,y]
    bearing = math.atan2(dy,dx)-yaw
    expected_goal = [math.hypot(dx,dy)/10, math.sin(bearing), math.cos(bearing),
                     (math.cos(yaw)*dx+math.sin(yaw)*dy)/10, (-math.sin(yaw)*dx+math.cos(yaw)*dy)/10]
    np.testing.assert_allclose(packet[48:53], expected_goal, rtol=0., atol=2e-6)
    rays = original.ray_readback(packet, after["actual_execution_pose"], obstacles, mujoco, audit)
    initial = source["packets"][0]
    registry = original.eval_registry(auth)
    match = original.match_role(root, after, registry, .65, audit)
    envelope = cycle.read(cycle.ROOT / auth["envelope"]["audit" if audit else "main"])
    bounds = envelope["bounds"]["all_geometries"]
    start = np.asarray(root["start"])
    gates = dict(ground=ground["all_wheels_supported"], contacts=all(contacts.values()),
        empty_initial_contact=not env._collision(), boundary=boundary >= .30, posture=not posture,
        distinct_scene=after["scene_sha256"] not in auth["known_scenes"],
        distinct_integration=after["integration_sha256"] not in auth["known_integrals"],
        role=not match["exact"] and not match["joint_near"],
        rays=all(r["verified"] for r in rays),
        static_packet_agreement=all(r["ray"] == i and r["bearing_deg"] == angle
            and r["predicted_surface"] == name and abs(r["measured_m"]-distance) <= 2e-6
            for r,(i,angle,name,distance) in zip(rays, initial["beams"], strict=True)),
        inside_static_body_bounds=bool((world_lo >= start+bounds["lower_m"]).all()
                                       and (world_hi <= start+bounds["upper_m"]).all()))
    early_witnesses = {}
    for name in root["early_surfaces"]:
        distance, number = initial["first"][name]
        ray = rays[number]
        side = root["obstacles"][name]["side"]
        early_witnesses[name] = ray
        gates[name + "_early"] = (ray["predicted_surface"] == name
            and 15. <= side*ray["bearing_deg"] <= 80. and abs(ray["measured_m"]-distance) <= 2e-6)
    for name in root["terminal_left_pair"]+[box]:
        side = root["obstacles"][name]["side"]
        gates[name + "_absent_initially"] = not any(
            r["predicted_surface"] == name and 15. <= side*r["bearing_deg"] <= 80.
            and r["measured_m"] <= 2.20 for r in rays)
    guard()
    assert core.inspect_reset(session) == after and core.same(integral, native.R.integration(env))
    cycle.write(folder / "ZERO_STEP.json", dict(reset=after, integral=integral.tolist(),
                                                observation=packet.tolist(), qpos=qpos.tolist()))
    return dict(gates=gates, qualified=all(gates.values()), before=before, reset=after, moved=moved,
                collision_tree_leaves=leaves, contacts=contacts, ground=ground, domain_violations=posture,
                boundary_m=round(boundary,8), boundary_scoring=previous.boundary_controls(audit), body=body,
                rays=rays, early_returns=early_witnesses, evaluation_metadata=match, construction=construction)


def solve(auth, role):
    assert cycle.read(static.ROOT_FILE)["field_xy_m"] == {"lower": list(LOWER), "upper": list(UPPER)}
    with patch.multiple(baseline, RUN=RUN, LOWER=LOWER, UPPER=UPPER, inspect=inspect,
                        open_training_session=open_training_session), patch.object(
                            original, "eval_registry", previous.construction.evaluation_identities):
        result = baseline.solve(auth, role)
    result["state"] = "STAGE_EAST_INNER_STAGGERED_POSTS_ZERO_STEP_AUDITED"
    return result


def register():
    cycle.verified_close(static.DOC)
    source = cycle.read(static.RUN / "main_result.json")
    assert source["static_qualified"]
    template = cycle.read(previous.DOC / "AUTHORIZATION.json")
    keys = ("geometry", "envelope", "height_domain", "evaluation_ids", "known_scenes", "known_integrals")
    config = {k: template[k] for k in keys}
    received = {}
    paths = set()
    for role in ("main", "audit"):
        path = previous.RUN / f"{role}_result.json"
        paths.add(path)
        reset = cycle.read(path)["reset"]
        config["known_scenes"] = sorted(set(config["known_scenes"]) | {reset["scene_sha256"]})
        config["known_integrals"] = sorted(set(config["known_integrals"]) | {reset["integration_sha256"]})
        received[role] = static.RUN / f"{role}_result.json"
    inputs = {cycle.ROOT / key for key in template["inputs_sha256"]}
    inputs |= (paths | set(received.values()) | {static.ROOT_FILE, previous.DOC / "AUTHORIZATION.json",
        *cycle.verified_index(previous.DOC, paths),
        *cycle.verified_index(static.DOC, [static.ROOT_FILE, *received.values(), static.DOC / "EXECUTION.json"])})
    config.update(root_file=str(static.ROOT_FILE.relative_to(cycle.ROOT)),
                  static={k: str(p.relative_to(cycle.ROOT)) for k,p in received.items()})
    cycle.register(DOC, RUN, ENTRY, "stage-memory-weighted-east-inner-staggered-zero", config, inputs, zero=True)


def findings(result, status):
    title = "# 东侧内带错列圆柱和末段箱体原生零步\n\n"
    if result is None:
        return title + "工程执行未完成，保留初始化尝试和原始日志。 [执行](EXECUTION.json)\n"
    assert (RUN/"main_factory/ZERO_STEP.json").read_bytes() == (RUN/"audit_factory/ZERO_STEP.json").read_bytes()
    status["qualification_state"] = "ZERO_STEP_PASS_PENDING_ENDPOINTS" if result["qualified"] else "CLOSED_ZERO_STEP_FAILURE"
    if not result["qualified"]:
        cycle.write(DOC / "CLOSED_ROOT.json", dict(root=cycle.read(static.ROOT_FILE), state="CLOSED_ZERO_STEP_FAILURE",
                    failed=[k for k,v in result["gates"].items() if not v]))
    gates = [f"- {key}：{'通过' if passed else '失败'}" for key, passed in result["gates"].items()]
    return (title + f"通过 {sum(result['gates'].values())}/{len(result['gates'])} 门。实际全车场界余量 "
            f"{result['boundary_m']:.6f} 米。每角色一次初始化，完整积分、首包及主冷结果逐字节一致。"
            "零回合、物理步、模型前向和学习。 [执行](EXECUTION.json)\n\n" + "\n".join(gates) + "\n")


if __name__ == "__main__":
    role, = sys.argv[1:]
    if role == "register":
        register()
    elif role == "close":
        cycle.close(DOC, RUN, ENTRY, findings)
    elif role == "recover_backup":
        cycle.archive(DOC, RUN, ENTRY, recovery=True)
    else:
        cycle.run_worker(DOC, RUN, ENTRY, role, solve)
