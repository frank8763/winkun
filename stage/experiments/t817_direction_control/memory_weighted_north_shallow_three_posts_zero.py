"""One native zero-step qualification of the audited shallow three-post root."""

import math
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_north_shallow_three_posts_static as static
import memory_weighted_east_midband_post_then_wall_gate_zero_step as construction
from memory_weighted_drive_domain_stop_contract import domain_violations
from memory_weighted_north_inner_southbound_zero_step import initial_body
from memory_weighted_north_suffix_ray_transition import ANGLES
from memory_weighted_remaining_endpoint_role_audit import match_role
from memory_weighted_training_geometry_inventory import geometry
from g_seed0_pressure import modules


cycle = static.cycle
core = construction.core
DOC = cycle.DOC / "north_shallow_three_posts_zero_step"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
ROOT_FILE = DOC / "ROOT.json"
ROLES = ("main", "audit")


def contact_pairs(data):
    return sorted({tuple(sorted((int(c.geom1), int(c.geom2)))) for c in data.contact[:data.ncon]})


def physical_controls(env, root, mujoco, guard):
    model, data = env.model, env.data
    floor, = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) == 0 and
              int(model.geom_type[i]) == mujoco.mjtGeom.mjGEOM_PLANE and
              (model.geom_contype[i] or model.geom_conaffinity[i])]
    wheels = [i for i in range(model.ngeom) if model.body(int(model.geom_bodyid[i])).name.endswith("_wheel")
              and (model.geom_contype[i] or model.geom_conaffinity[i])]
    ground = [i for i in wheels if tuple(sorted((i, floor))) in contact_pairs(data)]
    leaves = construction.matching_leaves(env, root["obstacles"])
    base, count = int(model.body_bvhadr[0]), int(model.body_bvhnum[0])
    children = model.bvh_child[base:base + count]
    chassis = model.geom("chassis_collision").id
    results = {}
    for name, spec in root["obstacles"].items():
        guard()
        geom = model.geom(name).id
        probe = mujoco.MjData(model)
        probe.qpos[:] = data.qpos
        probe.qpos[:2] = spec["xy"]
        mujoco.mj_fwdPosition(model, probe)
        assert probe.time == data.time == 0.
        pairs = [list(pair) for pair in contact_pairs(probe) if geom in pair]
        node = leaves[name]["id"] - base
        ancestors = []
        while node != 0:
            parent, = np.flatnonzero((children == node).any(axis=1))
            box = model.bvh_aabb[base + parent]
            for child in children[parent]:
                bounds = model.bvh_aabb[base + int(child)]
                assert np.all(box[:3] - box[3:] <= bounds[:3] - bounds[3:] + 1e-12)
                assert np.all(box[:3] + box[3:] >= bounds[:3] + bounds[3:] - 1e-12)
            node = int(parent)
            ancestors.append(base + node)
        results[name] = dict(center_xy_m=spec["xy"], touched_chassis=list(sorted((chassis, geom))) in pairs,
                             contacts=pairs, leaf=leaves[name], ancestors=ancestors)
    return dict(wheels=sorted(wheels), supporting_wheels=sorted(ground), floor_geom=floor,
                initial_pairs=contact_pairs(data), named_probes=results)


def native_rays(env, packet, static_packet, mujoco):
    x, y, yaw = env._pose()[:3]
    origin = np.array([x + .48 * math.cos(yaw), y + .48 * math.sin(yaw), .36])
    np.testing.assert_allclose(origin, static_packet["origin_xyz_m"], rtol=0., atol=1e-9)
    group, geom = np.ones(6, dtype=np.uint8), np.array([-1], dtype=np.int32)
    values = []
    for reference, relative in zip(static_packet["first_returns"], ANGLES, strict=True):
        heading = yaw + float(relative)
        direction = np.array([math.cos(heading), math.sin(heading), 0.])
        distance = mujoco.mj_ray(env.model, env.data, origin, direction, group, 1, env.base_body_id, geom)
        if distance < 0. or distance >= 6.:
            name, distance = "RANGE_LIMIT", 6.
        else:
            name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, int(geom[0]))
        index = reference["index"]
        assert np.float32(distance / 6.) == packet[index]
        residual = abs(float(packet[index]) * 6. - reference["distance_m"])
        values.append(dict(index=index, name=name, distance_m=round(float(packet[index]) * 6., 8),
                           residual_m=round(residual, 9),
                           passed=name == reference["first_surface"] and residual <= 2e-6))
    return values


def solve(auth, role):
    import mujoco

    guard = cycle.worker_guard(RUN, auth, role)
    audit = role == "audit"
    root = cycle.read(ROOT_FILE)
    source = cycle.read(cycle.ROOT / auth["static"][role])
    assert source["root"] == root["id"] and source["static_qualified"]
    atlas, height, top = (cycle.read(cycle.ROOT / root["archive_geometry_paths"][key][role])
                          for key in ("geometry", "height_domain", "topology"))
    assert atlas["identity"] == height["identity"] == top["identity"]
    lower, upper = root["field_xy_m"]["lower"], root["field_xy_m"]["upper"]
    job, = core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"] = root["reset"]["pose_xy_yaw"]
    job["stage_field_xy"] = [lower, upper]
    assert job["case"]["seed"] == root["seed"]
    assert mujoco.__version__ == "3.9.0" and mujoco.get_mjcb_control() is None
    _, logic, _, factory = modules()
    torch = logic.L.torch
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = core.forbid
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    folder = RUN / f"{role}_factory"
    folder.mkdir()
    cycle.write(folder / "RESET_INTENT.json", dict(root=root["id"], seed=root["seed"], native_physics_max=0))
    deadline = cycle.read(RUN / "PROGRESS.json")["roles_deadline_epoch"]
    _, session_type, worker = core.setup_native(logic, factory, folder, deadline)
    session = None
    try:
        assert worker["actor"] is None
        with patch.multiple(construction, LOWER=tuple(lower), UPPER=tuple(upper)):
            session, reset, _, _ = construction.open_training_session(session_type, worker, job, root, guard,
                core.forbid, audit, evidence_folder=folder)
        env, native = session.env, worker["owner"].E.N.K
        stable_state = native.R.integration(env).copy()
        history = tuple(np.asarray(value).copy() for value in session.w.get(env))
        packet = session.packet().copy()
        np.testing.assert_allclose(reset["actual_execution_pose"], job["fullfield_start_pose"], rtol=0., atol=1e-10)
        assert reset["goal_xy"] == root["goal"] and packet.shape == (120,) and packet.dtype == np.float32
        assert reset["integration_sha256"] == core.sha(stable_state.tobytes())
        assert reset["initial120_sha256"] == core.sha(packet.tobytes())
        assert stable_state.shape == (203,) and core.same(stable_state, session.initial)
        assert session.cap == env.max_steps == root["cap"] and env.model.opt.timestep == root["physics_step_s"]
        assert session.steps == env.step_count == env.data.time == 0 and not session.rows
        assert np.all(history[2] == 0.) and all(len(x) == 4 for x in history)
        assert core.same(packet[:48], env._lidar48()) and not packet[117:119].any()
        assert session.construction_evidence["original_scene_sha256"] == root["baseline_scene_sha256"]
        assert session.construction_evidence["original_geometries"] == atlas["obstacles"]
        obstacles = geometry(env, mujoco, audit)
        assert obstacles == source["obstacle_layout"]
        for shape in top["geometries"]:
            i = shape["id"]
            assert env.model.geom_type[i] == shape["type"] and env.model.geom_bodyid[i] == shape["body"]
            assert [int(env.model.geom_contype[i]), int(env.model.geom_conaffinity[i])] == shape["masks"]
            np.testing.assert_allclose(env.model.geom_size[i], shape["size_m"], rtol=0., atol=1e-9)
        qpos = env.data.qpos.copy()
        cols = [int(env.model.jnt_qposadr[env.model.joint(f"fr3_joint{i}").id]) for i in range(1, 8)]
        assert cols == list(range(13, 20))
        posture = domain_violations(qpos, cols, np.asarray(height["reference_joint_positions"]), height["domain"], audit)
        extent = initial_body(env, mujoco, root, obstacles, audit)
        boundary = round(float(min((np.asarray(extent["world_xy_lower_m"]) - lower).min(),
                                   (upper - np.asarray(extent["world_xy_upper_m"])).min())), 8)
        rays = native_rays(env, packet, source["packets"][0], mujoco)
        controls = physical_controls(env, root, mujoco, guard)
        match = match_role(root, reset, cycle.read(cycle.ROOT / auth["evaluation_ids"])["jobs"], .65, audit)
        assert all(core.same(a, np.asarray(b)) for a, b in zip(history, session.w.get(env), strict=True))
        assert core.inspect_reset(session) == reset and core.same(stable_state, native.R.integration(env))
        assert core.same(session.packet(), packet)
        gates = dict(field=boundary >= .30, collision_free=not env._collision(), posture=not posture,
                     four_wheels_supported=len(controls["wheels"]) == 4 and controls["wheels"] == controls["supporting_wheels"],
                     contacts=all(row["touched_chassis"] for row in controls["named_probes"].values()),
                     rays=all(row["passed"] for row in rays),
                     independent_scene=reset["scene_sha256"] not in auth["known_scenes"],
                     independent_initial=reset["integration_sha256"] not in auth["known_integrals"],
                     identity=not match["exact"] and not match["joint_near"])
        cycle.write(folder / "ZERO_STEP.json", dict(reset=reset, integral=stable_state.tolist(),
                    qpos=qpos.tolist(), packet=packet.tolist(), execution_history=[a.tolist() for a in history]))
    finally:
        if session is not None:
            session.close()
        assert logic.Native.close() == os.getpid()
    return dict(state="STAGE_NORTH_SHALLOW_THREE_POSTS_ZERO_AUDITED", root=root["id"],
                qualified=all(gates.values()), gates=gates, boundary_m=boundary, reset=reset,
                contacts=controls, rays=rays, extent=extent, posture=posture, evaluation=match,
                native_initializations=1, scratch_probes=3, native=0, native_physics_steps=0,
                model_calls=0, optimizer_steps=0)


def register():
    cycle.quiet()
    result_paths = [static.RUN / f"{role}_result.json" for role in ROLES]
    state = cycle.verified_close(static.DOC)
    assert state["state"] == "INDEPENDENT_AUDIT_PASS"
    assert result_paths[0].read_bytes() == result_paths[1].read_bytes()
    assert cycle.read(result_paths[0])["static_qualified"]
    inputs = set(cycle.verified_index(static.DOC, [static.ROOT_FILE, *result_paths, static.DOC / "EXECUTION.json"]))
    inputs |= {static.ROOT_FILE, *result_paths, static.DOC / "EXECUTION.json", static.DOC / "AUTHORIZATION.json"}
    root = cycle.read(static.ROOT_FILE)
    historic = cycle.DOC / "south_inner_terminal_wall_zero_step" / "AUTHORIZATION.json"
    known = cycle.read(historic)
    scenes, initials = set(known["known_scenes"]), set(known["known_integrals"])
    scenes.add(root["baseline_scene_sha256"])
    inputs.add(historic)
    for old_doc, old_run in ((cycle.DOC / "south_inner_terminal_wall_zero_step",
                             cycle.RUN / "south_inner_terminal_wall_zero_step"),
                             static.coverage.qualification.files("zero_step")):
        path = old_run / "main_result.json"
        inputs |= {path, *cycle.verified_index(old_doc, [path])}
        reset = cycle.read(path)["reset"]
        scenes.add(reset["scene_sha256"])
        initials.add(reset["integration_sha256"])
    locked_inputs = root["inputs_sha256"]
    for name, digest in locked_inputs.items():
        assert cycle.file_sha(cycle.ROOT / name) == digest
    inputs |= {cycle.ROOT / name for name in locked_inputs}
    # Pin the same dynamically loaded factory, runtime and geometry sources as the prior zero-step block.
    for name, digest in known["inputs_sha256"].items():
        if name.endswith((".py", ".xml")):
            assert not any(item in name for item in cycle.FORBIDDEN)
            path = cycle.ROOT / name
            assert cycle.file_sha(path) == digest, name
            inputs.add(path)
    inputs.add(cycle.ROOT / "stage/experiments/t761_shared_native_transfer/t761_geometry.py")
    if not ROOT_FILE.exists():
        shutil.copyfile(static.ROOT_FILE, ROOT_FILE)
    assert ROOT_FILE.read_bytes() == static.ROOT_FILE.read_bytes()
    inputs.add(ROOT_FILE)
    evaluation = cycle.read(static.coverage.qualification.BASE / "AUTHORIZATION.json")["evaluation_ids"]
    config = dict(root_file=str(ROOT_FILE.relative_to(cycle.ROOT)), evaluation_ids=evaluation,
                  known_scenes=sorted(scenes), known_integrals=sorted(initials),
                  static={role: str(path.relative_to(cycle.ROOT)) for role, path in zip(ROLES, result_paths, strict=True)})
    cycle.register(DOC, RUN, ENTRY, "stage-north-shallow-three-posts-zero-step", config, inputs, zero=True)


def findings(result, status):
    if result is None:
        status["qualification_state"] = "ZERO_STEP_INCOMPLETE"
        return "# 三柱原生零步缺测\n\n保留初始化意图、执行和原始日志。 [执行](EXECUTION.json)\n"
    failed = [k for k, v in result["gates"].items() if not v]
    status["qualification_state"] = "CLOSED_ZERO_STEP_FAILURE" if failed else "ZERO_STEP_PASS"
    if failed:
        cycle.write(DOC / "CLOSED_ROOT.json", dict(root=cycle.read(ROOT_FILE), failed_gates=failed))
    snapshots = [RUN / f"{role}_factory" / "ZERO_STEP.json" for role in ROLES]
    assert snapshots[0].read_bytes() == snapshots[1].read_bytes()
    residual = max(r["residual_m"] for r in result["rays"])
    return ("# 北侧浅斜三柱原生零步\n\n"
            f"通过 {sum(result['gates'].values())}/{len(result['gates'])} 门，失败门 {failed}。"
            f"全车场界余量 {result['boundary_m']:.8f} 米，48 束最大距离差 {residual*1e6:.3f} 微米。"
            "两份初积分、历史和首包逐字节一致。主冷各一次初始化及三次独立接触探针。"
            "零物理步、端点和学习。 [执行](EXECUTION.json)\n")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with patch.object(cycle, "READBACK", static.coverage.qualification.pair.volume.ENTRY):
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve)
