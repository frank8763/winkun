"""Qualify the fixed northeast root on the original Stage reset at zero time."""

import argparse
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_northeast_cluster_full_clearance as full
from memory_weighted_north_suffix_ray_transition import ANGLES, MAX_RANGE, ray_box, ray_cylinder
from memory_weighted_south_inner_passage_footprint import footprint, halfwidths
from memory_weighted_training_geometry_inventory import geometry


CORE = full.CORE
SUPERVISOR = full.SUPERVISOR
DOC = full.DOC.with_name("northeast_cluster_zero_step")
RUN = full.RUN.with_name(DOC.name)
CLUSTER = {"real_rect_obs_5", *(f"real_circle_obs_{i}" for i in range(4, 8))}


def ray_readback(packet, pose, obstacles, mujoco, audit):
    x, y, yaw = pose
    origin = np.asarray([x + .48 * math.cos(yaw), y + .48 * math.sin(yaw), .36])
    records = []
    for i, relative in enumerate(ANGLES):
        angle = yaw + float(relative)
        direction = np.asarray([math.cos(angle), math.sin(angle), 0.])
        nearest, surface = MAX_RANGE, "RANGE_LIMIT"
        for name, shape in obstacles.items():
            assert shape["quaternion"] == [1., 0., 0., 0.]
            is_box = shape["kind"] == "box"
            center, size = np.asarray(shape["position"]), np.asarray(shape["size"])
            if audit:
                intersect = ray_box if is_box else ray_cylinder
                distance = intersect(origin, direction, center, size)
            else:
                geom = mujoco.mjtGeom.mjGEOM_BOX if is_box else mujoco.mjtGeom.mjGEOM_CYLINDER
                distance = mujoco.mju_rayGeom(center, np.eye(3).ravel(), size, origin, direction, geom)
            if 0 <= distance < nearest:
                nearest, surface = float(distance), name
        observed = MAX_RANGE * float(packet[i])
        residual = abs(nearest - observed)
        records.append(dict(ray=i, bearing_deg=round(math.degrees(float(relative)), 8), measured_m=round(observed, 8),
                            predicted_m=round(nearest, 8), residual_m=round(residual, 8),
                            predicted_surface=surface, verified=residual <= 2e-6))
    return records


def initial_footprint(env, mujoco, root, obstacles, audit):
    model, data = env.model, env.data
    indices = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in env.robot_body_ids
               and (model.geom_contype[i] or model.geom_conaffinity[i])]
    assert indices and root["start_yaw_rad"] == math.pi / 2
    centers = data.geom_xpos[indices, :2] - root["start"]
    widths = np.vstack([halfwidths(model, data, i, mujoco.mjtGeom, audit) for i in indices])
    # The locked heading is north, so local forward is +Y and left is -X.
    lo, hi = (centers - widths).min(axis=0), (centers + widths).max(axis=0)
    local_lo = np.asarray([lo[1], -hi[0]])
    local_hi = np.asarray([hi[1], -lo[0]])
    assert np.isfinite(np.concatenate((local_lo, local_hi))).all()
    gap = min(float((local_lo - full.PRIOR.BODY_LO).min()), float((full.PRIOR.BODY_HI - local_hi).min()))
    rest = footprint(env, mujoco, dict(root, goal=root["start"]), obstacles, audit)
    return dict(local_lower_m=local_lo.round(9).tolist(), local_upper_m=local_hi.round(9).tolist(),
                template_margin_m=round(gap, 9), inside_template=gap >= 0., **rest)


def measure(auth, root, atlas, audit, guard, deadline, role):
    from g_seed0_pressure import modules
    import mujoco

    _, logic, _, factory = modules()
    torch = logic.L.torch
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = CORE.forbid
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = CORE.forbid
    assert mujoco.get_mjcb_control() is None
    job, = CORE.jobs(dict(roots=[root]))
    job["fullfield_start_pose"] = [*root["start"], root["start_yaw_rad"]]
    folder = RUN / f"{role}_factory"
    folder.mkdir()
    guard()
    runtime, session_type, worker = CORE.setup_native(logic, factory, folder, deadline)
    try:
        assert worker["actor"] is None
        CORE.write(folder/"RESET_INTENT.json", dict(root=root["id"], cap=root["cap"], native_physics_max=0))
        session = CORE.open_session(session_type, worker, job, guard, CORE.forbid)
        try:
            env = session.env
            native = worker["owner"].E.N.K
            identity = CORE.inspect_reset(session)
            assert identity["scene_sha256"] == auth["scene_sha256"]
            assert identity["goal_xy"] == root["goal"] and session.cap == env.max_steps == root["cap"]
            pose = identity["actual_execution_pose"]
            np.testing.assert_allclose(pose, job["fullfield_start_pose"], atol=1e-10, rtol=0.)
            assert identity["native_steps"] == env.step_count == env.data.time == 0 and not session.rows
            integral = native.R.integration(env).copy()
            assert CORE.sha(integral.tobytes()) == identity["integration_sha256"]
            obstacles = geometry(env, mujoco, audit)
            assert obstacles == atlas["obstacles"] and len(obstacles) == 21
            packet = session.packet().copy()
            assert packet.dtype == np.float32 and packet.shape == (120,) and np.isfinite(packet).all()
            assert CORE.sha(packet.tobytes()) == identity["initial120_sha256"]
            assert not packet[117:119].any() and CORE.same(packet[:48], env._lidar48())
            dx, dy = np.asarray(root["goal"]) - pose[:2]
            distance = math.hypot(dx, dy)
            bearing = math.atan2(dy, dx) - pose[2]
            expected = [distance/10, math.sin(bearing), math.cos(bearing),
                        (math.cos(pose[2])*dx + math.sin(pose[2])*dy)/10,
                        (-math.sin(pose[2])*dx + math.cos(pose[2])*dy)/10]
            np.testing.assert_allclose(packet[48:53], expected, atol=2e-6, rtol=0.)
            rays = ray_readback(packet, pose, obstacles, mujoco, audit)
            body = initial_footprint(env, mujoco, root, obstacles, audit)
            contact = bool(env._collision())
            assert CORE.same(integral, native.R.integration(env)) and CORE.inspect_reset(session) == identity
            CORE.write(folder/"ZERO_STEP.json", dict(identity=identity, observation=packet.tolist(), integral=integral.tolist()))
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    return dict(reset=identity, runtime=runtime, body=body, rays=rays, initial_contact=contact)


def solve(auth, role, isolated):
    started = time.monotonic()
    deadline = min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"])
    guard = full.PRIOR.make_guard(deadline - 5, audit=True)
    audit = role == "audit"
    root = dict(CORE.read(CORE.ROOT / auth["root"]), cap=auth["cap"])
    assert root["split"] == "training_only"
    screening = CORE.read(CORE.ROOT / auth["screening"][role])
    assert screening["static_qualified"] and screening["root"] == root["id"]
    atlas = CORE.read(CORE.ROOT / auth["geometry"][role])
    result = measure(auth, root, atlas, audit, guard, deadline, role)
    body, rays = result["body"], result["rays"]
    sources = CORE.read(CORE.ROOT / auth["role_source"][role])["checked"]
    known = {item["integration_sha256"] for item in sources} | set(auth["archived_integrations"])
    match = full.PRIOR.match_role(root, result["reset"], full.PRIOR.eval_registry(auth), .65, audit)
    missing_rays = [ray["ray"] for ray in rays if not ray["verified"]]
    cluster_hits = [ray["ray"] for ray in rays if ray["verified"] and ray["predicted_surface"] in CLUSTER]
    gates = dict(training_lineage=result["reset"]["integration_sha256"] not in known,
                 role=not match["exact"] and not match["joint_near"],
                 clearance=not result["initial_contact"] and body["swept_planar_clearance_lower_m"] > 0,
                 body_template=body["inside_template"], observation=not missing_rays and bool(cluster_hits))
    guard()
    return dict(state="NORTHEAST_CLUSTER_ZERO_STEP_AUDITED", qualified=all(gates.values()), gates=gates,
                **result, evaluation_metadata=match, missing_rays=missing_rays, cluster_hits=cluster_hits,
                native_initializations=1, native=0, native_physics_steps=0, model_calls=0, sampling_calls=0,
                optimizer_steps=0, acceptance=0, elapsed_seconds=time.monotonic()-started,
                isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    arguments = parser.parse_args()
    auth = CORE.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if arguments.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        with patch.object(SUPERVISOR, "run_once", full.PRIOR.supervise_role):
            SUPERVISOR.main()
    else:
        role = "audit" if arguments.audit else "main"
        progress = CORE.read(RUN / "PROGRESS.json")
        gate = progress["role_isolation"][role]
        assert progress["supervisor_pid"] == os.getppid() and os.sched_getaffinity(0) == {14}
        assert gate["sampled_seconds"] >= 30 and auth["start_epoch"] <= gate["end_epoch"] < auth["stop_epoch"]
        isolated = gate["sampled_seconds"]
        if any(SUPERVISOR.overlapping_pids().values()):
            isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
        CORE.write(RUN / f"{role}_result.json", solve(auth, role, isolated))
