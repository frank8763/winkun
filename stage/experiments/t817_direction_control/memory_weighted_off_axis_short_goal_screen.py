"""Check whether a fixed shifted cylinder can change archived T501 lidar inputs."""

import argparse
import inspect
import math
import os
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core


DOC = core.DOC / "off_axis_short_goal_screen"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
TASK = "t834_training_prefix_3"
MARGIN_METRES = 2e-6
LIDAR_RANGE = 6.0


def source(auth):
    narrow_control = core.DOC / "short_goal_control"
    assert core.read(narrow_control / "EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert core.read(narrow_control / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    for experiment in ("t883_off_axis_replay_roots_identity", "t884_off_axis_t786_training_nominal"):
        doc = core.DOC.parent / experiment
        assert core.read(doc / "EXECUTION.json")["audit_pass"]
        assert core.read(doc / "REMOTE_HEAD.json")["backup"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"

    shape = core.read(core.BASE_RUN.parent / "t883_off_axis_replay_roots_identity/main_result.json")["rows"][TASK]
    off_axis = core.read(core.BASE_RUN.parent / "t884_off_axis_t786_training_nominal/main_result.json")
    donor = next(row for row in off_axis["rows"] if row["task"] == TASK)
    assert donor["safe"] and off_axis["policy_sha256"] == auth["t786"]
    assert shape["scene_sha256"] == auth["off_axis_scene_sha256"]
    assert shape["original_observation_changed_columns"] == 0 and not shape["collision"]
    path = core.BASE_RUN / "short_goal_control/t501.npz"
    outcome = core.read(path.with_name("main_result.json"))["t501"]
    assert outcome["safe"] and core.sha(path.read_bytes()) == outcome["file_sha256"]
    with np.load(path, allow_pickle=False) as original:
        poses, states = original["poses"], original["states"]
        assert poses.shape == (132, 3) and states.shape == (132, 120)
        assert core.sha(states[0].tobytes()) == shape["initial120_sha256"]
        assert core.sha(original["initial_native_integration"].tobytes()) == shape["integration_sha256"]
        assert original["goal"].tolist() == shape["goal_xy"]
    return shape, poses, states


def cylinder(logic, factory, shape, audit, guard, deadline):
    import mujoco

    job = core.read(core.BASE_RUN.parent / "t837_deterministic_donor_goal/INPUT_CONTRACT.json")
    assert job["id"] == job["source_reset_id"] == TASK
    assert job["case"]["step_cap"] == shape["step_cap"] == 34697
    folder = RUN / ("audit_factory" if audit else "main_factory")
    folder.mkdir()
    _, session_type, worker = core.setup_native(logic, factory, folder, deadline)
    worker["module"].ACTIVE = dict(worker["original"], circle_shift_x_m=0.)
    try:
        session = session_type(job, worker["native"], worker["create"], worker["wrapper"], guard, core.forbid)
        try:
            reset = core.inspect_reset(session)
            assert all(reset[key] == value for key, value in job["initial_contract"].items())
            assert reset["initial120_sha256"] == shape["initial120_sha256"]
            assert reset["integration_sha256"] == shape["integration_sha256"]
            assert reset["goal_xy"] == shape["goal_xy"]
            env = session.env
            geom = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "real_circle_obs_9")
            assert geom >= 0 and env.model.geom_bodyid[geom] == 0
            assert env.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CYLINDER
            method = inspect.getsource(env._lidar48)
            for token in ("0.75 * math.pi", "48,", "max_range = 6.0", "0.48 * math.cos", "0.48 * math.sin", "0.36,"):
                assert token in method, token
            lidar = env._lidar48()
            assert core.same(lidar, session.packet()[:48])
            before = env.data.geom_xpos[geom].copy()
            matrix = env.data.geom_xmat[geom].copy()
            assert before.tolist() == shape["circle_before_xyz"]
            assert np.allclose(matrix.reshape(3, 3)[:, 2], [0., 0., 1.], rtol=0, atol=1e-12)
            size = env.model.geom_size[geom].copy()
            assert abs(.36 - before[2]) < size[1]
            assert shape["circle_after_xyz"][2] == before[2]
            assert session.steps == env.step_count == env.data.time == 0
            assert core.same(session.initial, worker["owner"].E.N.K.R.integration(env))
            return matrix, size, core.sha(method.encode())
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()


def engine_distance(center, matrix, size, origin, direction):
    import mujoco

    return float(mujoco.mju_rayGeom(center, matrix, size, origin, direction, mujoco.mjtGeom.mjGEOM_CYLINDER))


def analytic_distance(center, _matrix, size, origin, direction):
    relative = center[:2] - origin[:2]
    longitudinal = float(relative @ direction[:2])
    cross = float(relative[0] * direction[1] - relative[1] * direction[0])
    discriminant = float(size[0] ** 2 - cross ** 2)
    if discriminant < 0:
        return -1.
    half_chord = math.sqrt(discriminant)
    for distance in (longitudinal - half_chord, longitudinal + half_chord):
        if distance >= 0.:
            return distance
    return -1.


def compare(distance, center, matrix, size, poses, states, guard):
    angles = np.linspace(-.75 * math.pi, .75 * math.pi, 48, dtype=np.float32)
    hits, possible_hits = 0, []
    smallest_excess = math.inf
    center_ray_start = np.array([center[0] - 2., center[1], .36])
    assert abs(distance(center, matrix, size, center_ray_start, np.array([1., 0., 0.])) - (2. - size[0])) < 1e-10
    for row, ((x, y, yaw), lidar) in enumerate(zip(poses, states[:, :48], strict=True)):
        guard()
        origin = np.array([x + .48 * math.cos(yaw), y + .48 * math.sin(yaw), .36])
        for ray, relative in enumerate(angles):
            angle = yaw + float(relative)
            direction = np.array([math.cos(angle), math.sin(angle), 0.])
            hit = distance(center, matrix, size, origin, direction)
            if hit < 0.:
                continue
            hits += 1
            excess = hit - LIDAR_RANGE * float(lidar[ray])
            smallest_excess = min(excess, smallest_excess)
            if excess <= MARGIN_METRES:
                possible_hits.append([row, ray])
    return dict(cylinder_intersections=hits, possible_first_return_hits=len(possible_hits),
                first_possible=possible_hits[0] if possible_hits else None,
                minimum_excess_m=round(smallest_excess, 8) if hits else None)


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    start = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time() + limit)
    next_check = 0.

    def guard(physical=False):
        nonlocal next_check
        if physical:
            core.forbid()
        if time.time() >= deadline - 5:
            raise TimeoutError("Off-axis lidar screen cutoff")
        now = time.monotonic()
        if now >= next_check:
            SUPERVISOR.check_resources()
            next_check = now + .5

    import mujoco
    from g_seed0_pressure import modules

    _, logic, _, factory = modules()
    torch = logic.L.torch
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.optim.Adam.step = core.forbid
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    shape, poses, states = source(auth)
    matrix, size, lidar_hash = cylinder(logic, factory, shape, audit, guard, deadline)
    method = analytic_distance if audit else engine_distance
    results = {label:compare(method, np.array(shape[key]), matrix, size, poses, states, guard)
               for label, key in (("narrow", "circle_before_xyz"), ("off_axis", "circle_after_xyz"))}
    return dict(state="ARCHIVED_T501_OFF_AXIS_LIDAR_SCREEN", task=TASK, decision_rows=len(poses), rays_per_layout=len(poses)*48,
                radius_m=float(size[0]), half_height_m=float(size[1]), original_lidar_source_sha256=lidar_hash,
                results=results, informative_visibility=any(row["possible_first_return_hits"] for row in results.values()),
                native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-start, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", solve(auth, args.audit))
