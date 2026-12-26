"""Validate a Stage-only rectangular field reset and its boundary observations."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_northeast_cluster_zero_step as zero
import memory_weighted_vehicle_envelope as runner

core = runner.core
DOC = runner.DOC.with_name("west_extension_reset_contract")
RUN = runner.RUN.with_name(DOC.name)
LOWER = (-9., -7.)
UPPER = (7., 7.)


def field_factory(base_task, native, witness, mujoco):
    """Build the registered field state before any native action."""
    def reset(create, job):
        assert job["stage_field_xy"] == [list(LOWER), list(UPPER)]
        task = deepcopy(job)
        task["case"]["distance_m"] = 6.
        env, _, actual = base_task(create, task)
        pose = np.asarray(job["fullfield_start_pose"], dtype=float)
        goal = np.asarray(job["fullfield_goal_xy"], dtype=float)
        for point in (pose[:2], goal):
            assert np.isfinite(point).all()
            assert np.all(point > LOWER) and np.all(point < UPPER)
        assert np.isfinite(pose[2])
        env.data.qpos[:2] = pose[:2]
        env.data.qpos[3:7] = [math.cos(pose[2]/2), 0., 0., math.sin(pose[2]/2)]
        env.data.qvel[:] = 0.
        env.data.ctrl[:] = 0.
        env.data.time = 0.
        env.step_count = 0
        env.prev_action = np.zeros(2, dtype=np.float32)
        mujoco.mj_forward(env.model, env.data)
        env.history.clear()
        env._observation(update_history=False)
        before = native.R.integration(env).copy()
        observation = witness.alternate(env, goal, witness.get(env))
        assert core.same(before, native.R.integration(env))
        from reset_contract import check_history
        check_history(*witness.get(env), pose, goal)
        assert not env._collision()
        env.max_steps = job["case"]["step_cap"]
        return env, observation, actual
    return reset


def boundary_summary(points, audit):
    names = ("west", "south", "east", "north")
    rows = np.asarray(points, dtype=np.float64)
    assert rows.ndim == 2 and rows.shape[1] == 2 and len(rows) and np.isfinite(rows).all()
    if audit:
        misses = zip(*[(x < LOWER[0], y < LOWER[1], x > UPPER[0], y > UPPER[1])
                       for x, y in rows], strict=True)
    else:
        misses = np.column_stack((rows < LOWER, rows > UPPER)).T
    first = {name: next((i for i, outside in enumerate(mask) if outside), None)
             for name, mask in zip(names, misses, strict=True)}
    events = [i for i in first.values() if i is not None]
    return dict(first_by_side=first, first_crossing=min(events, default=None),
                min_xy=rows.min(axis=0).tolist(), max_xy=rows.max(axis=0).tolist())


def synthetic(audit):
    inside = (-7.25, 0.)
    left, bottom = LOWER
    right, top = UPPER
    controls = (
        ([(left, bottom), (right, top)], dict(west=None, south=None, east=None, north=None)),
        ([inside, (math.nextafter(left, -math.inf), 0.), (inside[0], math.nextafter(top, math.inf))],
         dict(west=1, south=None, east=None, north=2)),
        ([inside, (math.nextafter(right, math.inf), math.nextafter(bottom, -math.inf)), inside],
         dict(west=None, south=1, east=1, north=None)),
    )
    records = []
    for points, expected in controls:
        row = boundary_summary(points, audit)
        assert row["first_by_side"] == expected
        records.append(row)
    return records


def solve(auth, role):
    progress = core.read(RUN / "PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    deadline = progress["roles_deadline_epoch"]
    guard = runner.front.make_guard(deadline - 5, audit=True)
    audit = role == "audit"
    from g_seed0_pressure import modules
    import mujoco

    _, logic, _, factory = modules()
    logic.L.make_actor = lambda: None
    torch = logic.L.torch
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = core.forbid
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    guard()
    tests = synthetic(audit)
    root = auth["diagnostic"]
    atlas = core.read(core.ROOT / auth["atlas"][role])
    job, = core.jobs(dict(roots=[root]))
    job["stage_field_xy"] = [list(LOWER), list(UPPER)]
    job["fullfield_start_pose"] = [*root["start"], 0.]
    work = RUN / f"{role}_factory"
    work.mkdir()
    runtime, session_type, worker = core.setup_native(logic, factory, work, deadline)
    from t665_native import Base
    assert worker["actor"] is None
    native = worker["owner"].E.N.K
    original = native.R.task_env
    try:
        factory_reset = field_factory(Base.F.BASE_TASK, native, worker["wrapper"], mujoco)
        with patch.object(native.R, "task_env", factory_reset):
            session = core.open_session(session_type, worker, job, guard, core.forbid)
        assert native.R.task_env is original
        try:
            env = session.env
            ident = core.inspect_reset(session)
            integration = native.R.integration(env).copy()
            assert ident["scene_sha256"] == atlas["identity"]["scene_sha256"]
            assert ident["goal_xy"] == root["goal"] and ident["actual_execution_pose"] == job["fullfield_start_pose"]
            assert session.steps == env.step_count == env.data.time == 0 and not session.rows
            assert session.cap == env.max_steps == root["cap"] and not env._collision()
            assert core.sha(integration.tobytes()) == ident["integration_sha256"]
            obstacles = runner.front.inventory.geometry(env, mujoco, audit)
            assert obstacles == atlas["obstacles"]
            packet = session.packet().copy()
            assert packet.shape == (120,) and packet.dtype == np.float32 and np.isfinite(packet).all()
            assert core.same(packet[:48], env._lidar48()) and not packet[117:119].any()
            distance = root["goal"][0] - root["start"][0]
            np.testing.assert_allclose(packet[48:53], (distance/10, 0., 1., distance/10, 0.), atol=2e-6, rtol=0.)
            rays = zero.ray_readback(packet, ident["actual_execution_pose"], obstacles, mujoco, audit)
            assert len(rays) == 48 and all(row["verified"] for row in rays)
            assert core.same(integration, native.R.integration(env)) and core.inspect_reset(session) == ident
            assert boundary_summary([root["start"]], audit)["first_crossing"] is None
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    guard()
    return dict(state="STAGE_WEST_EXTENSION_RESET_CONTRACT_AUDITED", reset=ident, field=job["stage_field_xy"],
                runtime=runtime, synthetic=tests, rays=rays, observation=packet.tolist(), positive_contact=False,
                native_initializations=1, native=0, native_physics_steps=0, model_calls=0, sampling_calls=0,
                optimizer_steps=0, acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC / "AUTHORIZATION.json")
    role = sys.argv[1]
    with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            core.write(RUN / f"{role}_result.json", solve(auth, role))
