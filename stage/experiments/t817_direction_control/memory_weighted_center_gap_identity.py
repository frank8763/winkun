"""Qualify the fixed eastbound center-gap training root without physics."""

import argparse
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_training_geometry_inventory import geometry


LABEL = "center_gap_identity"
DOC = core.DOC / LABEL
RUN = core.BASE_RUN / LABEL
SUPERVISOR = core.supervisor


def clearance(point, obstacles):
    distances = []
    for obstacle in obstacles.values():
        offset = np.abs(np.asarray(point) - obstacle["position"][:2])
        if obstacle["kind"] == "box":
            assert obstacle["quaternion"] == [1., 0., 0., 0.]
            gap = offset - obstacle["size"][:2]
            distances.append(float(np.linalg.norm(np.maximum(gap, 0.)) + min(max(gap), 0.)))
        else:
            distances.append(float(np.linalg.norm(offset) - obstacle["size"][0]))
    return min(distances)


def ray_hit(env, mujoco, geom, start, ray_index, audit):
    angle = np.linspace(-.75 * math.pi, .75 * math.pi, 48)[ray_index]
    origin = np.asarray([start[0] + .48, start[1], .36])
    direction = np.asarray([math.cos(angle), math.sin(angle), 0.])
    center, size = env.data.geom_xpos[geom], env.model.geom_size[geom]
    assert abs(origin[2] - center[2]) < size[1]
    if not audit:
        return mujoco.mju_rayGeom(center, env.data.geom_xmat[geom], size, origin, direction,
                                  mujoco.mjtGeom.mjGEOM_CYLINDER)
    delta = center[:2] - origin[:2]
    forward = float(delta @ direction[:2])
    lateral = float(delta @ [-direction[1], direction[0]])
    return forward - math.sqrt(size[0]**2 - lateral**2)


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time() + limit)

    def guard(*_args):
        if time.time() >= deadline - 5:
            raise TimeoutError("Center-gap zero-step cutoff")
        SUPERVISOR.check_resources()

    from g_seed0_pressure import modules
    from t881_off_axis_scene_identity_recovery import translate
    import mujoco

    sys.path.insert(0, str(core.ROOT / "stage/experiments/t761_shared_native_transfer"))
    from t761_geometry import refit_world

    _, logic, _, factory = modules()
    torch = logic.L.torch
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = core.forbid
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    assert mujoco.get_mjcb_control() is None
    root = core.read(DOC / "ROOT.json")
    baseline = core.read(core.BASE_RUN / "training_geometry_inventory/main_result.json")
    job, = core.jobs(dict(roots=[root]))
    folder = RUN / ("audit_factory" if audit else "main_factory")
    folder.mkdir()
    guard()
    runtime, session_type, worker = core.setup_native(logic, factory, folder, deadline)
    try:
        assert worker["actor"] is None
        session = core.open_session(session_type, worker, job, guard, core.forbid)
        try:
            env = session.env
            native = worker["owner"].E.N.K
            before = core.inspect_reset(session)
            assert before["scene_sha256"] == baseline["identity"]["scene_sha256"]
            np.testing.assert_allclose(before["actual_execution_pose"], [*root["start"], 0.], rtol=0., atol=1e-10)
            assert before["goal_xy"] == root["goal"] and not env._collision()
            obstacles = geometry(env, mujoco, audit)
            assert obstacles == baseline["obstacles"]
            cylinder = obstacles[root["cylinder"]]
            delta = np.asarray(root["cylinder_xy"]) - cylinder["position"][:2]
            packet_before = session.packet().copy()
            guard()
            _, actual_position = translate(session, worker["wrapper"], native, delta, mujoco, np, refit_world)
            np.testing.assert_allclose(actual_position[:2], root["cylinder_xy"], rtol=0., atol=1e-12)
            after = core.inspect_reset(session)
            changed = geometry(env, mujoco, audit)
            expected = dict(cylinder, position=actual_position.tolist())
            assert changed == dict(obstacles, **{root["cylinder"]: expected})
            assert after["scene_sha256"] not in auth["existing_scene_hashes"]
            assert after["integration_sha256"] == before["integration_sha256"]
            assert after["goal_xy"] == before["goal_xy"] and after["actual_execution_pose"] == before["actual_execution_pose"]
            assert session.steps == env.step_count == env.data.time == 0 and not session.rows
            assert not env._collision() and session.cap == env.max_steps == root["cap"]
            clearances = [clearance(point, changed) for point in (root["start"], root["goal"])]
            assert min(clearances) >= .65
            packet = session.packet()
            assert packet.shape == (120,) and np.isfinite(packet).all() and core.same(packet[:48], env._lidar48())
            ray_index = 23
            geom = env.model.geom(root["cylinder"]).id
            predicted = float(ray_hit(env, mujoco, geom, root["start"], ray_index, audit))
            measured = 6. * float(packet[ray_index])
            previous = 6. * float(packet_before[ray_index])
            assert 0 < predicted < previous - .1 and abs(measured - predicted) <= 2e-6
            assert not packet[117:119].any()
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    guard()
    return dict(state="TRAINING_CENTER_GAP_IDENTITY_QUALIFIED", identity=after, prior_identity=before,
                task=root["id"], cylinder_xyz=actual_position.tolist(), point_clearance_m=clearances,
                ray_index=ray_index, ray_before_m=previous, ray_after_m=measured, predicted_m=round(predicted, 8),
                runtime=runtime, zero_step_resets=1, native=0, model_calls=0, native_physics_steps=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        SUPERVISOR.save(f"{role}_result.json", solve(auth, args.audit))
