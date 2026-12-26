"""Qualify a single fixed right-hand approach reset without stepping physics."""

import argparse
import math
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_identity import clearance
from memory_weighted_hold_guard import make_guard
from memory_weighted_training_geometry_inventory import geometry


DOC = core.DOC / "right_side_approach_identity"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
ARC_SEGMENTS = 128


def arc_summary(start, target, vehicle, obstacles, audit):
    x, y = (b-a for a, b in zip(start, target, strict=True))
    offset = vehicle["rear_to_target_reference_m"]
    radius = (x*x+y*y+2*offset*x)/(-2*y)
    rho = math.hypot(offset, radius)
    assert x > 0 and y < 0
    center = (start[0]-offset, start[1]-radius)
    initial = math.atan2(radius, offset)
    final = math.atan2(target[1]-center[1], target[0]-center[0])
    angle = initial-final
    assert 0. < angle < math.pi/2
    assert math.isclose(math.dist(target, center), rho, abs_tol=1e-12)
    headings = np.linspace(0., angle, ARC_SEGMENTS+1)
    if audit:
        points = [[center[0]+rho*math.cos(initial-t), center[1]+rho*math.sin(initial-t)] for t in headings]
    else:
        points = np.column_stack((center[0]+offset*np.cos(headings)+radius*np.sin(headings),
                                  center[1]-offset*np.sin(headings)+radius*np.cos(headings)))
    np.testing.assert_allclose(points[0], start, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(points[-1], target, atol=1e-12, rtol=0.)
    measured = min(min(clearance(p, obstacles),7.-max(abs(p[0]),abs(p[1]))) for p in points)
    lower = measured-rho*angle/(2*ARC_SEGMENTS)
    return dict(radius_m=round(radius,8), angle_deg=round(math.degrees(angle),8),
                initial_range_m=round(math.hypot(x,y),8), initial_target_angle_deg=round(math.degrees(math.atan2(y,x)),8),
                minimum_reference_arc_clearance_lower_bound_m=round(lower,8),
                qualified=radius >= vehicle["commanded_rear_turn_radius_m"] and lower >= .65)


def solve(auth, audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time()+limit)
    guard = make_guard(deadline-5, audit=True)
    from g_seed0_pressure import modules
    import mujoco

    root = core.read(DOC / "ROOT.json")
    assert root["split"] == "training_only" and root["start_yaw_rad"] == 0.
    assert root["start"] not in auth["excluded_starts"] and root["goal"] not in auth["excluded_goals"]
    baseline = core.read(core.BASE_RUN / "training_geometry_inventory/main_result.json")
    job, = core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"] = [*root["start"], root["start_yaw_rad"]]
    guard()
    _, logic, _, factory = modules()
    torch = logic.L.torch
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = core.forbid
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    assert mujoco.get_mjcb_control() is None
    folder = RUN / ("audit_factory" if audit else "main_factory")
    folder.mkdir()
    runtime, session_type, worker = core.setup_native(logic, factory, folder, deadline)
    try:
        assert worker["actor"] is None
        session = core.open_session(session_type, worker, job, guard, core.forbid)
        try:
            env = session.env
            identity = core.inspect_reset(session)
            assert identity["scene_sha256"] == baseline["identity"]["scene_sha256"]
            assert identity["integration_sha256"] not in auth["excluded_reset_hashes"]
            np.testing.assert_allclose(identity["actual_execution_pose"],job["fullfield_start_pose"],atol=1e-10,rtol=0.)
            assert identity["goal_xy"] == root["goal"]
            assert session.steps == env.step_count == env.data.time == 0 and not session.rows and not env._collision()
            assert session.cap == env.max_steps == root["cap"]
            before = worker["owner"].E.N.K.R.integration(env).copy()
            obstacles = geometry(env, mujoco, audit)
            assert obstacles == baseline["obstacles"]
            arc = arc_summary(root["start"],root["goal"],auth["vehicle"],obstacles,audit)
            packet = session.packet()
            assert packet.shape == (120,) and np.isfinite(packet).all() and not packet[117:119].any()
            bearing = math.radians(arc["initial_target_angle_deg"])
            np.testing.assert_allclose(packet[48:51],[arc["initial_range_m"]/10,math.sin(bearing),math.cos(bearing)],atol=2e-6,rtol=0.)
            assert core.same(before,worker["owner"].E.N.K.R.integration(env)) and core.inspect_reset(session)==identity
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    guard()
    return dict(state="RIGHT_SIDE_APPROACH_ZERO_STEP_IDENTITY", root=root["id"], reset=identity, runtime=runtime,
                arc=arc, native_initializations=1, native=0, native_physics_steps=0, model_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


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
        core.write(RUN / f"{role}_result.json", solve(auth,args.audit))
