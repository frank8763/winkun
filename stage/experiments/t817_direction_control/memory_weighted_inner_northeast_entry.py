"""Screen one fixed northeast training reset before any rollout."""

import argparse
import inspect
import math
import os
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_identity import clearance
from memory_weighted_first_goal_response import observe
from memory_weighted_hold_guard import make_guard
from memory_weighted_south_wall_path_separation import scalar_clearance
from memory_weighted_west_flank_path_separation import distances


DOC = core.DOC / "inner_northeast_entry"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
SEGMENTS = 128


def reference_arc(root, offset, audit):
    start, goal = (np.asarray(root[key], dtype=np.float64) for key in ("start", "goal"))
    dx, dy = goal - start
    radius = float((dx * dx + dy * dy + 2 * offset * dx) / (2 * dy))
    assert dx > 0 and dy > 0 and root["start_yaw_rad"] == 0
    center = start + [-offset, radius]
    angle = math.atan2(goal[1] - center[1], goal[0] - center[0]) + math.atan2(radius, offset)
    assert 0 < angle < math.pi / 2
    headings = np.linspace(0, angle, SEGMENTS + 1)
    rho = math.hypot(radius, offset)
    if audit:
        polar = headings - math.atan2(radius, offset)
        points = center + rho * np.column_stack((np.cos(polar), np.sin(polar)))
    else:
        points = center + np.column_stack((offset * np.cos(headings) + radius * np.sin(headings),
                                           offset * np.sin(headings) - radius * np.cos(headings)))
    np.testing.assert_allclose(points[[0, -1]], [start, goal], atol=1e-10, rtol=0)
    return radius, points, rho * angle / (2 * SEGMENTS)


def screen_geometry(auth, root, baseline, audit, guard):
    vehicle = auth["vehicle"]
    radius, arc, half_segment = reference_arc(root, vehicle["rear_to_target_reference_m"], audit)
    obstacles = baseline["obstacles"]
    gaps = (scalar_clearance(p, obstacles) if audit else min(clearance(p, obstacles), 7 - max(abs(p))) for p in arc)
    static_gap = float(min(gaps)) - half_segment
    prior_gaps = {}
    for item in auth["prior_paths"]:
        guard()
        with np.load(core.ROOT / item["path"], allow_pickle=False) as data:
            assert data["scene"].item() == baseline["identity"]["scene_sha256"]
            assert data["end_flags"][-1].tolist() == item["end_flags"] and not data["end_flags"][:-1].any()
            assert core.same(data["next_poses"][:-1], data["poses"][1:])
            prior = np.vstack((data["poses"][:1, :2], data["next_poses"][:, :2])).astype(np.float64)
        separation = float(distances(arc, prior, guard, audit).min()) - half_segment
        prior_gaps[item["name"]] = round(separation, 8)
    first_guess = radius >= vehicle["commanded_rear_turn_radius_m"] and static_gap >= .65
    return dict(radius_m=round(radius, 8), static_clearance_lower_m=round(static_gap, 8),
                neighboring_routes_lower_m=prior_gaps,
                clear=bool(first_guess and all(gap > .65 for gap in prior_gaps.values())))


def nominal_goal_gap(goal, steer, vehicle, audit):
    x, y = goal
    if steer == 0:
        return abs(y)
    radius = vehicle["axle_m"] / math.tan(steer)
    offset = vehicle["rear_to_target_reference_m"]
    direction = math.copysign(1., radius)
    center = (-offset, radius)
    start_vector = (offset, -radius)
    goal_vector = (x + offset, y - radius)
    if audit:
        cross = start_vector[0] * goal_vector[1] - start_vector[1] * goal_vector[0]
        dot = start_vector[0] * goal_vector[0] + start_vector[1] * goal_vector[1]
        phase = math.atan2(cross, dot) * direction
    else:
        angle = math.atan2(*reversed(goal_vector)) - math.atan2(*reversed(start_vector))
        phase = math.atan2(math.sin(angle), math.cos(angle)) * direction
    if 0 <= phase <= math.pi / 2:
        numerator = x*x + 2*x*offset + y*y - 2*y*radius
        return float(abs(numerator) / (math.hypot(*start_vector) + math.hypot(*goal_vector)))
    last = (center[0] + abs(radius), center[1] + offset * direction)
    return min(math.hypot(x, y), math.dist(goal, last))


def evaluate_reset(auth, root, baseline, audit, guard, deadline):
    from g_seed0_pressure import modules
    import mujoco

    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    assert mujoco.get_mjcb_control() is None
    _, logic, _, factory = modules()
    first, second, _ = core.load_models(logic, auth)
    logic.L.make_actor = lambda: None
    job, = core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"] = [*root["start"], root["start_yaw_rad"]]
    folder = RUN / ("audit_factory" if audit else "main_factory")
    folder.mkdir()
    guard()
    _, session_type, worker = core.setup_native(logic, factory, folder, deadline)
    try:
        assert worker["actor"] is None
        session = core.open_session(session_type, worker, job, guard, core.forbid)
        try:
            env = session.env
            identity = core.inspect_reset(session)
            assert identity["scene_sha256"] == baseline["identity"]["scene_sha256"]
            assert identity["integration_sha256"] not in auth["excluded_reset_hashes"]
            np.testing.assert_allclose(identity["actual_execution_pose"], job["fullfield_start_pose"], atol=1e-10, rtol=0)
            assert identity["goal_xy"] == root["goal"] and not env._collision()
            assert session.steps == env.step_count == env.data.time == 0
            assert session.cap == env.max_steps == root["cap"] and not session.rows
            integration = worker["owner"].E.N.K.R.integration
            before = integration(env).copy()
            packet = session.packet().copy()
            assert packet.shape == (120,) and np.isfinite(packet).all() and not packet[117:119].any()
            assert core.same(packet[:48], env._lidar48())
            goal_offset = np.asarray(root["goal"]) - root["start"]
            angle = math.atan2(goal_offset[1], goal_offset[0])
            np.testing.assert_allclose(packet[48:51], [np.linalg.norm(goal_offset)/10, math.sin(angle), math.cos(angle)],
                                       atol=2e-6, rtol=0)
            commands, = observe(logic, (first, second), [(identity, packet)], audit, guard)
            assert np.isfinite(commands).all() and np.abs(commands).max() <= 1
            vehicle = auth["vehicle"]
            assert core.sha(inspect.getsource(env._policy_to_commands).encode()) == vehicle["command_source_sha256"]
            rows = []
            for role, command in zip(("T501", "T786"), commands, strict=True):
                mapped = [float(item) for item in env._policy_to_commands(command)]
                gap = nominal_goal_gap(goal_offset, mapped[0], vehicle, audit)
                rows.append(dict(role=role, command=command.tolist(), mapped=mapped,
                                 nominal_goal_center_gap_m=round(gap, 8), forward=mapped[1] > 0,
                                 intersects_goal_disk=bool(mapped[1] > 0 and gap <= .20)))
            assert core.same(before, integration(env)) and core.inspect_reset(session) == identity
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    return identity, rows


def solve(auth, audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time() + limit)
    guard = make_guard(deadline - 5, audit=True)
    root = core.read(DOC / "ROOT.json")
    assert root["split"] == "training_only"
    for key in ("start", "goal"):
        assert all(math.dist(root[key], point) > .65 for point in auth[f"excluded_{key}s"])
    source = core.BASE_RUN / "training_geometry_inventory"
    baseline = core.read(source / ("audit_result.json" if audit else "main_result.json"))
    geometry = screen_geometry(auth, root, baseline, audit, guard)
    identity, rows = evaluate_reset(auth, root, baseline, audit, guard, deadline) if geometry["clear"] else (None, [])
    passes = bool(rows and all(row["forward"] for row in rows) and
                  not rows[0]["intersects_goal_disk"] and rows[1]["intersects_goal_disk"])
    guard()
    return dict(state="INNER_NORTHEAST_ENTRY_SCREENED", geometry=geometry, reset=identity, rows=rows,
                eligible_for_native_registration=passes, native_initializations=int(identity is not None),
                native=0, native_physics_steps=0, model_calls=len(rows), optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolation)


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
        core.write(RUN / f"{role}_result.json", solve(auth, args.audit))
