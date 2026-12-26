"""Qualify one close southbound training root without advancing physics."""

import argparse
import inspect
import math
import os
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_collision_trace import RAYS
from memory_weighted_hold_guard import make_guard
from memory_weighted_northwest_lineage_screen import lower_bound, read_route
from memory_weighted_off_axis_short_goal_screen import analytic_distance, engine_distance
from memory_weighted_south_inner_passage_footprint import footprint
from memory_weighted_t792_archive_qualification import identity as t792_identity
from memory_weighted_t792_single_hold_prefix import record as t792_record
from memory_weighted_t792_single_hold_prefix import terminal
from memory_weighted_training_geometry_inventory import geometry
from memory_weighted_west_flank_path_separation import distances


DOC = core.DOC / "southwest_cylinder_identity"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def route_clearance(auth, root, obstacle, audit, guard):
    center_y = obstacle["position"][1]
    increments = np.linspace(center_y+.65, center_y-.65, 65)
    assert root["start"][1] > increments[0] > increments[-1] > root["goal"][1]
    section = np.column_stack((np.full(len(increments), root["start"][0]), increments))
    gaps = []
    for item in auth["prior_paths"]:
        guard()
        if item.get("format") == "t792":
            arm = t792_record(item["path"])
            assert t792_identity(arm) == item["identity"]
            assert terminal(arm, int(arm["step_cap"]), audit) == item["result"]
            route = np.vstack((arm["poses"][:, :2], arm["next_poses"][-1, :2]))
        else:
            route = read_route(item)
        distance = distances(section, route, guard, audit)
        gaps.append(dict(root=item["root"], policy=item["weight"], lower_bound_m=lower_bound(distance, section)))
    return gaps


def cylinder_returns(packet, pose, obstacle, sector, audit):
    x, y, yaw = pose
    origin = np.asarray([x+.48*math.cos(yaw), y+.48*math.sin(yaw), .36])
    center = np.asarray(obstacle["position"], dtype=np.float64)
    size = np.asarray(obstacle["size"], dtype=np.float64)
    assert obstacle["kind"] == "cylinder" and abs(origin[2]-center[2]) < size[1]
    distance = analytic_distance if audit else engine_distance
    observed = []
    for ray, phase in enumerate(RAYS):
        bearing = math.degrees(float(phase))
        if not sector[0] <= bearing <= sector[1]:
            continue
        angle = yaw + float(phase)
        direction = np.array([math.cos(angle), math.sin(angle), 0.])
        predicted = distance(center, np.eye(3).ravel(), size, origin, direction)
        measured = 6.*float(packet[ray])
        if 0 <= predicted < 6. and abs(measured-predicted) <= 2e-6:
            observed.append(dict(ray=ray, bearing_deg=round(bearing, 6), distance_m=round(measured, 8)))
    return observed


def inspect_reset(auth, root, baseline, audit, guard, deadline):
    from g_seed0_pressure import modules
    import mujoco

    _, logic, _, factory = modules()
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    assert mujoco.get_mjcb_control() is None
    job, = core.jobs(dict(roots=[root]))
    assert job["fullfield_start_pose"] == [*root["start"], root["start_yaw_rad"]]
    folder = RUN / ("audit_factory" if audit else "main_factory")
    folder.mkdir()
    _, session_type, worker = core.setup_native(logic, factory, folder, deadline)
    try:
        assert worker["actor"] is None
        session = core.open_session(session_type, worker, job, guard, core.forbid)
        try:
            env = session.env
            reset = core.inspect_reset(session)
            assert reset["scene_sha256"] == baseline["identity"]["scene_sha256"]
            assert reset["integration_sha256"] not in auth["excluded_reset_hashes"]
            assert reset["goal_xy"] == root["goal"]
            assert reset["native_steps"] == env.step_count == env.data.time == 0
            assert session.cap == env.max_steps == root["cap"] and not env._collision()
            np.testing.assert_allclose(reset["actual_execution_pose"], job["fullfield_start_pose"], atol=1e-10, rtol=0.)
            measured = geometry(env, mujoco, audit)
            assert measured == baseline["obstacles"]
            command_source = core.sha(inspect.getsource(env._policy_to_commands).encode())
            assert command_source == auth["command_source_sha256"]
            clearances = footprint(env, mujoco, root, measured, audit)
            packet = session.packet()
            assert packet.shape == (120,) and np.isfinite(packet).all() and not packet[117:119].any()
            assert core.same(packet[:48], env._lidar48())
            np.testing.assert_allclose(packet[48:51], [math.dist(root["start"], root["goal"])/10, 0., 1.],
                                       atol=2e-6, rtol=0.)
            returns = cylinder_returns(packet, reset["actual_execution_pose"], measured[root["cylinder"]],
                                       auth["bearing_sector_deg"], audit)
            assert core.inspect_reset(session) == reset
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    return reset, clearances, returns


def verify(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    deadline = min(auth["stop_epoch"], time.time()+auth[f"{role}_limit_s"])
    guard = make_guard(deadline-5, audit=True)
    root = core.read(DOC/"ROOT.json")
    assert root["split"] == "training_only" and root["fork_decision"] == 0
    assert root["start"][0] == root["goal"][0] and root["start_yaw_rad"] == -math.pi/2
    gaps = {key: min(math.dist(root[key], point) for point in auth[f"excluded_{key}s"]) for key in ("start", "goal")}
    identities_distinct = min(gaps.values()) >= auth["min_lineage_distance_m"]
    baseline = core.read(core.ROOT / auth["geometry"][role])
    obstacle = baseline["obstacles"][root["cylinder"]]
    separate = route_clearance(auth, root, obstacle, audit, guard)
    route_min = min(item["lower_bound_m"] for item in separate)
    reset, clearance, visible = None, None, []
    if identities_distinct and route_min >= auth["min_route_distance_m"]:
        reset, clearance, visible = inspect_reset(auth, root, baseline, audit, guard, deadline)
    near = any(auth["range_m"][0] <= row["distance_m"] <= auth["range_m"][1] for row in visible)
    admissible = bool(clearance and near and clearance["swept_planar_clearance_lower_m"] >= auth["min_swept_clearance_m"]
                      and clearance["clearances_m"][root["cylinder"]] <= auth["max_cylinder_clearance_m"])
    guard()
    return dict(state="SOUTHWEST_CYLINDER_IDENTITY_MEASURED", reset=reset, clearance=clearance,
                initial_matching_cylinder_returns=visible, minimum_reference_route_gap_m=route_min,
                reference_route_gap_rows=separate, min_same_kind_lineage_gap_m={k:round(v,8) for k,v in gaps.items()},
                qualified=admissible, native_initializations=int(reset is not None), native=0,
                native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json", verify(auth, args.audit))
