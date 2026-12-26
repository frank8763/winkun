"""Qualify one training target without advancing Stage physics."""

import argparse
import math
import os
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_identity import clearance
from memory_weighted_first_goal_response import GOAL_FIELDS
from memory_weighted_hold_guard import make_guard
from memory_weighted_northwest_lineage_screen import lower_bound, read_route
from memory_weighted_south_wall_path_separation import scalar_clearance
from memory_weighted_training_geometry_inventory import geometry
from memory_weighted_west_flank_path_separation import distances


DOC = core.DOC / "northeast_target_identity"
RUN = core.BASE_RUN / DOC.name
SOURCE = "reverse_qualification"
SUPPORT = "northeast_timeout_goal_support"
SUPERVISOR = core.supervisor


def read_source(root, result):
    proposal = result["proposal"]
    archive = core.BASE_RUN / SOURCE / f"{root['id']}_1.npz"
    assert core.sha(archive.read_bytes()) == result["original_archives"][1]
    with np.load(archive, allow_pickle=False) as data:
        assert data["scene"].item() == result["scene_sha256"]
        assert core.sha(data["initial_native_integration"].tobytes()) == result["reset_sha256"]
        assert data["goal"].tolist() == root["goal"]
        decision = proposal["decision"]
        assert data["poses"][decision, :2].tolist() == proposal["goal_xy"]
        assert data["native_counts"][:decision].sum() == proposal["physics"]
        return data["poses"][:decision+1, :2].astype(np.float64), data["states"][0].copy()


def static_check(auth, root, result, source, baseline, guard, audit):
    target = result["proposal"]["goal_xy"]
    north = auth["north"]
    assert all(item["identity"]["scene_sha256"] == result["scene_sha256"] for item in north)
    assert baseline["identity"]["scene_sha256"] == result["scene_sha256"]
    assert all(item["identity"]["integration_sha256"] != result["reset_sha256"] for item in north)
    role_clear = target not in auth["excluded_goals"] and target != root["goal"]
    start = next(i for i, point in enumerate(source) if math.dist(point, root["start"]) >= 1.30)
    paths = [read_route(item) for item in north]
    first = auth["north_start_decision"]
    stop = len(paths[1])
    assert first == 60 and stop <= len(paths[0])
    gaps = []
    for path in paths:
        critical = path[first:stop]
        gaps.append(lower_bound(distances(critical, source[start:], guard, audit), critical))
    distance_to_shape = scalar_clearance if audit else clearance
    boundary_gap = 7.0 - max(map(abs, target))
    target_gap = round(min(distance_to_shape(target, baseline["obstacles"]), boundary_gap), 8)
    return dict(role_clear=role_clear, route_gaps_lower_bound_m=gaps,
                target_reference_clearance_m=target_gap, target_boundary_clearance_m=round(boundary_gap, 8),
                source_start_decision=start,
                pass_static=bool(role_clear and min(gaps) >= 0.65 and target_gap > 0.0))


def inspect_packets(root, target, result, baseline, audit, guard, deadline):
    from g_seed0_pressure import modules
    import mujoco

    _, logic, _, factory = modules()
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    assert mujoco.get_mjcb_control() is None
    folder = RUN / ("audit_factory" if audit else "main_factory")
    folder.mkdir()
    _, session_type, worker = core.setup_native(logic, factory, folder, deadline)
    from reset_contract import check_history
    rows = []
    try:
        assert worker["actor"] is None
        for goal in (root["goal"], target):
            job, = core.jobs({"roots": [root]})
            job["fullfield_goal_xy"] = goal
            guide = job["fullfield_start_pose"]
            guard()
            session = core.open_session(session_type, worker, job, guard, core.forbid)
            try:
                identity = core.inspect_reset(session)
                env = session.env
                assert identity["integration_sha256"] == result["reset_sha256"]
                assert identity["scene_sha256"] == result["scene_sha256"]
                assert identity["goal_xy"] == goal and identity["native_steps"] == 0
                np.testing.assert_allclose(identity["actual_execution_pose"], guide, atol=1e-10, rtol=0.)
                assert session.steps == env.step_count == env.data.time == 0
                assert session.cap == env.max_steps == root["cap"] and not env._collision()
                check_history(*worker["wrapper"].get(env), guide, goal)
                assert geometry(env, mujoco, audit) == baseline["obstacles"]
                packet = session.packet().copy()
                assert core.same(packet[:48], env._lidar48())
                assert np.isfinite(packet).all() and not packet[117:119].any()
                x, y, yaw = identity["actual_execution_pose"]
                dx, dy = goal[0] - x, goal[1] - y
                bearing = math.atan2(dy, dx) - yaw
                np.testing.assert_allclose(packet[48:51],
                                           [math.hypot(dx, dy) / 10, math.sin(bearing), math.cos(bearing)],
                                           atol=2e-6, rtol=0.)
                rows.append((identity, packet))
            finally:
                session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    return rows


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    deadline = min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"])
    guard = make_guard(deadline - 5, audit=True)
    guard()
    registry = core.read(core.DOC / SOURCE / "ROOTS.json")
    assert registry["state"] == "NEW_TRAINING_ONLY_ROUTE_FAMILIES_LOCKED_BEFORE_EXECUTION"
    result = core.read(core.BASE_RUN / SUPPORT / f"{role}_result.json")
    root, = [row for row in registry["roots"] if row["id"] == result["root"]]
    assert result["proposal"] == auth["proposal"] and root["family"] == result["family"]
    target = auth["proposal"]["goal_xy"]
    source, old_packet = read_source(root, result)
    baseline = core.read(core.BASE_RUN / "training_geometry_inventory" / f"{role}_result.json")
    static = static_check(auth, root, result, source, baseline, guard, audit)
    packets = []
    changed = []
    if static["pass_static"]:
        packets = inspect_packets(root, target, result, baseline, audit, guard, deadline)
        before, after = (packet for _, packet in packets)
        assert core.same(before, old_packet)
        changed = np.flatnonzero(before.view(np.uint32) != after.view(np.uint32)).tolist()
        assert changed and set(changed) <= set(GOAL_FIELDS)
    guard()
    return dict(state="NORTHEAST_TARGET_IDENTITY_MEASURED", qualified=bool(packets),
                sample_root=root["id"], parent_family=root["family"], target=target,
                static=static, resets=[identity for identity, _ in packets], changed_indices=changed,
                native_initializations=len(packets), native=0, native_physics_steps=0,
                model_calls=0, sampling_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic() - started, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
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
