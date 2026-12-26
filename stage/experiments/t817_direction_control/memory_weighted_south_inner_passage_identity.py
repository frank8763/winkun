"""Qualify one fixed bilateral corridor reset without physics or inference."""

import argparse
import math
import os
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_identity import clearance
from memory_weighted_hold_guard import make_guard
from memory_weighted_south_wall_path_separation import scalar_clearance
from memory_weighted_training_geometry_inventory import geometry
from memory_weighted_west_flank_path_separation import distances


DOC = core.DOC / "south_inner_passage_identity"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
SEGMENTS = 128


def screen_geometry(auth, root, baseline, audit, guard):
    obstacles = baseline["obstacles"]
    south_wall = obstacles["real_rect_obs_1"]
    right_wall = obstacles["real_rect_obs_9"]
    west = south_wall["position"][0] + south_wall["size"][0]
    east = right_wall["position"][0] - right_wall["size"][0]
    wall_end = south_wall["position"][1] + south_wall["size"][1]
    x, y = root["start"]
    assert math.isclose((west + east) / 2, x, abs_tol=2e-7)
    assert math.isclose(wall_end, -1.5, abs_tol=1e-9) and y < wall_end < root["goal"][1]
    assert root["goal"][0] == x and root["start_yaw_rad"] == math.pi/2
    reference = np.linspace(root["start"], root["goal"], SEGMENTS + 1)
    entry = np.linspace(root["start"], [x, wall_end], SEGMENTS + 1)
    gap = min(scalar_clearance(p, obstacles) if audit else min(clearance(p, obstacles), 7-max(abs(p)))
              for p in reference)
    static_lower = float(gap) - math.dist(root["start"], root["goal"]) / (2 * SEGMENTS)
    route_gaps = {}
    entry_half_segment = (wall_end - y) / (2 * SEGMENTS)
    for row in auth["prior_paths"]:
        guard()
        with np.load(core.ROOT / row["path"], allow_pickle=False) as data:
            assert data["scene"].item() == row["scene_sha256"]
            assert data["end_flags"][-1].tolist() == row["end_flags"] and not data["end_flags"][:-1].any()
            assert core.same(data["next_poses"][:-1], data["poses"][1:])
            prior = np.vstack((data["poses"][:1,:2],data["next_poses"][:,:2])).astype(np.float64)
        lower = float(distances(entry, prior, guard, audit).min()) - entry_half_segment
        route_gaps[row["name"]] = round(lower, 8)
    return dict(corridor_width_m=round(east-west, 8), entry_length_m=round(wall_end-y, 8),
                reference_clearance_lower_m=round(static_lower, 8), entry_prior_routes_lower_m=route_gaps,
                clear=bool(static_lower >= .65 and all(gap > .65 for gap in route_gaps.values())))


def inspect_new_reset(auth, root, baseline, audit, guard, deadline):
    from g_seed0_pressure import modules
    import mujoco

    _, logic, _, factory = modules()
    torch = logic.L.torch
    torch.nn.Module._call_impl = torch.Tensor.backward = torch.autograd.grad = torch.optim.Adam.step = core.forbid
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    assert mujoco.get_mjcb_control() is None
    job, = core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"] = [*root["start"],root["start_yaw_rad"]]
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
            assert geometry(env, mujoco, audit) == baseline["obstacles"]
            packet = session.packet().copy()
            assert packet.shape == (120,) and np.isfinite(packet).all() and not packet[117:119].any()
            assert core.same(packet[:48], env._lidar48())
            np.testing.assert_allclose(packet[48:51], [math.dist(root["start"],root["goal"])/10,0,1], atol=2e-6, rtol=0)
            angles = np.linspace(-135., 135., 48)
            readings = 6 * packet[:48].astype(np.float64)
            lateral = {label: round(float(readings[(sign*angles >= 35) & (sign*angles <= 100)].min()), 8)
                       for label, sign in (("left",1),("right",-1))}
            assert core.same(before, integration(env)) and core.inspect_reset(session) == identity
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    return identity, lateral


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    deadline = min(auth["stop_epoch"], time.time() + limit)
    guard = make_guard(deadline - 5, audit=True)
    root = core.read(DOC / "ROOT.json")
    assert root["split"] == "training_only" and root["fork_decision"] == 0
    for key in ("start", "goal"):
        assert all(math.dist(root[key], point) > .65 for point in auth[f"excluded_{key}s"])
    folder = core.BASE_RUN / "training_geometry_inventory"
    baseline = core.read(folder / ("audit_result.json" if audit else "main_result.json"))
    checked = screen_geometry(auth, root, baseline, audit, guard)
    identity, lateral = inspect_new_reset(auth,root,baseline,audit,guard,deadline) if checked["clear"] else (None,{})
    guard()
    return dict(state="SOUTH_INNER_PASSAGE_IDENTITY_SCREENED",geometry=checked,reset=identity,
                first_lateral_lidar_min_m=lateral,eligible=bool(lateral and max(lateral.values())<=1.),
                native_initializations=int(identity is not None),native=0,native_physics_steps=0,
                model_calls=0,optimizer_steps=0,elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolated)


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
