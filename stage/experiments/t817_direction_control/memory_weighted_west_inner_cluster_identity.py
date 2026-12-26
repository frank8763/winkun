"""Qualify one fixed west-cluster training reset without stepping physics."""

import argparse
import inspect
import math
import os
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_center_gap_collision_trace import FRONT, RAYS
from memory_weighted_center_gap_identity import clearance
from memory_weighted_hold_guard import make_guard
from memory_weighted_inner_northeast_entry import reference_arc
from memory_weighted_northwest_lineage_screen import read_route
from memory_weighted_off_axis_short_goal_screen import analytic_distance, engine_distance
from memory_weighted_south_inner_passage_footprint import halfwidths
from memory_weighted_south_wall_path_separation import scalar_clearance
from memory_weighted_training_geometry_inventory import geometry
from memory_weighted_west_flank_path_separation import distances


DOC = core.DOC / "west_inner_cluster_identity"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def qualification_geometry(auth, root, baseline, audit, guard):
    vehicle = auth["vehicle"]
    offset = vehicle["rear_to_target_reference_m"]
    radius, arc, half_step = reference_arc(root, offset, audit)
    total_arc = half_step * 2. * (len(arc)-1)
    angle = total_arc / math.hypot(radius, offset)
    entry = arc[:math.floor(1.30 / (2.*half_step))+1]
    assert total_arc >= 1.30 and len(entry) >= 2
    entry_padding = max(half_step, 1.30-2.*half_step*(len(entry)-1))
    obstacles = baseline["obstacles"]
    point_gap = scalar_clearance if audit else lambda p, shapes: min(clearance(p, shapes), 7.-max(abs(p)))
    reference_gap = min(point_gap(point, obstacles) for point in arc) - half_step
    separate = []
    for item in auth["prior_paths"]:
        guard()
        path = read_route(item)
        gap = float(distances(entry, path, guard, audit).min()) - entry_padding
        separate.append(dict(root=item["root"],policy=item["weight"],lower_bound_m=round(gap,8)))
    report = dict(radius_m=round(radius,8), reference_clearance_lower_m=round(reference_gap,8),
                  entry_arc_m=round(2*half_step*(len(entry)-1),8), prior_route_gaps=separate,
                  qualified=bool(radius >= vehicle["commanded_rear_turn_radius_m"] and reference_gap >= .30
                                 and all(row["lower_bound_m"] >= .65 for row in separate)))
    return report, arc, angle, half_step


def swept_footprint(env, mujoco, arc, angle, half_step, obstacles, audit, guard):
    model, data = env.model, env.data
    collidable = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in env.robot_body_ids
                  and (model.geom_contype[i] or model.geom_conaffinity[i])]
    assert collidable
    widths = np.vstack([halfwidths(model,data,i,mujoco.mjtGeom,audit) for i in collidable])
    centers = data.geom_xpos[collidable,:2] - arc[0]
    farthest = float(np.linalg.norm(np.abs(centers)+widths,axis=1).max())
    padding = half_step + farthest*angle/(2*(len(arc)-1))
    gaps = dict(arena_boundary=math.inf, **{name:math.inf for name in obstacles})
    signs = np.asarray([[-1,-1],[-1,1],[1,-1],[1,1]])
    for yaw, point in zip(np.linspace(0.,angle,len(arc)),arc,strict=True):
        guard()
        c,s = math.cos(yaw),math.sin(yaw)
        rotation = np.asarray([[c,-s],[s,c]])
        if audit:
            corners = (centers[:,None,:]+widths[:,None,:]*signs)@rotation.T + point
            lower,upper = corners.min(axis=1),corners.max(axis=1)
        else:
            rotated = centers@rotation.T + point
            extents = widths@np.abs(rotation).T
            lower,upper = rotated-extents,rotated+extents
        gaps["arena_boundary"] = min(gaps["arena_boundary"],float(min(np.min(lower+7),np.min(7-upper))))
        for name,item in obstacles.items():
            position = np.asarray(item["position"][:2])
            if item["kind"] == "cylinder":
                delta = np.abs((position-point)@rotation-centers)-widths
                nearest = float(np.linalg.norm(np.maximum(delta,0.),axis=1).min())-item["size"][0]
            else:
                assert item["quaternion"] == [1.,0.,0.,0.]
                extent = np.asarray(item["size"][:2])
                delta = np.maximum(position-extent-upper, lower-position-extent)
                nearest = float((np.linalg.norm(np.maximum(delta,0.),axis=1)+np.minimum(0.,delta.max(axis=1))).min())
            gaps[name] = min(gaps[name],nearest)
    nearest = min(gaps,key=gaps.get)
    return dict(geom_count=len(collidable), limiting_obstacle=nearest,
                clearance_lower_m=round(gaps[nearest]-padding,8),sample_padding_m=round(padding,8))


def inspect_reset(auth, root, baseline, arc, angle, half_step, audit, guard, deadline):
    from g_seed0_pressure import modules
    import mujoco

    _, logic, _, factory = modules()
    logic.L.make_actor = lambda: None
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    assert mujoco.get_mjcb_control() is None
    job, = core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"] = [*root["start"],root["start_yaw_rad"]]
    folder = RUN / ("audit_factory" if audit else "main_factory")
    folder.mkdir()
    _, session_type, worker = core.setup_native(logic,factory,folder,deadline)
    try:
        assert worker["actor"] is None
        session = core.open_session(session_type,worker,job,guard,core.forbid)
        try:
            env = session.env
            identity = core.inspect_reset(session)
            assert identity["scene_sha256"] == baseline["identity"]["scene_sha256"]
            assert identity["integration_sha256"] not in auth["excluded_reset_hashes"]
            assert identity["goal_xy"] == root["goal"] and not env._collision()
            np.testing.assert_allclose(identity["actual_execution_pose"],job["fullfield_start_pose"],atol=1e-10,rtol=0.)
            assert session.steps == env.step_count == env.data.time == 0
            assert session.cap == env.max_steps == root["cap"]
            measured = geometry(env,mujoco,audit)
            assert measured == baseline["obstacles"]
            vehicle = auth["vehicle"]
            assert core.sha(inspect.getsource(env._policy_to_commands).encode()) == vehicle["command_source_sha256"]
            footprint = swept_footprint(env,mujoco,arc,angle,half_step,measured,audit,guard)
            packet = session.packet().copy()
            assert packet.shape == (120,) and np.isfinite(packet).all() and not packet[117:119].any()
            assert core.same(packet[:48],env._lidar48())
            dx,dy = np.asarray(root["goal"])-root["start"]
            bearing = math.atan2(dy,dx)
            np.testing.assert_allclose(packet[48:51],[math.hypot(dx,dy)/10,math.sin(bearing),math.cos(bearing)],
                                       atol=2e-6,rtol=0.)
            obj = measured[root["cylinder"]]
            origin = np.asarray([root["start"][0]+.48,root["start"][1],.36])
            center,size = (np.asarray(obj[key],dtype=np.float64) for key in ("position","size"))
            distance = analytic_distance if audit else engine_distance
            rays = []
            for j in FRONT:
                phase = float(RAYS[j])
                direction = np.asarray([math.cos(phase),math.sin(phase),0.])
                predicted = distance(center,np.eye(3).ravel(),size,origin,direction)
                hit = 6.*float(packet[j])
                if 0. <= predicted < 6. and abs(hit-predicted) <= 2e-6:
                    rays.append(hit)
            front = min(rays) if rays else None
            assert core.inspect_reset(session) == identity
        finally:
            session.close()
    finally:
        assert logic.Native.close() == os.getpid()
    return identity, footprint, front, math.degrees(bearing)


def solve(auth,audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    role = "audit" if audit else "main"
    deadline = min(auth["stop_epoch"],time.time()+auth[f"{role}_limit_s"])
    guard = make_guard(deadline-5,audit=True)
    root = core.read(DOC/"ROOT.json")
    assert root["split"] == "training_only" and root["fork_decision"] == 0
    for key in ("start","goal"):
        assert all(math.dist(root[key],point) > .65 for point in auth[f"excluded_{key}s"])
    baseline = core.read(core.BASE_RUN/"training_geometry_inventory"/f"{role}_result.json")
    report,arc,angle,half_step = qualification_geometry(auth,root,baseline,audit,guard)
    identity,footprint,front,bearing = (None,None,None,None)
    if report["qualified"]:
        identity,footprint,front,bearing = inspect_reset(auth,root,baseline,arc,angle,half_step,audit,guard,deadline)
    qualified = bool(footprint and footprint["clearance_lower_m"]>0. and front is not None
                     and .65 <= front <= 1.10 and 25. <= bearing <= 55.)
    guard()
    return dict(state="WEST_INNER_CLUSTER_IDENTITY_MEASURED",reset=identity,geometry=report,footprint=footprint,
                front_first_return_m=round(front,8) if front is not None else None,
                goal_left_bearing_deg=round(bearing,8) if bearing is not None else None,
                qualified=qualified,native_initializations=int(identity is not None),
                native=0,native_physics_steps=0,model_calls=0,sampling_calls=0,optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC,SUPERVISOR.RUN,SUPERVISOR.ENTRY = DOC,RUN,Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))
