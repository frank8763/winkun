"""Screen one fixed training arc outside the northeast field corner."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_extension_alternating_cylinders as east
import memory_weighted_south_extension_rect8_eastbound as south

prior, core, runner = east.prior, east.core, east.runner
DOC = runner.DOC.with_name("northeast_exterior_corner_cylinder")
RUN = runner.RUN.with_name(DOC.name)


def solve(auth, role):
    progress = core.read(RUN/"PROGRESS.json")
    assert os.getppid()==progress["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    guard = runner.front.make_guard(progress["roles_deadline_epoch"]-4, audit=True)
    worker = RUN/role
    worker.mkdir()
    os.chdir(worker)
    audit = role=="audit"
    engine = None
    if not audit:
        import mujoco as engine

    root = core.read(DOC/"ROOT.json")
    assert root["split"]=="training_only" and root["start_yaw_rad"]==0.
    assert root["field_xy_m"]==dict(lower=[-7.,-7.],upper=[9.,9.])
    atlas = core.read(core.ROOT/auth["geometry"][role])
    topology = core.read(core.ROOT/auth["topology"][role])
    turn = core.read(core.ROOT/auth["turn_shape"][role])["shape"]
    assert topology["identity"]==atlas["identity"] and turn["scene_sha256"]==atlas["identity"]["scene_sha256"]
    start, goal = (np.asarray(root[key]) for key in ("start","goal"))
    forward, sideways = goal-start
    lateral = -sideways
    offset = turn["rear_to_target_reference_m"]
    radius = float((forward**2+lateral**2+2*offset*forward)/(2*lateral))
    end = math.atan2(forward+offset,radius-lateral)-math.atan2(offset,radius)
    assert radius>=turn["commanded_rear_turn_radius_m"] and 0.<end<math.pi/2
    span = np.linspace(0.,end,65)
    points = 2*start-south.right.arc(start,radius,offset,span,audit)
    np.testing.assert_allclose(points[[0,-1]],[start,goal],rtol=0.,atol=1e-10)
    reference_radius = math.hypot(radius,offset)
    window = end*np.linspace(*root["critical_progress_fraction"],65)
    critical = 2*start-south.right.arc(start,radius,offset,window,audit)
    pad = reference_radius*float(window[1]-window[0])/2
    starts, goals = list(auth["known_starts"]), list(auth["known_goals"])
    for name in auth["closed_roots"]:
        old = core.read(core.ROOT/name)
        starts.append(old["start"])
        goals.append(old["goal"])
    paths = [(item,prior.route(item,audit)) for item in auth["prior_paths"]]
    for item in auth["extended_records"]:
        arm = east.visibility.record(item,item["identity"]["scene_sha256"],guard)
        paths.append((item,np.vstack((arm["poses"][0,:2],arm["next_poses"][:,:2]))))
    assert len(paths)==42
    separations = []
    for item,track in paths:
        guard()
        starts.append(track[0])
        goals.append(item["identity"]["goal_xy"])
        gap = float(prior.distances(critical,track,guard,audit).min())-pad
        separations.append(dict(root=item["root"],arm=item.get("weight",item.get("arm")),lower_m=round(gap,8)))
    start_gap, goal_gap = min(math.dist(start,p) for p in starts), min(math.dist(goal,p) for p in goals)
    roles = prior.match_role(root,{"integration_sha256":"pending"},prior.eval_registry(auth),.65,audit)

    target = root["obstacle"]
    obstacles = deepcopy(atlas["obstacles"])
    assert len(obstacles)==21 and obstacles[target]["kind"]=="cylinder"
    old_xyz = obstacles[target]["position"][:]
    obstacles[target]["position"][:2] = root["obstacle_xy"]
    field = east.field_boxes(**root["field_xy_m"])
    bounds = south.occupancy(auth,role,points,-span,reference_radius,obstacles,field,guard)
    solids = [{key:value} for key,value in {**obstacles,**field}.items()]
    distance = prior.occupied.scalar_clearance if audit else prior.occupied.clearance
    free_line = min(distance(point,shape) for point in points for shape in solids)-reference_radius*end/128
    free_goal = min(distance(goal,shape) for shape in solids)
    early = end*np.asarray(root["early_probe_fractions"])
    positions = 2*start-south.right.arc(start,radius,offset,early,audit)
    echoes = []
    for point,angle in zip(positions,early,strict=True):
        data = dict(poses=np.array([[*point,-angle]]),states=np.zeros((1,120)),actions=np.zeros((1,2)))
        right = [prior.ray_row(data,0,i,obstacles,audit,engine) for i,t in enumerate(prior.ANGLES)
                 if -80<=math.degrees(float(t))<=-15]
        hits = [row for row in right if row["predicted_surface"]==target and row["predicted_m"]<=2.20]
        hit = min(hits,key=lambda r:(r["predicted_m"],r["ray"]),default=None)
        echoes.append(None if hit is None else dict(ray=hit["ray"],distance_m=hit["predicted_m"]))
    full = all(val["full_m"]>0. for val in bounds.values())
    conditioned = (all(val["conditional_m"]>0. for val in bounds.values())
                   and all(bounds[key]["full_m"]>0. for key in field))
    gates = dict(lineage=min(start_gap,goal_gap)>=.65,route=min(s["lower_m"] for s in separations)>=.65,
                 role=not roles["exact"] and not roles["joint_near"],clearance=full or conditioned,
                 reference=free_line>=.30,target=free_goal>=.50,visibility=bool(echoes[0]) and sum(map(bool,echoes))>=3)
    guard()
    return dict(state="STAGE_NORTHEAST_EXTERIOR_CORNER_CYLINDER_STATIC_AUDITED",root=root["id"],
                gates=gates,static_qualified=all(gates.values()),admit="full" if full else "conditioned" if conditioned else "none",
                start_gap_m=round(start_gap,8),goal_gap_m=round(goal_gap,8),route_separations=separations,
                roles=roles,old_obstacle_xyz=old_xyz,new_obstacle_xyz=obstacles[target]["position"],bounds=bounds,
                rear_radius_m=round(radius,8),terminal_rotation_deg=round(math.degrees(end),8),
                reference_gap_m=round(free_line,8),target_gap_m=round(free_goal,8),early_right_returns=echoes,
                native_initializations=0,native=0,native_physics_steps=0,model_calls=0,sampling_calls=0,
                optimizer_steps=0,acceptance=0)


if __name__=="__main__":
    auth=core.read(DOC/"AUTHORIZATION.json")
    role,=sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
