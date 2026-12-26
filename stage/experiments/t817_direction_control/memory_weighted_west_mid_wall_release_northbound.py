"""Audit one fixed Stage turn onto a northbound side-wall exit."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_east_south_staggered_wall_slot as slots

runner, core, prior = slots.runner, slots.core, slots.prior
base = slots.source.base
DOC = runner.DOC.with_name("west_mid_wall_release_northbound")
RUN = runner.RUN.with_name(DOC.name)


def clearance(bounds, field, pad):
    full = min(row["full_m"] for row in bounds.values()) - pad
    conditioned = min(row["conditional_m"] for row in bounds.values()) - pad
    boundary = min(bounds[name][k] for name in field for k in ("full_m","conditional_m")) - pad
    return [float(full),float(conditioned),float(boundary)]


def solve(auth, role):
    status = core.read(RUN/"PROGRESS.json")
    assert os.getppid()==status["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    worker = RUN/role
    worker.mkdir()
    os.chdir(worker)
    guard = runner.front.make_guard(status["roles_deadline_epoch"]-4,audit=True)
    audit = role=="audit"
    root = core.read(DOC/"ROOT.json")
    atlas,topology,turn = (core.read(core.ROOT/auth[key][role]) for key in ("geometry","topology","turn_shape"))
    turn = turn["shape"]
    assert atlas["identity"]==topology["identity"] and turn["scene_sha256"]==atlas["identity"]["scene_sha256"]
    assert root["split"]=="training_only"
    start,goal = (np.asarray(root[k]) for k in ("start","goal"))
    yaw,angle,radius = (root[k] for k in ("start_yaw_rad","early_turn_rad","arc_radius_m"))
    offset = turn["rear_to_target_reference_m"]
    assert abs(yaw-angle-math.pi/2)<1e-12 and radius>=turn["commanded_rear_turn_radius_m"]
    travel_radius = math.hypot(radius,offset)
    span = np.linspace(0.,angle,65)
    arc = base.witness.arc(start,yaw,span,radius,offset,audit)
    straight_m, beyond = root["straight_m"], root["beyond_goal_m"]

    def north(origin,length,n):
        return origin + np.column_stack((np.zeros(n),np.linspace(0.,length,n)))

    np.testing.assert_allclose(arc[-1]+[0.,straight_m],goal,rtol=0.,atol=1e-10)
    strict_arc = base.witness.arc(start,yaw,np.linspace(.15*angle,angle,65),radius,offset,audit)
    critical = np.vstack((strict_arc,north(arc[-1],.80,33)))
    whole = np.vstack((arc,north(arc[-1],straight_m,65)))
    pads = (max(.85*travel_radius*angle/128,.80/64),max(travel_radius*angle,straight_m)/128)
    routes = slots.source.route_separation(auth,critical,whole,pads,guard,audit)
    for archive in auth["new_telemetry"]:
        bounds = np.asarray(base.screen.telemetry_boxes(archive,guard,audit)).transpose(1,0,2)
        distances = [round(min(base.screen.box_distance(q,bounds,audit) for q in points)-pad,8)
                     for points,pad in zip((critical,whole),pads,strict=True)]
        routes.append(dict(source=archive["path"],critical_m=distances[0],whole_m=distances[1]))
    assert len(routes)==54
    start_gap,goal_gap = base.north.lineage(auth,root,guard,audit)
    match = prior.match_role(root,{"integration_sha256":"pending"},prior.eval_registry(auth),.65,audit)

    obstacles = deepcopy(atlas["obstacles"])
    obstacle = root["obstacle"]
    assert len(obstacles)==21 and obstacles[obstacle]["kind"]=="box"
    obstacles[obstacle]["position"][:2] = root["obstacle_xy"]
    field = base.south.field_boxes(**root["field_xy_m"])
    straight = north(arc[-1],straight_m+beyond,65)
    approach = root["terminal_approach_m"]
    terminal = north(goal-[0.,approach],approach+beyond,65)
    arc_bounds = base.witness.bound_summary(auth,role,arc,yaw-span,travel_radius,obstacles,field,guard)
    straight_bounds = base.south.occupancy(auth,role,straight,np.full(65,math.pi/2),0.,obstacles,field,guard)
    terminal_bounds = base.south.occupancy(auth,role,terminal,np.full(65,math.pi/2),0.,obstacles,field,guard)
    straight_pad = (straight_m+beyond)/128
    terminal_pad = (approach+beyond)/128+root["terminal_lateral_halfwidth_m"]
    minimums = [clearance(arc_bounds,field,0.),clearance(straight_bounds,field,straight_pad),
                clearance(terminal_bounds,field,terminal_pad)]
    full,conditioned,boundary = map(min,zip(*minimums,strict=True))
    distance = prior.occupied.scalar_clearance if audit else prior.occupied.clearance
    solids = [{name:shape} for name,shape in {**obstacles,**field}.items()]
    reference = min(float(min(distance(p,s) for p in arc for s in solids))-travel_radius*angle/128,
                    float(min(distance(p,s) for p in straight for s in solids))-straight_pad)
    target = float(min(distance(goal,s) for s in solids))
    early = angle*np.asarray(root["early_probe_fractions"])
    probes = base.witness.arc(start,yaw,early,radius,offset,audit)
    echoes = [slots.first_returns([point],heading,obstacles,{obstacle:-1},guard,audit)[0]
              for point,heading in zip(probes,yaw-early,strict=True)]
    seen = echoes[0][obstacle] is not None and sum(row[obstacle] is not None for row in echoes)>=3
    gates = dict(lineage=min(start_gap,goal_gap)>=.65,route=min(row["critical_m"] for row in routes)>=.65,
                 role=not match["exact"] and not match["joint_near"],clearance=full>0. or conditioned>0.,
                 boundary=boundary>=.30,reference=reference>=.30,target=target>=.50,visibility=seen)
    guard()
    return dict(state="STAGE_WEST_MID_WALL_RELEASE_NORTHBOUND_STATIC_AUDITED",root=root["id"],
                gates=gates,static_qualified=all(gates.values()),admit="full" if full>0. else "conditioned" if conditioned>0. else "none",
                route=routes,evaluation_metadata=match,start_gap_m=round(start_gap,8),goal_gap_m=round(goal_gap,8),
                full_m=round(full,8),conditional_m=round(conditioned,8),field_m=round(boundary,8),
                reference_m=round(reference,8),target_m=round(target,8),
                segment_minimums_m=[[round(value,8) for value in row] for row in minimums],echoes=echoes,
                arc_bounds=arc_bounds,straight_bounds=straight_bounds,terminal_bounds=terminal_bounds,
                native_initializations=0,native=0,native_physics_steps=0,model_calls=0,sampling_calls=0,optimizer_steps=0,acceptance=0)


if __name__=="__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
