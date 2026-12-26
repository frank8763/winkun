"""Qualify the Stage southwest eastbound root against fixed source and clearance gates."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_southeast_early_turn_straight_entry as registered

runner, core, prior = registered.runner, registered.core, registered.prior
DOC = runner.DOC.with_name("southwest_early_turn_eastbound")
RUN = runner.RUN.with_name(DOC.name)


def solve(auth, role):
    progress = core.read(RUN/"PROGRESS.json")
    assert os.getppid() == progress["supervisor_pid"] and os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    work = RUN/role
    work.mkdir()
    os.chdir(work)
    guard = runner.front.make_guard(progress["roles_deadline_epoch"]-4, audit=True)
    audit = role == "audit"
    root = core.read(DOC/"ROOT.json")
    atlas, top, turn_data, space = (core.read(core.ROOT/auth[k][role]) for k in
                                  ("geometry","topology","turn_shape","terminal_space"))
    turn = turn_data["shape"]
    assert atlas["identity"] == top["identity"] and turn["scene_sha256"] == atlas["identity"]["scene_sha256"]
    start, goal = (np.asarray(root[k]) for k in ("start","goal"))
    yaw, angle = root["start_yaw_rad"], root["early_turn_rad"]
    radius, offset = root["arc_radius_m"], turn["rear_to_target_reference_m"]
    assert root["split"] == "training_only" and yaw == angle == math.pi/6
    assert [-4.75,-5.75] in space["qualifying_cells"] and np.max(abs(goal-[-4.75,-5.75])) < .25
    assert radius >= turn["commanded_rear_turn_radius_m"] and radius*math.cos(angle) > offset*math.sin(angle)
    lead = root["straight_m"]
    total = lead+root["beyond_goal_m"]
    assert lead > 1.30 and root["beyond_goal_m"] >= 1.0
    span = np.linspace(0., angle, 65)
    arc = registered.witness.arc(start, yaw, span, radius, offset, audit)
    straight = arc[-1]+np.column_stack((np.linspace(0.,total,65),np.zeros(65)))
    np.testing.assert_allclose(arc[-1]+[lead,0.], goal, rtol=0., atol=1e-10)
    ref = math.hypot(radius, offset)
    crit_arc = registered.witness.arc(start,yaw,np.linspace(.15*angle,angle,65),radius,offset,audit)
    critical = np.vstack((crit_arc,arc[-1]+np.column_stack((np.linspace(0.,.8,33),np.zeros(33)))))
    whole = np.vstack((arc,arc[-1]+np.column_stack((np.linspace(0.,lead,65),np.zeros(65)))))
    route = registered.separation(auth,critical,whole,(max(.85*ref*angle/128,.8/64),
                        max(ref*angle/128,lead/128)),guard,audit)
    start_gap, goal_gap = registered.north.lineage(auth,root,guard,audit)
    role_check = prior.match_role(root,{"integration_sha256":"pending"},prior.eval_registry(auth),.65,audit)

    shapes = deepcopy(atlas["obstacles"])
    box = shapes[root["obstacle"]]
    assert box["kind"] == "box" and box["quaternion"] == [1.,0.,0.,0.] and len(shapes) == 21
    old = box["position"][:]
    box["position"][:2] = root["obstacle_xy"]
    field = registered.south.field_boxes(**root["field_xy_m"])
    curved = registered.witness.bound_summary(auth,role,arc,yaw-span,ref,shapes,field,guard)
    linear = registered.south.occupancy(auth,role,straight,np.zeros(len(straight)),0.,shapes,field,guard)
    pad = total/128
    minima = {k:min(min(v[k] for v in curved.values()),min(v[k] for v in linear.values())-pad)
              for k in ("full_m","conditional_m")}
    boundary = min(min(curved[k]["full_m"],curved[k]["conditional_m"],
                       linear[k]["full_m"]-pad,linear[k]["conditional_m"]-pad) for k in field)
    solids = [{k:v} for k,v in {**shapes,**field}.items()]
    distance = prior.occupied.scalar_clearance if audit else prior.occupied.clearance
    arc_gap = min(distance(p,o) for p in arc for o in solids)-ref*angle/128
    straight_gap = min(distance(p,o) for p in straight for o in solids)-pad
    target_gap = min(distance(goal,o) for o in solids)
    samples = np.asarray(root["early_probe_fractions"])*angle
    named = dict(root,posts=[dict(name=root["obstacle"])])
    echoes = registered.witness.returns(named,registered.witness.arc(start,yaw,samples,radius,offset,audit),
                               yaw-samples,shapes,guard,audit)[root["obstacle"]]
    full, conditioned = minima["full_m"] > 0., minima["conditional_m"] > 0.
    gates = dict(lineage=min(start_gap,goal_gap)>=.65,route=min(row["critical_m"] for row in route)>=.65,
                 role=not role_check["exact"] and not role_check["joint_near"],clearance=full or conditioned,
                 boundary=boundary>=root["minimum_body_boundary_reserve_m"],
                 reference=min(arc_gap,straight_gap)>=.30,target=target_gap>=.50,
                 visibility=bool(echoes[0]) and sum(y is not None for y in echoes)>=3)
    guard()
    return dict(state="STAGE_SOUTHWEST_EARLY_TURN_EASTBOUND_STATIC_AUDITED",root=root["id"],
                gates=gates,static_qualified=all(gates.values()),admit="full" if full else "conditioned" if conditioned else "none",
                clearances={k:round(v,8) for k,v in minima.items()},boundary_min_m=round(boundary,8),
                arc_reference_m=round(arc_gap,8),straight_reference_m=round(straight_gap,8),
                goal_reference_m=round(target_gap,8),rear_radius_m=radius,straight_pad_m=pad,turn_finish_goal_distance_m=lead,
                route=route,start_gap_m=round(start_gap,8),goal_gap_m=round(goal_gap,8),roles=role_check,
                early_left_returns=echoes,new_obstacle_xyz=box["position"],old_obstacle_xyz=old,
                arc_bounds=curved,straight_sample_bounds=linear,native_initializations=0,native=0,
                native_physics_steps=0,model_calls=0,sampling_calls=0,optimizer_steps=0,acceptance=0)


if __name__ == "__main__":
    auth = core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            core.write(RUN/f"{role}_result.json",solve(auth,role))
