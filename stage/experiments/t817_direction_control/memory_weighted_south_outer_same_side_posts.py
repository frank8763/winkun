"""Audit one fixed Stage westbound early turn with two same-side posts."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import memory_weighted_southeast_early_turn_straight_entry as base

runner, core, prior = base.runner, base.core, base.prior
DOC = runner.DOC.with_name("south_outer_same_side_posts")
RUN = runner.RUN.with_name(DOC.name)


def route_separation(auth, critical, whole, pads, guard, audit):
    results = base.separation(auth,critical,whole,pads,guard,audit)
    for item in auth["newest_telemetry"]:
        guard()
        boxes = np.asarray(base.screen.telemetry_boxes(item,guard,audit)).transpose(1,0,2)
        with_margin = [round(min(base.screen.box_distance(q,boxes,audit) for q in track)-pad,8)
                       for track,pad in zip((critical,whole),pads,strict=True)]
        results.append(dict(source=item["path"],critical_m=with_margin[0],whole_m=with_margin[1]))
    assert len(results)==52
    return results


def solve(auth, role):
    state=core.read(RUN/"PROGRESS.json")
    assert os.getppid()==state["supervisor_pid"] and os.sched_getaffinity(0)=={auth["role_cpus"][role]}
    worker=RUN/role
    worker.mkdir()
    os.chdir(worker)
    guard=runner.front.make_guard(state["roles_deadline_epoch"]-4,audit=True)
    audit=role=="audit"
    root=core.read(DOC/"ROOT.json")
    atlas,top,shape=(core.read(core.ROOT/auth[k][role]) for k in ("geometry","topology","turn_shape"))
    turn=shape["shape"]
    assert root["split"]=="training_only" and atlas["identity"]==top["identity"]
    assert atlas["identity"]["scene_sha256"]==turn["scene_sha256"]
    start,goal=(np.asarray(root[k]) for k in ("start","goal"))
    yaw,angle=root["start_yaw_rad"],root["early_turn_rad"]
    radius,offset=root["arc_radius_m"],turn["rear_to_target_reference_m"]
    assert yaw-angle==math.pi and 0.<angle<math.pi/2 and radius>=turn["commanded_rear_turn_radius_m"]
    assert radius*math.cos(angle)>offset*math.sin(angle)
    lead,beyond=root["straight_m"],root["beyond_goal_m"]
    assert lead>1.30 and beyond>=1.
    ref=math.hypot(radius,offset)
    span=np.linspace(0.,angle,65)
    arc=base.witness.arc(start,yaw,span,radius,offset,audit)
    straight=arc[-1]-np.column_stack((np.linspace(0.,lead+beyond,65),np.zeros(65)))
    np.testing.assert_allclose(arc[-1]-[lead,0.],goal,atol=1e-10,rtol=0.)
    cr=base.witness.arc(start,yaw,np.linspace(.15*angle,angle,65),radius,offset,audit)
    critical=np.vstack((cr,arc[-1]-np.column_stack((np.linspace(0.,.80,33),np.zeros(33)))))
    whole=np.vstack((arc,arc[-1]-np.column_stack((np.linspace(0.,lead,65),np.zeros(65)))))
    pads=(max(.85*ref*angle/128,.80/64),max(ref*angle/128,lead/128))
    route=route_separation(auth,critical,whole,pads,guard,audit)
    start_gap,goal_gap=base.north.lineage(auth,root,guard,audit)
    roles=prior.match_role(root,{"integration_sha256":"pending"},prior.eval_registry(auth),.65,audit)
    obstacles=deepcopy(atlas["obstacles"])
    assert len(obstacles)==21 and len(root["posts"])==2
    for post in root["posts"]:
        solid=obstacles[post["name"]]
        assert solid["kind"]=="cylinder" and solid["size"][0]==.25
        solid["position"][:2]=post["xy"]
    field=base.south.field_boxes(**root["field_xy_m"])
    curved=base.witness.bound_summary(auth,role,arc,yaw-span,ref,obstacles,field,guard)
    linear=base.south.occupancy(auth,role,straight,np.full(65,math.pi),0.,obstacles,field,guard)
    line_pad=(lead+beyond)/128
    minima={key:min(min(r[key] for r in curved.values()),min(r[key] for r in linear.values())-line_pad)
            for key in ("full_m","conditional_m")}
    boundary=min(min(curved[n]["full_m"],curved[n]["conditional_m"],
                     linear[n]["full_m"]-line_pad,linear[n]["conditional_m"]-line_pad) for n in field)
    solids=[{n:v} for n,v in {**obstacles,**field}.items()]
    distance=prior.occupied.scalar_clearance if audit else prior.occupied.clearance
    arc_gap=min(distance(p,o) for p in arc for o in solids)-ref*angle/128
    straight_gap=min(distance(p,o) for p in straight for o in solids)-line_pad
    goal_clearance=min(distance(goal,o) for o in solids)
    early=np.asarray(root["early_probe_fractions"])*angle
    hits=base.witness.returns(root,base.witness.arc(start,yaw,early,radius,offset,audit),
                              yaw-early,obstacles,guard,audit)
    first=hits[root["posts"][0]["name"]]
    full,conditioned=minima["full_m"]>0.,minima["conditional_m"]>0.
    gates=dict(lineage=min(start_gap,goal_gap)>=.65,route=min(x["critical_m"] for x in route)>=.65,
               role=not roles["exact"] and not roles["joint_near"],clearance=full or conditioned,
               boundary=boundary>=root["minimum_body_boundary_reserve_m"],
               reference=min(arc_gap,straight_gap)>=.30,target=goal_clearance>=.50,
               visibility=bool(first[0]) and sum(x is not None for x in first)>=3)
    guard()
    return dict(state="STAGE_SOUTH_OUTER_SAME_SIDE_POSTS_STATIC_AUDITED",root=root["id"],gates=gates,
                static_qualified=all(gates.values()),admit="full" if full else "conditioned" if conditioned else "none",
                route=route,start_gap_m=round(start_gap,8),goal_gap_m=round(goal_gap,8),eval_role=roles,
                minima={k:round(v,8) for k,v in minima.items()},boundary_lower_m=round(boundary,8),
                arc_reference_m=round(arc_gap,8),straight_reference_m=round(straight_gap,8),
                target_reference_m=round(goal_clearance,8),echoes=hits,
                arc_bounds=curved,straight_sample_bounds=linear,line_pad_m=line_pad,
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
